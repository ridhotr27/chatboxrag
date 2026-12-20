"""Save folders: atomic writing, safe reading, and ``inspect_index``.

A folder holds ``index.json``, ``pages.jsonl``, ``chunks.jsonl``, ``vectors.f32``,
``parents.jsonl`` (``parent_child`` only), ``documents.json``, ``prompts.json``, and
``tables.json`` with ``tables.duckdb`` when there are tables; the format code is in
``formats.py``. ``history.sqlite`` can be next to them (``history.py``). The files contain
document text in plain form: protect the folder like the documents. Reading applies the same
hostile-file checks as importing a ``.rag`` file.
"""

import json
import logging
import os
import shutil
import stat
import tempfile
import time
import uuid
from dataclasses import replace
from pathlib import Path
from typing import BinaryIO

from chatboxrag import formats
from chatboxrag.errors import ConfigError, HistoryError, IndexExistsError, IndexFormatError
from chatboxrag.export import inspect_rag
from chatboxrag.formats import (
    FOLDER_MEMBERS,
    FOLDER_META,
    FORMAT_NAME,
    KNOWN_NAMES,
    IndexData,
    Limits,
)
from chatboxrag.history import HISTORY_FILE, HISTORY_FILES, HistoryStore
from chatboxrag.types import IndexSummary

logger = logging.getLogger(__name__)


class FolderSource:
    """The members of a save folder. Links and other non-regular files are refused."""

    def __init__(self, path: Path) -> None:
        """Open a folder; it must exist and be a directory."""
        if not path.is_dir():
            raise IndexFormatError(f"{path} is not a folder: there is no saved index there.")
        self._root = path

    def names(self) -> list[str]:
        """Known member names that exist; other files in the folder are ignored."""
        found = []
        for name in (FOLDER_META, *FOLDER_MEMBERS):
            member = self._root / name
            if not os.path.lexists(member):
                continue
            if not stat.S_ISREG(member.lstat().st_mode):
                raise IndexFormatError(f"{name} is a link or not a regular file.")
            found.append(name)
        return found

    def size(self, name: str) -> int:
        """Size of a member in bytes."""
        return (self._root / name).stat().st_size

    def compressed_size(self, name: str) -> int | None:
        """A folder is not compressed."""
        return None

    def open(self, name: str) -> BinaryIO:
        """Open a member for reading."""
        return open(self._root / name, "rb")  # noqa: SIM115 (the caller closes it)


def looks_like_save(path: Path) -> bool:
    """Whether a path is a folder written by ``save()`` (it contains our ``index.json``)."""
    meta = path / FOLDER_META
    try:
        if path.is_symlink() or not path.is_dir() or not stat.S_ISREG(meta.lstat().st_mode):
            return False
        if meta.stat().st_size > Limits().max_meta_bytes:
            return False
        raw = json.loads(meta.read_bytes())
    except (OSError, ValueError, RecursionError):
        return False
    return isinstance(raw, dict) and raw.get("format") == FORMAT_NAME


def write_folder(
    target: str | Path,
    data: IndexData,
    overwrite: bool = False,
    history: HistoryStore | None = None,
) -> None:
    """Write a save folder atomically.

    Everything is written into a temporary folder next to the target and renamed into place
    at the end, so a failure leaves any existing save untouched and no half-written folder.

    A chat history already in the target is kept. ``history`` is added to it (``None`` adds
    nothing). No history file is open while folders are moved: ``HistoryStore`` closes its file
    after every operation, and closing folds ``-wal`` and ``-shm`` back into the file.

    Raises:
        IndexExistsError: The target exists and ``overwrite`` is false.
        ConfigError: ``overwrite`` is true but the target is not a folder made by ``save()``
            (such a folder is never replaced).
        HistoryError: The history in the target, or ``history``, cannot be read.
    """
    target = Path(target)
    exists = os.path.lexists(target)
    if exists and not overwrite:
        raise IndexExistsError(f"{target} already exists; pass overwrite=True to replace a save.")
    if exists and not looks_like_save(target):
        raise ConfigError(
            f"{target} exists but is not a folder made by save() (it has no index.json of "
            "ours), so it will not be replaced. Choose another path."
        )
    if exists:
        others = sorted(
            p.name for p in target.iterdir() if p.name not in KNOWN_NAMES | HISTORY_FILES
        )
        if others:
            raise ConfigError(
                f"{target} holds {len(others)} other file(s) besides the save "
                f"({', '.join(others[:3])}{', ...' if len(others) > 3 else ''}); replacing the "
                "save would delete them. Move them away or choose another path."
            )
    parent = target.parent
    parent.mkdir(parents=True, exist_ok=True)
    tmp = Path(tempfile.mkdtemp(prefix=".chatboxrag-save-", dir=parent))
    try:
        for name, payload in formats.encode(data, FOLDER_META):
            _write_member(tmp / name, payload)
        kept = exists and os.path.lexists(target / HISTORY_FILE)
        if kept:
            HistoryStore(tmp / HISTORY_FILE).merge_from(HistoryStore(target / HISTORY_FILE))
        if history is not None:
            # Merging is safe when the target is where this history is already written to.
            HistoryStore(tmp / HISTORY_FILE).merge_from(history)
        if exists:
            backup = parent / f".chatboxrag-old-{uuid.uuid4().hex}"
            _rename(target, backup)
            try:
                _rename(tmp, target)
            except BaseException:
                _rename(backup, target)
                raise
            if not kept or _add_late_turns(backup, target):
                shutil.rmtree(backup, ignore_errors=True)
        else:
            os.rename(tmp, target)
        formats.fsync_directory(parent)
    except BaseException:
        shutil.rmtree(tmp, ignore_errors=True)
        raise


def _rename(source: Path, target: Path) -> None:
    """Rename a folder. On Windows, wait briefly for another program to close a file in it."""
    for _ in range(20 if os.name == "nt" else 0):
        try:
            os.rename(source, target)
            return
        except PermissionError:
            time.sleep(0.05)
    os.rename(source, target)


def _add_late_turns(old: Path, new: Path) -> bool:
    """Take over turns another program stored in the old folder while the new one was made."""
    try:
        HistoryStore(new / HISTORY_FILE).merge_from(
            HistoryStore(old / HISTORY_FILE), lock_other=True
        )
    except HistoryError as error:
        logger.warning("the replaced save was kept at %s: %s", old, error)
        return False
    return True


def _write_member(path: Path, payload: bytes | Path) -> None:
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(fd, "wb") as stream:
        if isinstance(payload, Path):
            with open(payload, "rb") as source:
                shutil.copyfileobj(source, stream, 1 << 20)
        else:
            stream.write(payload)
        stream.flush()
        os.fsync(stream.fileno())


def read_folder(path: str | Path, limits: Limits) -> IndexData:
    """Read and fully check a save folder.

    Raises:
        IndexFormatError: Missing, damaged, edited, over a limit or not understood.
    """
    return formats.decode(FolderSource(Path(path)), limits, FOLDER_META)


def inspect_folder(path: str | Path, limits: Limits) -> IndexSummary:
    """Describe a save folder without loading vectors or documents."""
    root = Path(path)
    source = FolderSource(root)
    size = sum(source.size(name) for name in source.names())
    summary = formats.summarize(source, limits, FOLDER_META, "folder", size, str(root))
    if not os.path.lexists(root / HISTORY_FILE):
        return summary
    sessions, turns = HistoryStore(root / HISTORY_FILE).counts()
    return replace(
        summary,
        size_bytes=size + (root / HISTORY_FILE).stat().st_size,
        has_history=True,
        n_sessions=sessions,
        n_turns=turns,
    )


def inspect_index(
    path: str | Path,
    *,
    max_total_bytes: int | None = None,
    max_text_bytes: int | None = None,
    max_vector_bytes: int | None = None,
    max_chunks: int | None = None,
    max_history_bytes: int | None = None,
    max_tables_bytes: int | None = None,
) -> IndexSummary:
    """Report what a saved index contains, without loading it into an index.

    Works on a folder written by ``save()`` and on a ``.rag`` file written by ``export()``.
    It makes no Ollama call, does not read the
    vectors into memory (it only checks their size against the counts), never returns
    document text, and applies the same checks and limits as ``ChatboxRAG.load``. The
    prompt rules in the file are returned so they can be read before loading.

    Args:
        path: A save folder or a ``.rag`` file.
        max_total_bytes: Replaces the limit on the total uncompressed size.
        max_text_bytes: Replaces the limit on each of pages, chunks and parents.
        max_vector_bytes: Replaces the limit on the vectors file.
        max_chunks: Replaces the limit on the number of chunks.
        max_history_bytes: Replaces the limit on the chat history in a ``.rag`` file.
        max_tables_bytes: Replaces the limit on the table data (counted on its own).

    Returns:
        An ``IndexSummary``; ``print()`` it for readable text.

    Raises:
        IndexFormatError: Not a saved index, damaged, edited, over a limit or not understood.
        HistoryError: The chat history in the folder is damaged or not understood.
    """
    limits = formats.make_limits(
        max_total_bytes,
        max_text_bytes,
        max_vector_bytes,
        max_chunks,
        max_history_bytes,
        max_tables_bytes,
    )
    if Path(path).is_file():
        return inspect_rag(path, limits)
    return inspect_folder(path, limits)
