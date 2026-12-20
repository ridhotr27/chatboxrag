""".rag files (SPEC §12): one zip file holding an index, written atomically, read as untrusted.

A ``.rag`` file is a zip with the members of the plain-file format (``formats.py``) and a
``manifest.json``. It contains the document text in plain form: treat it like the documents.

Reading extracts nothing to disk, except tables: DuckDB needs a file, so their checked bytes go to
a private temporary folder under names chosen here. Other members are streamed into memory after
the name, type, size and compression ratio of every entry were checked against ``Limits``. Names
that are paths (other than ``tables/<name>.parquet``), links, directories, encrypted entries,
unusual compression, duplicates and unknown members are refused. Checksums detect damage and edits
to a single member; the file is not signed, so a rewritten manifest (with matching checksums) is
not detected.
"""

import errno
import json
import os
import shutil
import stat
import tempfile
import zipfile
from collections.abc import Mapping
from pathlib import Path
from types import TracebackType
from typing import BinaryIO

from chatboxrag import formats
from chatboxrag.errors import ConfigError, IndexExistsError, IndexFormatError
from chatboxrag.formats import (
    FORMAT_NAME,
    HISTORY_LINES,
    TABLE_MEMBER,
    TABLES_JSON,
    ZIP_META,
    IndexData,
    Limits,
)
from chatboxrag.types import IndexSummary

MAX_ENTRIES = 120  # a valid file has at most 9 members and 100 tables
# What a file system without hard links answers to os.link().
_NO_HARD_LINKS = {errno.EPERM, errno.ENOTSUP, errno.EOPNOTSUPP, errno.EXDEV, errno.ENOSYS}


class ZipSource:
    """The members of a ``.rag`` file, with every entry checked when it is opened."""

    def __init__(self, path: Path) -> None:
        """Open the zip and vet its entries (nothing is read or extracted yet)."""
        if not path.is_file():
            raise IndexFormatError(f"{path} is not a file: there is no .rag file there.")
        try:
            self._zip = zipfile.ZipFile(path)
        except (zipfile.BadZipFile, OSError, EOFError, ValueError, NotImplementedError) as exc:
            raise IndexFormatError(f"{path.name} is not a readable zip file.") from exc
        try:
            infos = self._zip.infolist()
            if len(infos) > MAX_ENTRIES:
                raise IndexFormatError(f"the file has {len(infos)} entries; at most {MAX_ENTRIES}.")
            self._infos: dict[str, zipfile.ZipInfo] = {}
            for info in infos:
                self._vet(info)
                self._infos.setdefault(info.filename, info)
            self._names = [info.filename for info in infos]
        except BaseException:
            self._zip.close()
            raise

    @staticmethod
    def _vet(info: zipfile.ZipInfo) -> None:
        name = info.filename
        if not TABLE_MEMBER.fullmatch(name) and (
            not name
            or name.startswith(("/", "\\"))
            or any(part in name for part in ("..", "/", "\\", ":", "\0"))
        ):
            raise IndexFormatError(
                "a member name is a path (absolute, with a separator, a drive or '..'): refused."
            )
        kind = stat.S_IFMT(info.external_attr >> 16)  # 0 when the writer set no file type
        if kind not in (0, stat.S_IFREG):
            raise IndexFormatError("a member is a link, directory or other special entry: refused.")
        if info.flag_bits & 0x1:
            raise IndexFormatError("a member is encrypted: refused.")
        if info.compress_type not in (zipfile.ZIP_STORED, zipfile.ZIP_DEFLATED):
            raise IndexFormatError("a member uses a compression method that is not allowed.")

    def names(self) -> list[str]:
        """Every entry name, duplicates included (so they can be reported)."""
        return list(self._names)

    def size(self, name: str) -> int:
        """Uncompressed size from the zip directory."""
        return self._infos[name].file_size

    def compressed_size(self, name: str) -> int | None:
        """Compressed size from the zip directory."""
        return self._infos[name].compress_size

    def open(self, name: str) -> BinaryIO:
        """A stream of the member; it ends at the declared size and checks the CRC."""
        return self._zip.open(self._infos[name])  # type: ignore[return-value]

    def close(self) -> None:
        """Close the zip file."""
        self._zip.close()

    def __enter__(self) -> "ZipSource":
        """Use as a context manager."""
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        """Close on exit."""
        self.close()


def looks_like_rag(path: Path) -> bool:
    """Whether a path is a ``.rag`` file written by ``export()`` (a zip with our manifest)."""
    try:
        if path.is_symlink() or not path.is_file():
            return False
        with zipfile.ZipFile(path) as archive:
            info = archive.getinfo(ZIP_META)
            if info.file_size > Limits().max_meta_bytes:
                return False
            raw = json.loads(archive.read(info))
    except Exception:  # noqa: BLE001  # any problem reading it means: not one of ours
        return False
    return isinstance(raw, dict) and raw.get("format") == FORMAT_NAME


def write_rag(target: str | Path, data: IndexData, overwrite: bool = False) -> None:
    """Write a ``.rag`` file atomically.

    The zip is written to a temporary file next to the target and moved into place at the
    end, so a failure leaves any existing file untouched and no partial file behind.

    Raises:
        IndexExistsError: The target exists and ``overwrite`` is false.
        ConfigError: ``overwrite`` is true but the target is not a ``.rag`` file made by
            ``export()`` (anything else is never replaced).
    """
    target = Path(target)
    exists = os.path.lexists(target)
    if exists and not overwrite:
        raise IndexExistsError(f"{target} already exists; pass overwrite=True to replace it.")
    if exists and not looks_like_rag(target):
        raise ConfigError(
            f"{target} exists but is not a .rag file made by export(), so it will not be "
            "replaced. Choose another path."
        )
    target.parent.mkdir(parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(prefix=".chatboxrag-export-", dir=target.parent)
    tmp = Path(name)
    try:
        with os.fdopen(fd, "wb") as stream:
            with zipfile.ZipFile(stream, "w", zipfile.ZIP_DEFLATED) as archive:
                for member, payload in formats.encode(data, ZIP_META):
                    info = zipfile.ZipInfo(member, date_time=(1980, 1, 1, 0, 0, 0))
                    # A chat that repeats itself can pack better than the ratio limit allows
                    # (formats.py), and a file we write must be readable: store it unpacked.
                    # Parquet files are packed already.
                    stored = member in (HISTORY_LINES, TABLES_JSON) or isinstance(payload, Path)
                    info.compress_type = zipfile.ZIP_STORED if stored else zipfile.ZIP_DEFLATED
                    info.external_attr = (stat.S_IFREG | 0o600) << 16
                    if isinstance(payload, Path):
                        info.file_size = payload.stat().st_size
                        with open(payload, "rb") as data_in, archive.open(info, "w") as out:
                            shutil.copyfileobj(data_in, out, 1 << 20)
                    else:
                        archive.writestr(info, payload, compresslevel=6)
            stream.flush()
            os.fsync(stream.fileno())
        if exists:
            os.replace(tmp, target)
        else:
            try:
                os.link(tmp, target)  # fails if the target appeared meanwhile: never clobbers
            except FileExistsError as exc:
                raise IndexExistsError(f"{target} already exists; pass overwrite=True.") from exc
            except OSError as exc:
                if exc.errno not in _NO_HARD_LINKS:
                    raise
                if os.path.lexists(target):  # no hard links here: check, then move into place
                    raise IndexExistsError(
                        f"{target} already exists; pass overwrite=True."
                    ) from exc
                os.replace(tmp, target)
            tmp.unlink(missing_ok=True)
        formats.fsync_directory(target.parent)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise


def read_rag(path: str | Path, limits: Limits) -> IndexData:
    """Read and fully check a ``.rag`` file without extracting anything.

    Raises:
        IndexFormatError: Missing, damaged, edited, over a limit, hostile or not understood.
    """
    with ZipSource(Path(path)) as source:
        return formats.decode(source, limits, ZIP_META)


def extract_tables(
    path: str | Path, members: Mapping[str, tuple[str, int]], folder: Path
) -> dict[str, Path]:
    """Copy table members to private files, because DuckDB cannot read them from memory.

    ``members`` is ``IndexData.table_members`` of the same file. The files get names chosen
    here, and the checksum is compared again in case the ``.rag`` was changed since.

    Returns:
        The path of each file by table name.
    """
    files = {}
    with ZipSource(Path(path)) as source:
        for number, (member, entry) in enumerate(members.items()):
            match = TABLE_MEMBER.fullmatch(member)
            if match is None or member not in source.names() or source.size(member) != entry[1]:
                raise IndexFormatError("the file was changed while it was read.")
            target = folder / f"{number}.parquet"
            with source.open(member) as stream, open(target, "wb") as out:
                shutil.copyfileobj(stream, out, 1 << 20)
            with open(target, "rb") as written:
                if formats.file_digest(written) != entry:
                    raise IndexFormatError("the file was changed while it was read.")
            files[match[1]] = target
    return files


def inspect_rag(path: str | Path, limits: Limits) -> IndexSummary:
    """Describe a ``.rag`` file without loading vectors or documents into memory."""
    file = Path(path)
    with ZipSource(file) as source:
        return formats.summarize(source, limits, ZIP_META, "rag", file.stat().st_size, str(file))
