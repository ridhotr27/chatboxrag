"""The plain-file index format, shared by save folders and ``.rag`` files.

One place writes and reads every piece, so a folder and a ``.rag`` file cannot drift apart:

* ``pages.jsonl``: ``{file_hash, page, text}``, the cleaned page text (for ``reindex()``).
* ``chunks.jsonl``: ``{id, file, file_hash, page, page_end, text[, parent_id, child_index]}``.
* ``vectors.f32``: raw little-endian float32, row ``i`` belongs to line ``i`` of ``chunks.jsonl``.
* ``parents.jsonl``: ``parent_child`` only.
* ``prompts.json``: ``{rules, template}``, optional.
* ``documents.json``: ``[{file, file_hash, n_pages, description, description_source}]``.
* a metadata file (``index.json`` in a folder, ``manifest.json`` in a ``.rag`` file) with the
  format version, how the index was built, the documents and a SHA-256 for every other member.

These files hold the document text in plain form: whoever can read them can read the
documents. Nothing here uses pickle; vectors are read with ``numpy.frombuffer``.

Everything read is treated as untrusted: sizes, counts, names, types and cross references are
checked against ``Limits`` before anything is used, and error messages name the member, line and
field but never print text from the file. Checksums detect damage and edits to a single member.
The file is not signed, so a rewritten manifest (with matching checksums) is not detected.
"""

import hashlib
import json
import os
import re
import zipfile
import zlib
from collections.abc import Iterator, Mapping
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, BinaryIO, Protocol, get_args

import numpy as np

import chatboxrag
from chatboxrag.catalog import MAX_DESCRIPTION, MAX_MEANING, clean_text, describe
from chatboxrag.chunking import Chunk, ParentRecord
from chatboxrag.errors import IndexFormatError
from chatboxrag.loaders import LoadedPDF, Page
from chatboxrag.tables import (
    COLUMN_TYPE,
    MAX_COLUMN_NAME,
    MAX_COLUMNS,
    MAX_EXPORT_ROWS,
    MAX_TABLES,
    TABLE_NAME,
    VALUE_CHARS,
    VALUES_PER_COLUMN,
    TableRecord,
)
from chatboxrag.types import (
    DescriptionSource,
    IndexSummary,
    Route,
    RouteDecision,
    RouteSource,
    SavedDocument,
    TableInfo,
    TableSummary,
    Turn,
    TurnSource,
)

FORMAT_NAME = "chatboxrag-index"
FORMAT_VERSION = 2  # what is written
READABLE_VERSIONS = (1, 2)  # 1 is chatboxrag 0.1

FOLDER_META = "index.json"
ZIP_META = "manifest.json"
PAGES = "pages.jsonl"
CHUNKS = "chunks.jsonl"
VECTORS = "vectors.f32"
PARENTS = "parents.jsonl"
PROMPTS = "prompts.json"
DATA_MEMBERS = (PAGES, CHUNKS, VECTORS, PARENTS, PROMPTS)
DOCUMENTS = "documents.json"
TABLES_JSON = "tables.json"
TABLES_DB = "tables.duckdb"  # only in a save folder
# What a save folder can hold (history.sqlite is handled by history.py).
FOLDER_MEMBERS = (*DATA_MEMBERS, DOCUMENTS, TABLES_JSON, TABLES_DB)
KNOWN_NAMES = frozenset((FOLDER_META, ZIP_META, *FOLDER_MEMBERS))
# Only in a .rag file (format version 2); a save folder has history.sqlite (history.py).
HISTORY_LINES = "history.jsonl"
# Only in a .rag file: one member per table, the only names with a folder in them.
TABLE_MEMBER = re.compile(rf"tables/({TABLE_NAME.pattern})\.parquet")

_HASH = re.compile(r"[0-9a-f]{64}")
_BLOCK = 1 << 20
# What reading a damaged or hostile (zip) member can raise.
_READ_ERRORS = (OSError, EOFError, ValueError, RuntimeError, zlib.error, zipfile.BadZipFile)


@dataclass(frozen=True)
class Limits:
    """Upper bounds applied to every file that is read.

    Sizes are uncompressed bytes. The ratios compare uncompressed with compressed size of a
    ``.rag`` member and apply only to members of at least ``ratio_floor`` bytes (small members
    can compress very well without being a threat).
    """

    max_total_bytes: int = 512 << 20  # 512 MiB, all members together
    max_text_bytes: int = 128 << 20  # 128 MiB: pages, chunks and parents, each
    max_vector_bytes: int = 256 << 20  # 256 MiB
    max_meta_bytes: int = 1 << 20  # manifest and prompts, each
    max_history_bytes: int = 64 << 20  # 64 MiB
    max_table_list_bytes: int = 64 << 20  # tables.json
    max_tables_bytes: int = 2 << 30  # 2 GiB of table data; not part of max_total_bytes
    max_chunks: int = 2_000_000
    max_dimension: int = 8192
    max_line_bytes: int = 4 << 20
    max_text_ratio: int = 50
    max_vector_ratio: int = 5
    ratio_floor: int = 1 << 20


def make_limits(
    max_total_bytes: int | None = None,
    max_text_bytes: int | None = None,
    max_vector_bytes: int | None = None,
    max_chunks: int | None = None,
    max_history_bytes: int | None = None,
    max_tables_bytes: int | None = None,
) -> Limits:
    """The default limits with any of these size limits replaced."""
    base = Limits()
    values = {
        "max_total_bytes": max_total_bytes,
        "max_text_bytes": max_text_bytes,
        "max_vector_bytes": max_vector_bytes,
        "max_chunks": max_chunks,
        "max_history_bytes": max_history_bytes,
        "max_tables_bytes": max_tables_bytes,
    }
    for name, value in values.items():
        if value is not None and (
            isinstance(value, bool) or not isinstance(value, int) or value < 1
        ):
            raise IndexFormatError(f"{name} must be a whole number, 1 or more; got {value!r}.")
    given = {name: value for name, value in values.items() if value is not None}
    return Limits(**{**base.__dict__, **given})


@dataclass
class IndexData:
    """Everything in an index file, as Python objects (vectors as one float32 array)."""

    embedding_model: str
    dimension: int
    chunking: dict[str, Any]
    documents: list[LoadedPDF]
    chunks: list[Chunk]
    vectors: np.ndarray
    parents: list[ParentRecord]
    created_at: str = ""
    library_version: str = ""
    prompts: dict[str, Any] | None = None
    current: dict[str, Any] | None = None
    history: list[Turn] | None = None  # .rag files only; None is "not included"
    tables: list[TableRecord] | None = None  # None is "not included"
    # To write: the closed files with the table data, by member name.
    table_files: dict[str, Path] = field(default_factory=dict)
    # As read: the SHA-256 and size of those members.
    table_members: dict[str, tuple[str, int]] = field(default_factory=dict)


class Source(Protocol):
    """Where the members of an index come from: a folder or a ``.rag`` zip."""

    def names(self) -> list[str]:
        """Member names present (a zip lists everything; a folder only the known names)."""

    def size(self, name: str) -> int:
        """Uncompressed size in bytes."""

    def compressed_size(self, name: str) -> int | None:
        """Compressed size, or ``None`` when the member is not compressed."""

    def open(self, name: str) -> BinaryIO:
        """A binary stream of the member."""


def fsync_directory(path: Path) -> None:
    """Make a rename in ``path`` durable (best effort: not every system allows it)."""
    try:
        fd = os.open(path, os.O_RDONLY)
    except OSError:
        return
    try:
        os.fsync(fd)
    except OSError:
        pass
    finally:
        os.close(fd)


# --- writing ---------------------------------------------------------------------


def _line(obj: Mapping[str, Any]) -> bytes:
    return json.dumps(obj, ensure_ascii=True, separators=(",", ":")).encode("ascii") + b"\n"


def file_digest(stream: BinaryIO) -> tuple[str, int]:
    """SHA-256 and size of a stream, read in blocks."""
    digest, size = hashlib.sha256(), 0
    while block := stream.read(_BLOCK):
        digest.update(block)
        size += len(block)
    return digest.hexdigest(), size


def encode(data: IndexData, meta_name: str) -> Iterator[tuple[str, bytes | Path]]:
    """Yield ``(member name, bytes)`` for every member, the metadata file last.

    One member is built at a time, so memory stays near the size of the largest one. Table
    data is given as the path of a file to copy, because it can be very large.
    The metadata lists the SHA-256 and size of every other member.
    """
    members: dict[str, dict[str, Any]] = {}

    def emit(name: str, payload: bytes) -> tuple[str, bytes]:
        members[name] = {"sha256": hashlib.sha256(payload).hexdigest(), "size": len(payload)}
        return name, payload

    pages = [
        {"file_hash": doc.file_hash, "page": page.number, "text": page.text}
        for doc in sorted(data.documents, key=lambda d: d.file_hash)
        for page in sorted(doc.pages, key=lambda p: p.number)
    ]
    yield emit(PAGES, b"".join(_line(p) for p in pages))
    del pages

    rows = []
    for chunk in data.chunks:
        row: dict[str, Any] = {
            "id": chunk.id,
            "file": chunk.file,
            "file_hash": chunk.file_hash,
            "page": chunk.page,
            "page_end": chunk.page_end,
            "text": chunk.embed_text if chunk.parent is not None else chunk.text,
        }
        if chunk.parent is not None and chunk.child_index is not None:
            row["parent_id"] = chunk.parent.id
            row["child_index"] = chunk.child_index
        rows.append(row)
    yield emit(CHUNKS, b"".join(_line(r) for r in rows))
    del rows

    vectors = np.asarray(data.vectors, dtype="<f4")
    if vectors.size and not np.isfinite(vectors).all():
        raise IndexFormatError("the index holds a vector with a value that is not a number.")
    yield emit(VECTORS, vectors.tobytes())

    if data.parents:
        parents = [
            {
                "id": p.id,
                "file": p.file,
                "file_hash": p.file_hash,
                "page": p.page,
                "page_end": p.page_end,
                "text": p.text,
            }
            for p in data.parents
        ]
        yield emit(PARENTS, b"".join(_line(p) for p in parents))
    catalog = [
        {
            "file": doc.file,
            "file_hash": doc.file_hash,
            "n_pages": len(doc.pages),
            "description": doc.description,
            "description_source": doc.description_source,
        }
        for doc in sorted(data.documents, key=lambda d: (d.file, d.file_hash))
    ]
    yield emit(DOCUMENTS, json.dumps(catalog, ensure_ascii=True).encode("ascii"))
    if data.prompts is not None:
        yield emit(PROMPTS, json.dumps(data.prompts, ensure_ascii=True, indent=2).encode("ascii"))
    in_zip = meta_name == ZIP_META
    if in_zip and data.history is not None:
        yield emit(HISTORY_LINES, b"".join(_line(_turn_row(turn)) for turn in data.history))
    if data.tables is not None:
        rows = [_table_row(record, with_values=not in_zip) for record in data.tables]
        yield emit(TABLES_JSON, json.dumps(rows, ensure_ascii=True).encode("ascii"))
        for name, path in data.table_files.items():
            with open(path, "rb") as stream:
                digest, size = file_digest(stream)
            members[name] = {"sha256": digest, "size": size}
            yield name, path

    docs = []
    for doc in sorted(data.documents, key=lambda d: (d.file, d.file_hash)):
        mine = [c for c in data.chunks if c.file_hash == doc.file_hash]
        docs.append(
            {
                "file": doc.file,
                "file_hash": doc.file_hash,
                "page_count": doc.page_count,
                "n_pages": len(doc.pages),
                "n_chunks": len(mine),
                "n_parents": len({c.parent.id for c in mine if c.parent is not None}),
            }
        )
    meta: dict[str, Any] = {
        "format": FORMAT_NAME,
        "format_version": FORMAT_VERSION,
        "library_version": data.library_version or chatboxrag.__version__,
        "created_at": data.created_at,
        "embedding": {"model": data.embedding_model, "dimension": data.dimension},
        "chunking": data.chunking,
        "documents": docs,
        "n_chunks": len(data.chunks),
        "n_parents": len(data.parents),
        "n_pages": sum(d["n_pages"] for d in docs),
        "members": members,
        "includes": {
            "prompts": data.prompts is not None,
            "settings": data.current is not None,
            "tables": data.tables is not None,
        },
    }
    if data.current is not None:
        meta["current"] = data.current
    if in_zip:
        meta["includes"]["history"] = data.history is not None
        if data.history is not None:
            meta["history"] = {
                "n_sessions": len({turn.session_id for turn in data.history}),
                "n_turns": len(data.history),
            }
    yield meta_name, json.dumps(meta, ensure_ascii=True, indent=2).encode("ascii")


def _table_row(record: TableRecord, *, with_values: bool) -> dict[str, Any]:
    info = record.info
    row: dict[str, Any] = {
        "name": info.name,
        "file": info.file,
        "sheet": info.sheet,
        "file_hash": info.file_hash,
        "n_rows": info.n_rows,
        "columns": [list(column) for column in info.columns],
        "size_bytes": info.size_bytes,
        "description": info.description,
        "meanings": info.meanings,
    }
    if with_values:
        row["values"] = record.values
    return row


def _turn_row(turn: Turn) -> dict[str, Any]:
    route = turn.route
    return {
        "session_id": turn.session_id,
        "turn": turn.turn,
        "question": turn.question,
        "answer": turn.answer,
        "asked_at": turn.asked_at.isoformat(),
        "llm": turn.llm,
        "sources": [{"file": s.file, "page": s.page, "page_end": s.page_end} for s in turn.sources],
        "route": None
        if route is None
        else {"source": route.source, "decided_by": route.decided_by, "reason": route.reason},
        "sql": turn.sql,
    }


def select_documents(data: IndexData, file_hashes: set[str]) -> IndexData:
    """A copy of the index holding only the given documents (chunks, vectors, parents, pages)."""
    rows = [i for i, chunk in enumerate(data.chunks) if chunk.file_hash in file_hashes]
    return IndexData(
        embedding_model=data.embedding_model,
        dimension=data.dimension if rows else 0,
        chunking=data.chunking,
        documents=[d for d in data.documents if d.file_hash in file_hashes],
        chunks=[data.chunks[i] for i in rows],
        vectors=data.vectors[rows] if rows else np.zeros((0, 0), dtype=np.float32),
        parents=[p for p in data.parents if p.file_hash in file_hashes],
        created_at=data.created_at,
        library_version=data.library_version,
        prompts=data.prompts,
        current=data.current,
        tables=data.tables,
        table_files=data.table_files,
    )


# --- checking helpers ------------------------------------------------------------


def _need(
    obj: Mapping[str, Any],
    key: str,
    kind: type,
    where: str,
    *,
    lo: int | None = None,
    hi: int | None = None,
    max_len: int | None = None,
) -> Any:
    """A field of the right type and size, or ``IndexFormatError`` (never echoes text)."""
    if key not in obj:
        raise IndexFormatError(f"{where}: field {key!r} is missing.")
    value = obj[key]
    ok = isinstance(value, kind) and not (kind is int and isinstance(value, bool))
    if not ok:
        raise IndexFormatError(
            f"{where}: field {key!r} must be {kind.__name__}, got {type(value).__name__}."
        )
    if isinstance(value, int) and (
        (lo is not None and value < lo) or (hi is not None and value > hi)
    ):
        raise IndexFormatError(
            f"{where}: field {key!r} must be between {lo} and {hi}, got {value}."
        )
    if isinstance(value, str):
        _utf8(value, f"{where}: field {key!r}")
        if max_len is not None and len(value) > max_len:
            raise IndexFormatError(f"{where}: field {key!r} is longer than {max_len} characters.")
    return value


def _utf8(value: str, where: str) -> None:
    """Text must be encodable (a lone surrogate would crash a later step)."""
    try:
        value.encode("utf-8")
    except UnicodeEncodeError as exc:
        raise IndexFormatError(f"{where} holds a character that is not valid text.") from exc


def _only(obj: Mapping[str, Any], allowed: set[str], where: str) -> None:
    extra = sorted(str(k) for k in obj if k not in allowed)
    if extra:
        raise IndexFormatError(f"{where}: unknown field {extra[0]!r}.")


def _file_name(value: str, where: str) -> str:
    """A file name as shown to users: never a path."""
    bad = (
        not value
        or value in {".", ".."}
        or "/" in value
        or "\\" in value
        or any(not ch.isprintable() for ch in value)
    )
    if bad:
        raise IndexFormatError(
            f"{where}: a file name must be 1 to 255 printable characters without '/' or '\\\\'."
        )
    return value


def _hash(value: str, where: str) -> str:
    if not _HASH.fullmatch(value):
        raise IndexFormatError(f"{where}: field 'file_hash' must be 64 lowercase hex characters.")
    return value


def _scalars(obj: Any, where: str, *, depth_keys: int = 64) -> dict[str, Any]:
    """A flat JSON object of simple values."""
    if not isinstance(obj, dict):
        raise IndexFormatError(f"{where} must be an object.")
    if len(obj) > depth_keys:
        raise IndexFormatError(f"{where} has more than {depth_keys} entries.")
    for key, value in obj.items():
        if not isinstance(key, str) or len(key) > 100:
            raise IndexFormatError(f"{where}: a key is not short text.")
        _utf8(key, f"{where}: a key")
        if isinstance(value, str):
            _utf8(value, f"{where}: field {key!r}")
        if not (value is None or isinstance(value, bool | int | float)) and not (
            isinstance(value, str) and len(value) <= 100_000
        ):
            raise IndexFormatError(f"{where}: field {key!r} must be a simple value.")
    return dict(obj)


def _json(data: bytes, where: str) -> Any:
    try:
        return json.loads(data)
    except (ValueError, RecursionError) as exc:
        raise IndexFormatError(f"{where} is not valid JSON.") from exc


def _object(data: bytes, where: str) -> dict[str, Any]:
    value = _json(data, where)
    if not isinstance(value, dict):
        raise IndexFormatError(f"{where} must be a JSON object.")
    return value


def _jsonl(
    data: bytes, member: str, limits: Limits, expected: int, meta_name: str
) -> Iterator[tuple[str, dict[str, Any]]]:
    """Lines of a JSON-lines member as ``(where, object)``.

    A missing final newline or a number of lines other than ``expected`` is an error, found
    before any line is parsed (so a file with millions of tiny lines is refused cheaply).
    """
    if data and not data.endswith(b"\n"):
        raise IndexFormatError(f"{member} does not end with a newline; the file may be cut short.")
    lines = data.count(b"\n")
    if lines != expected:
        raise IndexFormatError(f"{member} has {lines} lines; {meta_name} says {expected}.")
    if not data:
        return
    parts = data.split(b"\n")
    for number, raw in enumerate(parts[:-1], start=1):
        where = f"{member} line {number}"
        if len(raw) > limits.max_line_bytes:
            raise IndexFormatError(f"{where} is longer than {limits.max_line_bytes} bytes.")
        yield where, _object(raw, where)


# --- reading ---------------------------------------------------------------------


@dataclass(frozen=True)
class DocMeta:
    """One document as listed in the metadata file."""

    file: str
    file_hash: str
    page_count: int
    n_pages: int
    n_chunks: int
    n_parents: int


@dataclass(frozen=True)
class Meta:
    """The validated metadata file."""

    format_version: int
    library_version: str
    created_at: str
    model: str
    dimension: int
    chunking: dict[str, Any]
    documents: list[DocMeta]
    n_chunks: int
    n_parents: int
    n_pages: int
    members: dict[str, tuple[str, int]]
    current: dict[str, Any] | None
    includes: dict[str, bool] | None = None
    sizes: dict[str, int] = field(default_factory=dict)
    history: tuple[int, int] | None = None  # sessions and turns


def read_member(source: Source, name: str, limit: int) -> bytes:
    """Read a whole member, never more than ``limit`` bytes, and check its size."""
    size = source.size(name)
    if size > limit:
        raise IndexFormatError(f"{name} is {size} bytes; the limit is {limit}.")
    try:
        with source.open(name) as stream:
            data = stream.read(limit + 1)
    except _READ_ERRORS as exc:
        raise IndexFormatError(f"{name} could not be read; it is damaged.") from exc
    if len(data) != size:
        raise IndexFormatError(f"{name} has {len(data)} bytes but its entry says {size}.")
    return data


def _limit_for(name: str, limits: Limits) -> int:
    if name == VECTORS:
        return limits.max_vector_bytes
    if name in (PROMPTS, FOLDER_META, ZIP_META):
        return limits.max_meta_bytes
    if name == HISTORY_LINES:
        return limits.max_history_bytes
    if name == TABLES_JSON:
        return limits.max_table_list_bytes
    if _is_table_data(name):
        return limits.max_tables_bytes
    return limits.max_text_bytes


def _is_table_data(name: str) -> bool:
    return name == TABLES_DB or TABLE_MEMBER.fullmatch(name) is not None


def _allowed_member(name: str, meta_name: str, version: int = FORMAT_VERSION) -> bool:
    """Whether this kind of index file can hold a member with this name."""
    if name in DATA_MEMBERS:
        return True
    if version < 2:
        return False
    if meta_name == ZIP_META:
        return (
            name in (DOCUMENTS, HISTORY_LINES, TABLES_JSON)
            or TABLE_MEMBER.fullmatch(name) is not None
        )
    return name in (DOCUMENTS, TABLES_JSON, TABLES_DB)


def check_container(source: Source, limits: Limits, meta_name: str) -> Meta:
    """Validate the metadata and the shape of the container; read no other member.

    Checks: format and version, schema, member names, declared against real sizes, size and
    compression-ratio limits, and counts. Raises ``IndexFormatError`` for anything wrong.
    """
    names = source.names()
    if len(names) != len(set(names)):
        raise IndexFormatError("the file lists the same member name twice.")
    for name in names:
        if name != meta_name and not _allowed_member(name, meta_name):
            raise IndexFormatError(f"unknown member in the file (name of {len(name)} characters).")
    if meta_name not in names:
        raise IndexFormatError(f"{meta_name} is missing: this is not a saved ChatboxRAG index.")
    raw = _object(read_member(source, meta_name, limits.max_meta_bytes), meta_name)
    meta = _parse_meta(raw, limits, meta_name)

    declared = set(meta.members)
    present = {name for name in names if name != meta_name}
    if missing := sorted(declared - present):
        raise IndexFormatError(f"{missing[0]} is listed in {meta_name} but missing.")
    if extra := sorted(present - declared):
        raise IndexFormatError(f"{extra[0]} is present but not listed in {meta_name}.")
    for required in (PAGES, CHUNKS, VECTORS):
        if required not in declared:
            raise IndexFormatError(f"{required} is missing.")
    if meta.includes is not None and meta.includes != {
        "prompts": PROMPTS in declared,
        "settings": meta.current is not None,
        "history": HISTORY_LINES in declared,
        "tables": TABLES_JSON in declared,
    }:
        raise IndexFormatError(f"{meta_name} says what it includes, but the content differs.")
    if (HISTORY_LINES in declared) != (meta.history is not None):
        raise IndexFormatError(f"{meta_name} must give the history counts exactly when it has one.")
    if (PARENTS in declared) != (meta.n_parents > 0):
        raise IndexFormatError(f"{PARENTS} must exist exactly when the index has parents.")

    table_data = {name for name in declared if _is_table_data(name)}
    if table_data and TABLES_JSON not in declared:
        raise IndexFormatError(f"the file has table data but no {TABLES_JSON}.")

    sizes: dict[str, int] = {}
    for name in sorted(declared):
        size = source.size(name)
        if size != meta.members[name][1]:
            raise IndexFormatError(
                f"{name} has {size} bytes, {meta_name} says {meta.members[name][1]}."
            )
        if size > _limit_for(name, limits):
            raise IndexFormatError(
                f"{name} is {size} bytes; the limit is {_limit_for(name, limits)}."
            )
        packed = source.compressed_size(name)
        if packed is not None and size >= limits.ratio_floor:
            ratio = limits.max_vector_ratio if name == VECTORS else limits.max_text_ratio
            if size > max(packed, 1) * ratio:
                raise IndexFormatError(
                    f"{name} expands more than {ratio} to 1 ({packed} to {size} bytes): "
                    "this looks like a compression bomb."
                )
        sizes[name] = size
    tables_size = sum(sizes[name] for name in table_data)
    if tables_size > limits.max_tables_bytes:
        raise IndexFormatError(
            f"the tables add up to {tables_size} bytes; the limit is {limits.max_tables_bytes}."
        )
    if sum(sizes.values()) - tables_size > limits.max_total_bytes:
        raise IndexFormatError(
            f"the members add up to {sum(sizes.values()) - tables_size} bytes; "
            f"the limit is {limits.max_total_bytes}."
        )
    if sizes[VECTORS] != meta.n_chunks * meta.dimension * 4:
        raise IndexFormatError(
            f"{VECTORS} has {sizes[VECTORS]} bytes; {meta.n_chunks} chunks of "
            f"{meta.dimension} numbers need {meta.n_chunks * meta.dimension * 4}."
        )
    return Meta(**{**meta.__dict__, "sizes": sizes})


_META_KEYS = {
    "format",
    "format_version",
    "library_version",
    "created_at",
    "embedding",
    "chunking",
    "documents",
    "n_chunks",
    "n_parents",
    "n_pages",
    "members",
    "includes",
    "current",
}
_CURRENT_KEYS = {"llm", "embeddings", "config"}


def _parse_meta(raw: dict[str, Any], limits: Limits, where: str) -> Meta:
    if raw.get("format") != FORMAT_NAME:
        raise IndexFormatError(f"{where} is not a ChatboxRAG index file.")
    version = _need(raw, "format_version", int, where)
    if version not in READABLE_VERSIONS:
        raise IndexFormatError(
            f"{where} has format version {version}; this library reads versions "
            f"{' and '.join(map(str, READABLE_VERSIONS))}."
        )
    with_history = where == ZIP_META and version >= 2
    _only(raw, _META_KEYS | ({"history"} if with_history else set()), where)
    library = _need(raw, "library_version", str, where, max_len=100)
    created = _need(raw, "created_at", str, where, max_len=100)
    embedding = _need(raw, "embedding", dict, where)
    _only(embedding, {"model", "dimension"}, f"{where} embedding")
    model = _need(embedding, "model", str, f"{where} embedding", max_len=300)
    dimension = _need(
        embedding, "dimension", int, f"{where} embedding", lo=0, hi=limits.max_dimension
    )
    chunking = _need(raw, "chunking", dict, where)
    _only(chunking, {"name", "settings"}, f"{where} chunking")
    chunking_name = _need(chunking, "name", str, f"{where} chunking", max_len=100)
    settings = _scalars(
        _need(chunking, "settings", dict, f"{where} chunking"), f"{where} chunking settings"
    )
    n_chunks = _need(raw, "n_chunks", int, where, lo=0, hi=limits.max_chunks)
    n_parents = _need(raw, "n_parents", int, where, lo=0, hi=limits.max_chunks)
    n_pages = _need(raw, "n_pages", int, where, lo=0, hi=limits.max_chunks)
    if (n_chunks == 0) != (dimension == 0):
        raise IndexFormatError(
            f"{where}: the dimension must be 0 exactly when there are no chunks."
        )

    documents: list[DocMeta] = []
    listed = _need(raw, "documents", list, where)
    if len(listed) > limits.max_chunks:
        raise IndexFormatError(f"{where} lists too many documents.")
    for i, entry in enumerate(listed, start=1):
        spot = f"{where} document {i}"
        if not isinstance(entry, dict):
            raise IndexFormatError(f"{spot} must be an object.")
        _only(entry, {"file", "file_hash", "page_count", "n_pages", "n_chunks", "n_parents"}, spot)
        documents.append(
            DocMeta(
                file=_file_name(_need(entry, "file", str, spot, max_len=255), spot),
                file_hash=_hash(_need(entry, "file_hash", str, spot), spot),
                page_count=_need(entry, "page_count", int, spot, lo=1),
                n_pages=_need(entry, "n_pages", int, spot, lo=1, hi=limits.max_chunks),
                n_chunks=_need(entry, "n_chunks", int, spot, lo=1),
                n_parents=_need(entry, "n_parents", int, spot, lo=0),
            )
        )
    if len({d.file_hash for d in documents}) != len(documents):
        raise IndexFormatError(f"{where} lists a document hash twice.")
    if len({d.file for d in documents}) != len(documents):
        raise IndexFormatError(f"{where} lists a file name twice.")
    totals = (sum(d.n_chunks for d in documents), sum(d.n_parents for d in documents))
    if totals != (n_chunks, n_parents) or sum(d.n_pages for d in documents) != n_pages:
        raise IndexFormatError(f"{where}: the document counts do not add up to the totals.")

    members: dict[str, tuple[str, int]] = {}
    declared = _need(raw, "members", dict, where)
    for name, entry in declared.items():
        if not _allowed_member(name, where, version):
            raise IndexFormatError(
                f"{where} lists an unknown member (name of {len(str(name))} characters)."
            )
        spot = f"{where} member {name}"
        if not isinstance(entry, dict):
            raise IndexFormatError(f"{spot} must be an object.")
        _only(entry, {"sha256", "size"}, spot)
        digest = _need(entry, "sha256", str, spot, max_len=64)
        if not re.fullmatch(r"[0-9a-f]{64}", digest):
            raise IndexFormatError(f"{spot}: sha256 must be 64 lowercase hex characters.")
        members[name] = (digest, _need(entry, "size", int, spot, lo=0))

    history = None
    if "history" in raw:
        counts = _need(raw, "history", dict, where)
        _only(counts, {"n_sessions", "n_turns"}, f"{where} history")
        history = (
            _need(counts, "n_sessions", int, f"{where} history", lo=0, hi=limits.max_chunks),
            _need(counts, "n_turns", int, f"{where} history", lo=0, hi=limits.max_chunks),
        )

    return Meta(
        format_version=version,
        library_version=library,
        created_at=created,
        model=model,
        dimension=dimension,
        chunking={"name": chunking_name, "settings": settings},
        documents=documents,
        n_chunks=n_chunks,
        n_parents=n_parents,
        n_pages=n_pages,
        members=members,
        current=_parse_current(
            raw.get("current"), f"{where} current", restricted=where == ZIP_META
        ),
        includes=_parse_includes(raw.get("includes"), where, with_history, version),
        history=history,
    )


def _parse_includes(
    value: Any, where: str, with_history: bool, version: int
) -> dict[str, bool] | None:
    """What the file says it contains besides the documents (checked against reality later)."""
    if value is None:
        return None
    if not isinstance(value, dict):
        raise IndexFormatError(f"{where} includes must be an object.")
    optional = ({"history"} if with_history else set()) | ({"tables"} if version >= 2 else set())
    _only(value, {"prompts", "settings"} | optional, where)
    out = {
        key: bool(_need(value, key, bool, f"{where} includes")) for key in ("prompts", "settings")
    }
    for key in ("history", "tables"):
        out[key] = key in value and bool(_need(value, key, bool, f"{where} includes"))
    return out


def _parse_current(value: Any, where: str, *, restricted: bool) -> dict[str, Any] | None:
    if value is None:
        return None
    if not isinstance(value, dict):
        raise IndexFormatError(f"{where} must be an object.")
    _only(value, _CURRENT_KEYS, where)
    out: dict[str, Any] = {}
    for key in ("llm", "embeddings"):
        if key in value:
            out[key] = _need(value, key, str, where, max_len=300)
    if "config" in value:
        config = _scalars(value["config"], f"{where} config")
        if "base_url" in config:
            raise IndexFormatError(
                f"{where} config contains a base_url. A base_url is never stored in an index file."
            )
        from chatboxrag.chunking import CHUNK_SETTING_NAMES
        from chatboxrag.config import CONFIG_FIELDS  # local imports: avoid a cycle

        allowed = set(CONFIG_FIELDS) - {"prompt_template"}  # a template travels in prompts.json
        if restricted:  # a .rag file carries only what export() writes
            allowed = {"top_k", "min_score", "chunking", *CHUNK_SETTING_NAMES}
        unknown = sorted(set(config) - allowed)
        if unknown:
            raise IndexFormatError(f"{where} config: setting {unknown[0]!r} is not allowed here.")
        out["config"] = config
    return out


def _verify(name: str, data: bytes, meta: Meta) -> None:
    if hashlib.sha256(data).hexdigest() != meta.members[name][0]:
        raise IndexFormatError(f"{name} does not match its checksum: it was damaged or edited.")


def _parse_prompts(data: bytes) -> dict[str, Any]:
    raw = _object(data, PROMPTS)
    _only(raw, {"rules", "template"}, PROMPTS)
    rules = _need(raw, "rules", list, PROMPTS)
    if len(rules) > 100 or any(not isinstance(r, str) or len(r) > 20_000 for r in rules):
        raise IndexFormatError(
            f"{PROMPTS}: rules must be up to 100 texts of up to 20000 characters."
        )
    for rule in rules:
        _utf8(rule, f"{PROMPTS}: a rule")
    template = raw.get("template", None)
    if template is not None and (not isinstance(template, str) or len(template) > 200_000):
        raise IndexFormatError(f"{PROMPTS}: template must be text or null.")
    if template is not None:
        _utf8(template, f"{PROMPTS}: the template")
    return {"rules": list(rules), "template": template}


_TURN_KEYS = {
    "session_id",
    "turn",
    "question",
    "answer",
    "asked_at",
    "llm",
    "sources",
    "route",
    "sql",
}


def _parse_history(data: bytes, limits: Limits, counts: tuple[int, int]) -> list[Turn]:
    """The turns of ``history.jsonl``; every session must be numbered 1, 2, 3, ..."""
    turns = []
    last: dict[str, int] = {}
    for where, row in _jsonl(data, HISTORY_LINES, limits, counts[1], ZIP_META):
        _only(row, _TURN_KEYS, where)
        session_id = _need(row, "session_id", str, where, max_len=100)
        number = _need(row, "turn", int, where, lo=1)
        if not session_id or number != last.get(session_id, 0) + 1:
            raise IndexFormatError(f"{where}: the turns of a session must be numbered from 1 on.")
        last[session_id] = number
        try:
            asked_at = datetime.fromisoformat(_need(row, "asked_at", str, where, max_len=100))
            if asked_at.utcoffset() is None:
                raise ValueError("no time zone")
            asked_at.astimezone()  # a time at the very edge of the calendar cannot be converted
        except (ValueError, OverflowError, OSError):
            raise IndexFormatError(
                f"{where}: field 'asked_at' must be a time with a time zone."
            ) from None
        sources = []
        for item in _need(row, "sources", list, where):
            if not isinstance(item, dict):
                raise IndexFormatError(f"{where}: a source must be an object.")
            _only(item, {"file", "page", "page_end"}, f"{where} source")
            page = _need(item, "page", int, where, lo=1)
            sources.append(
                TurnSource(
                    file=_file_name(_need(item, "file", str, where, max_len=255), where),
                    page=page,
                    page_end=_need(item, "page_end", int, where, lo=page),
                )
            )
        turns.append(
            Turn(
                session_id=session_id,
                turn=number,
                question=_need(row, "question", str, where),
                answer=_need(row, "answer", str, where),
                asked_at=asked_at,
                sources=sources,
                llm=_need(row, "llm", str, where, max_len=1000),
                route=None if _is_null(row, "route", where) else _parse_route(row["route"], where),
                sql=None if _is_null(row, "sql", where) else _need(row, "sql", str, where),
            )
        )
    if len(last) != counts[0]:
        raise IndexFormatError(
            f"{HISTORY_LINES} has {len(last)} sessions; {ZIP_META} says {counts[0]}."
        )
    return turns


def _is_null(row: Mapping[str, Any], key: str, where: str) -> bool:
    if key not in row:
        raise IndexFormatError(f"{where}: field {key!r} is missing.")
    return row[key] is None


def _parse_route(value: Any, where: str) -> Route:
    if not isinstance(value, dict):
        raise IndexFormatError(f"{where}: field 'route' must be an object.")
    _only(value, {"source", "decided_by", "reason"}, f"{where} route")
    source = _need(value, "source", str, where)
    decided_by = _need(value, "decided_by", str, where)
    if source not in get_args(RouteSource) or decided_by not in get_args(RouteDecision):
        raise IndexFormatError(f"{where}: field 'route' has an unknown value.")
    return Route(
        source=source,
        decided_by=decided_by,
        reason=_need(value, "reason", str, where, max_len=10_000),
    )


_DOCUMENT_KEYS = {"file", "file_hash", "n_pages", "description", "description_source"}


def _parse_documents(
    data: bytes, docs: Mapping[str, DocMeta], meta_name: str
) -> dict[str, tuple[str, DescriptionSource]]:
    """``documents.json``: the description of every listed document, by file hash."""
    rows = _json(data, DOCUMENTS)
    if not isinstance(rows, list) or len(rows) != len(docs):
        raise IndexFormatError(f"{DOCUMENTS} must list the {len(docs)} documents of {meta_name}.")
    out: dict[str, tuple[str, DescriptionSource]] = {}
    for number, row in enumerate(rows, start=1):
        where = f"{DOCUMENTS} document {number}"
        if not isinstance(row, dict):
            raise IndexFormatError(f"{where} must be an object.")
        _only(row, _DOCUMENT_KEYS, where)
        file_hash = _hash(_need(row, "file_hash", str, where), where)
        doc = _known(docs, file_hash, row, where)
        if file_hash in out or _need(row, "n_pages", int, where) != doc.n_pages:
            raise IndexFormatError(f"{where}: listed twice, or its pages differ from {meta_name}.")
        source = _need(row, "description_source", str, where)
        if source not in get_args(DescriptionSource):
            raise IndexFormatError(f"{where}: field 'description_source' has an unknown value.")
        out[file_hash] = (_plain(row, "description", where, MAX_DESCRIPTION), source)
    return out


def _plain(row: Mapping[str, Any], key: str, where: str, limit: int) -> str:
    """A description as ``catalog.clean_text`` leaves it: one line, no control characters."""
    text: str = _need(row, key, str, where, max_len=limit)
    if clean_text(text) != text:
        raise IndexFormatError(f"{where}: field {key!r} must be one line of plain text.")
    return text


_TABLE_KEYS = {
    "name",
    "file",
    "sheet",
    "file_hash",
    "n_rows",
    "columns",
    "size_bytes",
    "description",
    "meanings",
}


def _parse_tables(data: bytes, limits: Limits, meta_name: str) -> list[TableRecord]:
    """``tables.json``: the tables the data files must hold."""
    in_zip = meta_name == ZIP_META
    rows = _json(data, TABLES_JSON)
    if not isinstance(rows, list) or len(rows) > MAX_TABLES:
        raise IndexFormatError(f"{TABLES_JSON} must be a list of at most {MAX_TABLES} tables.")
    records: list[TableRecord] = []
    for number, row in enumerate(rows, start=1):
        where = f"{TABLES_JSON} table {number}"
        if not isinstance(row, dict):
            raise IndexFormatError(f"{where} must be an object.")
        _only(row, _TABLE_KEYS if in_zip else _TABLE_KEYS | {"values"}, where)
        name = _need(row, "name", str, where)
        if not TABLE_NAME.fullmatch(name):
            raise IndexFormatError(f"{where}: the name is not a valid table name.")
        columns: list[tuple[str, str]] = []
        for column in _need(row, "columns", list, where):
            if (
                not isinstance(column, list)
                or len(column) != 2
                or not all(isinstance(part, str) for part in column)
                or not 1 <= len(column[0]) <= MAX_COLUMN_NAME
                or not column[0].isprintable()
                or not COLUMN_TYPE.fullmatch(column[1])
            ):
                raise IndexFormatError(f"{where}: a column needs a name and an allowed type.")
            columns.append((column[0], column[1]))
        if not 1 <= len(columns) <= MAX_COLUMNS:
            raise IndexFormatError(f"{where} must have 1 to {MAX_COLUMNS} columns.")
        if len({column.casefold() for column, _ in columns}) != len(columns):
            raise IndexFormatError(f"{where} has two columns with the same name.")
        meanings = _need(row, "meanings", dict, where) if "meanings" in row else {}
        if not set(meanings) <= {column for column, _ in columns}:
            raise IndexFormatError(f"{where}: field 'meanings' names a column that is not listed.")
        for column in meanings:
            _plain(meanings, column, f"{where} meanings", MAX_MEANING)
        info = TableInfo(
            name=name,
            file=_file_name(_need(row, "file", str, where, max_len=255), where),
            sheet=None
            if _is_null(row, "sheet", where)
            else _need(row, "sheet", str, where, max_len=255),
            file_hash=_hash(_need(row, "file_hash", str, where), where),
            n_rows=_need(row, "n_rows", int, where, lo=0),
            columns=columns,
            size_bytes=_need(row, "size_bytes", int, where, lo=0),
            # Missing in saves made before descriptions existed.
            description=_plain(row, "description", where, MAX_DESCRIPTION)
            if "description" in row
            else "",
            meanings=meanings,
        )
        values = {} if in_zip else _parse_values(_need(row, "values", dict, where), columns, where)
        records.append(TableRecord(info, values))
    if len({record.info.name for record in records}) != len(records):
        raise IndexFormatError(f"{TABLES_JSON} lists a table twice.")
    if in_zip and sum(record.info.n_rows for record in records) > MAX_EXPORT_ROWS:
        raise IndexFormatError(f"the tables have more than {MAX_EXPORT_ROWS} rows.")
    return records


def _parse_values(
    value: dict[str, Any], columns: list[tuple[str, str]], where: str
) -> dict[str, list[str]]:
    text_columns = {name for name, kind in columns if kind == "VARCHAR"}
    for column, values in value.items():
        if (
            column not in text_columns
            or not isinstance(values, list)
            or len(values) > VALUES_PER_COLUMN
            or not all(isinstance(v, str) and len(v) <= VALUE_CHARS for v in values)
        ):
            raise IndexFormatError(f"{where}: field 'values' is malformed.")
    return value


def _read_tables(
    source: Source, limits: Limits, meta: Meta, meta_name: str
) -> tuple[list[TableRecord], dict[str, tuple[str, int]]]:
    """The listed tables, and the members with their data after checking the checksums."""
    data = read_member(source, TABLES_JSON, limits.max_table_list_bytes)
    _verify(TABLES_JSON, data, meta)
    records = _parse_tables(data, limits, meta_name)
    if meta_name == ZIP_META:
        expected = {f"tables/{record.info.name}.parquet" for record in records}
    else:
        expected = {TABLES_DB} if records else set()
    found = {name: entry for name, entry in meta.members.items() if _is_table_data(name)}
    if set(found) != expected:
        raise IndexFormatError(f"the table data does not match the tables in {TABLES_JSON}.")
    for name, entry in found.items():
        try:
            with source.open(name) as stream:
                digest = file_digest(stream)
        except _READ_ERRORS as exc:
            raise IndexFormatError(f"{name} could not be read; it is damaged.") from exc
        if digest != entry:
            raise IndexFormatError(f"{name} does not match its checksum; it is damaged or edited.")
    return records, found


def decode(source: Source, limits: Limits, meta_name: str) -> IndexData:
    """Read, check and return a whole index.

    Raises:
        IndexFormatError: Anything is damaged, over a limit, inconsistent or not understood.
    """
    return _decode(source, limits, meta_name, load_vectors=True)[0]


def _decode(
    source: Source, limits: Limits, meta_name: str, *, load_vectors: bool
) -> tuple[IndexData, Meta]:
    """``decode``; with ``load_vectors=False`` the vectors file is only checked for its size."""
    meta = check_container(source, limits, meta_name)
    docs = {d.file_hash: d for d in meta.documents}

    pages_by_doc: dict[str, dict[int, str]] = {h: {} for h in docs}
    pages_data = read_member(source, PAGES, limits.max_text_bytes)
    _verify(PAGES, pages_data, meta)
    for where, row in _jsonl(pages_data, PAGES, limits, meta.n_pages, meta_name):
        _only(row, {"file_hash", "page", "text"}, where)
        file_hash = _need(row, "file_hash", str, where)
        if file_hash not in docs:
            raise IndexFormatError(f"{where}: the document is not listed in {meta_name}.")
        page = _need(row, "page", int, where, lo=1, hi=docs[file_hash].page_count)
        text = _need(row, "text", str, where)
        if not text.strip() or page in pages_by_doc[file_hash]:
            raise IndexFormatError(f"{where}: empty text or a page listed twice.")
        pages_by_doc[file_hash][page] = text
    del pages_data
    for file_hash, doc in docs.items():
        if len(pages_by_doc[file_hash]) != doc.n_pages:
            raise IndexFormatError(
                f"{PAGES}: a document has a different number of pages than listed."
            )

    parents: dict[str, ParentRecord] = {}
    if PARENTS in meta.members:
        parent_data = read_member(source, PARENTS, limits.max_text_bytes)
        _verify(PARENTS, parent_data, meta)
        for where, row in _jsonl(parent_data, PARENTS, limits, meta.n_parents, meta_name):
            _only(row, {"id", "file", "file_hash", "page", "page_end", "text"}, where)
            file_hash = _need(row, "file_hash", str, where)
            doc = _known(docs, file_hash, row, where)
            parent_id = _need(row, "id", str, where, max_len=512)
            if not re.fullmatch(re.escape(file_hash) + r":\d+", parent_id) or parent_id in parents:
                raise IndexFormatError(f"{where}: the id is malformed or repeated.")
            page, page_end = _page_range(row, doc, where)
            text = _need(row, "text", str, where)
            if not text.strip():
                raise IndexFormatError(f"{where}: empty text.")
            parents[parent_id] = ParentRecord(parent_id, text, doc.file, file_hash, page, page_end)
        del parent_data
    if len(parents) != meta.n_parents:
        raise IndexFormatError(
            f"{PARENTS} has {len(parents)} lines; {meta_name} says {meta.n_parents}."
        )

    chunks: list[Chunk] = []
    seen: set[str] = set()
    used: set[str] = set()
    chunk_data = read_member(source, CHUNKS, limits.max_text_bytes)
    _verify(CHUNKS, chunk_data, meta)
    for where, row in _jsonl(chunk_data, CHUNKS, limits, meta.n_chunks, meta_name):
        _only(
            row,
            {"id", "file", "file_hash", "page", "page_end", "text", "parent_id", "child_index"},
            where,
        )
        file_hash = _need(row, "file_hash", str, where)
        doc = _known(docs, file_hash, row, where)
        chunk_id = _need(row, "id", str, where, max_len=512)
        page, page_end = _page_range(row, doc, where)
        text = _need(row, "text", str, where)
        if not text.strip() or chunk_id in seen:
            raise IndexFormatError(f"{where}: empty text or an id used twice.")
        seen.add(chunk_id)
        prefix = re.escape(file_hash)
        if "parent_id" in row or "child_index" in row:
            parent_id = _need(row, "parent_id", str, where, max_len=512)
            child_index = _need(row, "child_index", int, where, lo=0)
            if parent_id not in parents:
                raise IndexFormatError(f"{where}: its parent does not exist.")
            if (
                chunk_id != f"{parent_id}.{child_index}"
                or parents[parent_id].file_hash != file_hash
            ):
                raise IndexFormatError(
                    f"{where}: the id does not match its parent and child index."
                )
            used.add(parent_id)
            parent = parents[parent_id]
            chunks.append(
                Chunk(
                    chunk_id,
                    parent.text,
                    doc.file,
                    file_hash,
                    page,
                    page_end,
                    text,
                    parent,
                    child_index,
                )
            )
        else:
            if meta.n_parents or not re.fullmatch(prefix + r":\d+", chunk_id):
                raise IndexFormatError(f"{where}: the id is malformed.")
            chunks.append(Chunk(chunk_id, text, doc.file, file_hash, page, page_end, text))
    del chunk_data
    if len(chunks) != meta.n_chunks:
        raise IndexFormatError(
            f"{CHUNKS} has {len(chunks)} lines; {meta_name} says {meta.n_chunks}."
        )
    if used != set(parents):
        raise IndexFormatError(f"{PARENTS}: a parent has no children.")
    for file_hash, doc in docs.items():
        if sum(1 for c in chunks if c.file_hash == file_hash) != doc.n_chunks:
            raise IndexFormatError(
                f"{CHUNKS}: a document has a different number of chunks than listed."
            )
        if sum(1 for p in parents.values() if p.file_hash == file_hash) != doc.n_parents:
            raise IndexFormatError(
                f"{PARENTS}: a document has a different number of parents than listed."
            )

    if load_vectors:
        vector_data = read_member(source, VECTORS, limits.max_vector_bytes)
        _verify(VECTORS, vector_data, meta)
        vectors = np.frombuffer(vector_data, dtype="<f4").reshape(meta.n_chunks, meta.dimension)
        vectors = vectors.astype(np.float32, copy=False)
        if vectors.size and not np.isfinite(vectors).all():
            raise IndexFormatError(f"{VECTORS} holds a value that is not a number.")
    else:
        vectors = np.zeros((0, meta.dimension), dtype=np.float32)  # size was checked already

    prompts = None
    if PROMPTS in meta.members:
        prompt_data = read_member(source, PROMPTS, limits.max_meta_bytes)
        _verify(PROMPTS, prompt_data, meta)
        prompts = _parse_prompts(prompt_data)

    history = None
    if meta.history is not None:
        history_data = read_member(source, HISTORY_LINES, limits.max_history_bytes)
        _verify(HISTORY_LINES, history_data, meta)
        history = _parse_history(history_data, limits, meta.history)

    tables: list[TableRecord] | None = None
    table_members: dict[str, tuple[str, int]] = {}
    if TABLES_JSON in meta.members:
        tables, table_members = _read_tables(source, limits, meta, meta_name)

    described: dict[str, tuple[str, DescriptionSource]] = {}
    if DOCUMENTS in meta.members:
        catalog = read_member(source, DOCUMENTS, limits.max_text_bytes)
        _verify(DOCUMENTS, catalog, meta)
        described = _parse_documents(catalog, docs, meta_name)
    documents = []
    for d in meta.documents:
        texts = pages_by_doc[d.file_hash]
        pages = [Page(n, texts[n]) for n in sorted(texts)]
        # A save without documents.json: describe the document as add() would.
        about = described.get(d.file_hash) or (describe([p.text for p in pages]), "auto")
        documents.append(LoadedPDF(d.file, d.file_hash, d.page_count, pages, *about))
    data = IndexData(
        embedding_model=meta.model,
        dimension=meta.dimension,
        chunking=meta.chunking,
        documents=documents,
        chunks=chunks,
        vectors=vectors,
        parents=sorted(parents.values(), key=lambda p: p.id),
        created_at=meta.created_at,
        library_version=meta.library_version,
        prompts=prompts,
        current=meta.current,
        history=history,
        tables=tables,
        table_members=table_members,
    )
    return data, meta


def _known(
    docs: Mapping[str, DocMeta], file_hash: str, row: Mapping[str, Any], where: str
) -> DocMeta:
    if file_hash not in docs:
        raise IndexFormatError(f"{where}: the document is not listed in the metadata.")
    file = _file_name(_need(row, "file", str, where, max_len=255), where)
    if file != docs[file_hash].file:
        raise IndexFormatError(f"{where}: the file name differs from the one listed for its hash.")
    return docs[file_hash]


def _page_range(row: Mapping[str, Any], doc: DocMeta, where: str) -> tuple[int, int]:
    page = _need(row, "page", int, where, lo=1, hi=doc.page_count)
    page_end = _need(row, "page_end", int, where, lo=page, hi=doc.page_count)
    return page, page_end


# --- inspecting ------------------------------------------------------------------


def summarize(
    source: Source, limits: Limits, meta_name: str, kind: str, size_on_disk: int, path: str
) -> IndexSummary:
    """Describe an index file without building an index or reading its vectors.

    Applies every check ``decode`` does (container, checksums, schemas, counts, cross
    references, limits) except those that need the content of the vectors: the size of
    ``vectors.f32`` is compared with the counts instead, and its checksum is not verified.
    The vectors are never read into memory.
    """
    data, meta = _decode(source, limits, meta_name, load_vectors=False)
    rules: list[str] = []
    template: str | None = None
    has_prompts = PROMPTS in meta.members
    if data.prompts is not None:
        rules, template = data.prompts["rules"], data.prompts["template"]
    return IndexSummary(
        path=path,
        kind=kind,
        format_version=meta.format_version,
        library_version=meta.library_version,
        created_at=meta.created_at,
        embedding_model=meta.model,
        dimension=meta.dimension,
        chunking_name=meta.chunking["name"],
        chunking_settings=dict(meta.chunking["settings"]),
        documents=[
            SavedDocument(d.file, d.file_hash, d.n_pages, d.page_count, d.n_chunks, d.n_parents)
            for d in meta.documents
        ],
        n_chunks=meta.n_chunks,
        n_parents=meta.n_parents,
        n_pages=meta.n_pages,
        size_bytes=size_on_disk,
        has_prompts=has_prompts,
        prompt_rules=rules,
        prompt_template=template,
        has_settings=meta.current is not None,
        settings=meta.current,
        has_history=meta.history is not None,
        n_sessions=meta.history[0] if meta.history else 0,
        n_turns=meta.history[1] if meta.history else 0,
        tables=[
            TableSummary(r.info.name, r.info.n_rows, r.info.columns) for r in data.tables or []
        ],
    )
