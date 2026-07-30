"""Content-addressed artifact storage on local disk.

Layout under `settings.ARTIFACT_ROOT` (absolute, validated at import):

    tmp/<uuid4>.part                            streamed upload, renamed on completion
    originals/<sha[:2]>/<sha>/original<ext>     the bytes as uploaded, mode 0444
    parsed/<sha[:2]>/<sha>/content.md           canonical text, tables inline
    parsed/<sha[:2]>/<sha>/docling.json         doc.export_to_dict(), images referenced
    parsed/<sha[:2]>/<sha>/images/<nnnn>.png    extracted pictures

Three properties this module exists to guarantee:

**Absolute root, relative records.** Every path stored in the database is relative
to the root; `absolute()` is the only way back. The POC stored `extracted_data/...`
resolved against the process CWD, so running a script from another directory made
every document silently unreadable. A consequence worth having: the whole tree can
be moved with no migration.

**Atomic writes.** Every write goes to a sibling `*.part`, is flushed and fsynced,
then `os.replace`d into place. The POC wrote directly to the destination and used
`os.path.exists()` as its "already processed" check, so a crash mid-write left a
truncated `.md` that it then treated as complete forever.

**Traversal is structurally impossible.** `absolute()` resolves and asserts the root
is a parent. Nothing derived from a filename, an archive member, or an email
attachment header is ever used as a path component -- those become metadata, and the
bytes are addressed by their own hash instead.

No `_COMPLETE` sentinel files: the `documents.indexed_at` column is the completion
marker, and it is set in the same transaction as the chunk rows. A filesystem
sentinel would be a second source of truth that could disagree.
"""

from __future__ import annotations

import os
import shutil
import tempfile
import uuid
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from pathlib import Path, PurePosixPath
from typing import BinaryIO

from graph_rag.config import settings
from graph_rag.storage.hashing import is_valid_sha256

CONTENT_MD_NAME = "content.md"
DOCLING_JSON_NAME = "docling.json"
IMAGES_DIRNAME = "images"

_ORIGINALS = "originals"
_PARSED = "parsed"
_TMP = "tmp"


class StorageError(RuntimeError):
    """Raised for a storage misconfiguration or a rejected path."""


def artifact_root() -> Path:
    """The configured root, asserted absolute.

    `settings.validate_settings()` already checks this at import; re-checked here
    because this function is the gateway every other path goes through.
    """
    root = Path(settings.ARTIFACT_ROOT)
    if not root.is_absolute():
        raise StorageError(f"ARTIFACT_ROOT must be absolute, got {root!r}")
    return root


def ensure_root() -> Path:
    """Create the directory tree and prove it is writable. Idempotent.

    Called from the FastAPI lifespan *before* the worker thread starts, so a
    misconfigured root fails at boot rather than on the first upload.
    """
    root = artifact_root()
    for name in (_ORIGINALS, _PARSED, _TMP):
        (root / name).mkdir(parents=True, exist_ok=True)

    # An actual write, not os.access(): the latter checks permission bits and
    # cheerfully passes on a read-only mount or a full disk.
    probe = root / _TMP / f".writable-{uuid.uuid4().hex}"
    try:
        probe.write_bytes(b"ok")
        probe.unlink()
    except OSError as exc:
        raise StorageError(f"ARTIFACT_ROOT {root} is not writable: {exc}") from exc
    return root


# --- path algebra -----------------------------------------------------------


def _shard(sha256: str) -> str:
    """Two-hex fan-out, so no directory ends up with a million entries."""
    if not is_valid_sha256(sha256):
        raise StorageError(f"not a lowercase sha256 hex digest: {sha256!r}")
    return sha256[:2]


def original_dir(sha256: str) -> Path:
    return artifact_root() / _ORIGINALS / _shard(sha256) / sha256


def parsed_dir(sha256: str) -> Path:
    return artifact_root() / _PARSED / _shard(sha256) / sha256


def images_dir(sha256: str) -> Path:
    return parsed_dir(sha256) / IMAGES_DIRNAME


def rel(path: Path) -> str:
    """Absolute path -> POSIX path relative to the root. Raises if outside it.

    Database columns store the result of this function, never a `Path` and never an
    absolute string.
    """
    root = artifact_root().resolve()
    resolved = Path(path).resolve()
    try:
        return resolved.relative_to(root).as_posix()
    except ValueError as exc:
        raise StorageError(f"{path} is outside ARTIFACT_ROOT {root}") from exc


def absolute(rel_path: str) -> Path:
    """Relative POSIX path -> absolute path, with a traversal guard.

    This is the only way a path from the database becomes a filesystem path, so it
    is the single choke point where `../../etc/passwd` gets rejected. Both the
    lexical check and the post-resolve containment check are kept: the first
    catches the obvious case with a clear message, the second catches symlinks.
    """
    if not rel_path:
        raise StorageError("empty relative path")

    pure = PurePosixPath(rel_path)
    if pure.is_absolute():
        raise StorageError(f"expected a relative path, got {rel_path!r}")
    if ".." in pure.parts:
        raise StorageError(f"path escapes the artifact root: {rel_path!r}")

    root = artifact_root().resolve()
    resolved = (root / pure).resolve()
    if resolved != root and root not in resolved.parents:
        raise StorageError(f"path escapes the artifact root: {rel_path!r}")
    return resolved


# --- atomic writes ----------------------------------------------------------


def _atomic_write(target: Path, write: Callable[[BinaryIO], None]) -> Path:
    """Write via a sibling `*.part`, fsync, then `os.replace`.

    `os.replace` is atomic within a filesystem, and the `.part` file is a sibling
    precisely so that guarantee holds. Implemented once, used by every writer, so
    non-atomicity cannot creep back in one caller at a time.
    """
    target.parent.mkdir(parents=True, exist_ok=True)
    part = target.with_name(f"{target.name}.{uuid.uuid4().hex[:8]}.part")
    try:
        with part.open("wb") as handle:
            write(handle)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(part, target)
    except BaseException:
        part.unlink(missing_ok=True)
        raise
    return target


def write_bytes(target: Path, data: bytes) -> Path:
    return _atomic_write(target, lambda handle: handle.write(data))


def write_text(target: Path, text: str) -> Path:
    return _atomic_write(target, lambda handle: handle.write(text.encode("utf-8")))


def read_text(rel_path: str) -> str:
    return absolute(rel_path).read_text(encoding="utf-8")


def load_json(rel_path: str) -> dict:
    import json

    return json.loads(read_text(rel_path))


# --- temp scratch -----------------------------------------------------------


def new_temp_path(suffix: str = ".part") -> Path:
    """A unique path under `<root>/tmp`.

    Under the root rather than `/tmp` so that the later `os.replace` into
    `originals/` is a same-filesystem rename and therefore atomic. The POC wrote
    temp files as `temp_<name>` *into the shared output directory*, which collided
    under any concurrency and left debris on crash.
    """
    root = artifact_root()
    (root / _TMP).mkdir(parents=True, exist_ok=True)
    return root / _TMP / f"{uuid.uuid4().hex}{suffix}"


@contextmanager
def job_tmp(job_id: object) -> Iterator[Path]:
    """A scratch directory for one job, removed on exit even on failure.

    Used by handlers that must materialise a real file for an external tool
    (LibreOffice, extract_msg) rather than a stream.
    """
    root = artifact_root()
    (root / _TMP).mkdir(parents=True, exist_ok=True)
    path = Path(tempfile.mkdtemp(prefix=f"job-{job_id}-", dir=root / _TMP))
    try:
        yield path
    finally:
        shutil.rmtree(path, ignore_errors=True)


# --- commit an upload -------------------------------------------------------


def commit_original(temp_path: Path, sha256: str, filename: str) -> str:
    """Move a completed upload into `originals/` and return its relative path.

    Idempotent: if these bytes are already stored we discard the temp file and
    return the existing path. Two uploads of the same content therefore share one
    blob, which is the dedupe the POC's filename-derived directories could not do.

    `filename` contributes only its *extension*, and only after sanitising. The
    name itself is never a path component -- the sha is.
    """
    suffix = _safe_suffix(filename)
    target = original_dir(sha256) / f"original{suffix}"

    if target.exists():
        temp_path.unlink(missing_ok=True)
        return rel(target)

    target.parent.mkdir(parents=True, exist_ok=True)
    os.replace(temp_path, target)
    # Read-only: an original is immutable by definition, and this makes an
    # accidental overwrite fail loudly instead of silently corrupting the record.
    target.chmod(0o444)
    return rel(target)


def _safe_suffix(filename: str) -> str:
    """The extension of `filename`, sanitised, or "" if there isn't a usable one.

    Deliberately strict: lowercase alphanumerics only, at most 12 characters. A
    filename like `x.tar.gz` yields `.gz`, and anything stranger yields "". The
    suffix is cosmetic -- it makes the stored file recognisable to a human browsing
    the tree -- so there is no reason to accept anything risky.
    """
    suffix = PurePosixPath(filename).suffix.lower().lstrip(".")
    if not suffix or len(suffix) > 12 or not suffix.isalnum():
        return ""
    return f".{suffix}"


def delete_document_artifacts(sha256: str) -> None:
    """Remove both the original and the parsed output for one content hash.

    Used by `DELETE /api/documents/{id}`. Tolerant of missing directories so a
    partially-written document can still be cleaned up.
    """
    for directory in (original_dir(sha256), parsed_dir(sha256)):
        if not directory.exists():
            continue
        # chmod the read-only original back to writable, or rmtree fails on it.
        for child in directory.rglob("*"):
            if child.is_file():
                child.chmod(0o644)
        shutil.rmtree(directory, ignore_errors=True)
