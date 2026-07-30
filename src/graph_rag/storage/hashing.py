"""SHA-256 helpers. The content hash is the identity of a document.

Why hashing gets its own module: the upload path must hash and write in a single
pass over the bytes (a 64 MB upload should not be read twice, nor held in RAM), and
`sha256_stream` is the one place that loop lives.
"""

from __future__ import annotations

import hashlib
from collections.abc import Iterator
from pathlib import Path
from typing import BinaryIO, Final

_CHUNK: Final[int] = 1024 * 1024

SHA256_HEX_LENGTH: Final[int] = 64


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_of_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while block := handle.read(_CHUNK):
            digest.update(block)
    return digest.hexdigest()


def sha256_stream(
    chunks: Iterator[bytes], sink: BinaryIO, *, max_bytes: int | None = None
) -> tuple[str, int]:
    """Write `chunks` to `sink` while hashing, in one pass. Returns (hex, size).

    Raises `ValueError` as soon as the running total exceeds `max_bytes`, so an
    oversized upload is rejected mid-stream rather than after being fully read to
    disk. The caller is responsible for unlinking the partial file.
    """
    digest = hashlib.sha256()
    total = 0
    for block in chunks:
        total += len(block)
        if max_bytes is not None and total > max_bytes:
            raise ValueError(f"exceeded {max_bytes} bytes (read {total})")
        digest.update(block)
        sink.write(block)
    return digest.hexdigest(), total


def is_valid_sha256(value: str) -> bool:
    """True for exactly 64 lowercase hex characters.

    Used to validate any sha that arrives from outside the process before it is
    interpolated into a filesystem path -- a hash is the one path component we do
    build from data, so it gets checked.
    """
    if len(value) != SHA256_HEX_LENGTH:
        return False
    return all(char in "0123456789abcdef" for char in value)
