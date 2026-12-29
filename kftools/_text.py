"""Text input for validated paths, with gzip selected by filename."""

import gzip
import zlib
from pathlib import Path
from typing import TextIO

# gzip can report truncation or invalid DEFLATE data while consuming the stream.
READ_ERRORS = (OSError, UnicodeDecodeError, EOFError, zlib.error)


def _open_gzip(path: str | Path) -> TextIO | None:
    if str(path).lower().endswith(".gz"):
        return gzip.open(path, "rt", encoding="utf-8")
    return None


def open_text(path: str, *, plain_encoding: str | None = None) -> TextIO:
    """Open gzip as UTF-8 and retain the caller's encoding for plain files."""
    stream = _open_gzip(path)
    return stream if stream is not None else open(path, encoding=plain_encoding)


def read_text(path: Path) -> str:
    stream = _open_gzip(path)
    if stream is None:
        return path.read_text()
    with stream:
        return stream.read()
