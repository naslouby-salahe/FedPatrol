import hashlib
from collections.abc import Generator, Mapping
from contextlib import contextmanager
from pathlib import Path

import numpy as np

from fedpatrol.paths import partial_path
from fedpatrol.runtime.logs import step
from fedpatrol.types import (
    ArrayName,
    DigestAlgorithm,
    FigureBytes,
    FileDigest,
    FileName,
    FrozenRecord,
    StoredArray,
    TableText,
    TextEncoding,
)


def fingerprint(record: FrozenRecord) -> FileDigest:
    text = record.model_dump_json().encode(TextEncoding.UTF8)
    return FileDigest(hashlib.sha256(text).hexdigest())


@step
def file_digest(path: Path) -> FileDigest:
    with path.open("rb") as handle:
        return FileDigest(hashlib.file_digest(handle, DigestAlgorithm.SHA256).hexdigest())


@step
def sources_fingerprint(files: Mapping[FileName, Path]) -> FileDigest:
    combined = hashlib.sha256()
    for name, path in sorted(files.items()):
        combined.update(f"{name} {file_digest(path)}\n".encode(TextEncoding.UTF8))
    return FileDigest(combined.hexdigest())


@contextmanager
def _atomic(path: Path) -> Generator[Path]:
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = partial_path(path)
    try:
        yield partial
        _ = partial.replace(path)
    finally:
        partial.unlink(missing_ok=True)


@step
def write_record(path: Path, record: FrozenRecord) -> None:
    payload = record.model_dump_json()
    with _atomic(path) as partial:
        _ = partial.write_text(payload, encoding=TextEncoding.UTF8)


@step
def write_text(path: Path, text: TableText) -> None:
    with _atomic(path) as partial:
        _ = partial.write_text(text, encoding=TextEncoding.UTF8)


@step
def write_figure(path: Path, image: FigureBytes) -> None:
    with _atomic(path) as partial:
        _ = partial.write_bytes(image)


@step
def write_arrays(path: Path, arrays: Mapping[ArrayName, StoredArray]) -> None:
    with _atomic(path) as partial, partial.open("wb") as handle:
        np.savez(handle, allow_pickle=False, **arrays)
