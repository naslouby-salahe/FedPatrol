import hashlib
import os
import stat
from pathlib import Path

import pytest
from pydantic import field_serializer
from pydantic_core import PydanticSerializationError

from fedpatrol.runtime.storage import file_digest, write_record
from fedpatrol.types import (
    FileName,
    FrozenRecord,
)


class _Note(FrozenRecord):
    dataset: FileName


class _Unserializable(FrozenRecord):
    dataset: FileName

    @field_serializer("dataset")
    def refuse(self, _value: FileName) -> FileName:
        raise ValueError("cannot serialize")


def test_file_digest_is_the_sha256_of_the_bytes(tmp_path: Path) -> None:
    target = tmp_path / "payload"
    target.write_bytes(b"abc")
    assert file_digest(target) == hashlib.sha256(b"abc").hexdigest()


def test_record_is_written_into_a_new_directory(tmp_path: Path) -> None:
    target = tmp_path / "nested" / "note.json"
    write_record(target, _Note(dataset=FileName("first")))
    assert _Note.model_validate_json(target.read_bytes()).dataset == "first"
    assert list(target.parent.iterdir()) == [target]


def test_failed_write_keeps_the_first_record_and_leaves_no_partial_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    target = tmp_path / "records" / "note.json"
    write_record(target, _Note(dataset=FileName("first")))

    def refuse(_source: Path, _target: Path) -> Path:
        raise OSError("disk full")

    monkeypatch.setattr(Path, "replace", refuse)
    second = _Note(dataset=FileName("second"))
    with pytest.raises(OSError, match="disk full"):
        write_record(target, second)
    assert _Note.model_validate_json(target.read_bytes()).dataset == "first"
    assert list(target.parent.iterdir()) == [target]


def test_record_that_cannot_be_serialized_leaves_nothing_behind(tmp_path: Path) -> None:
    target = tmp_path / "records" / "note.json"
    record = _Unserializable(dataset=FileName("first"))
    with pytest.raises(PydanticSerializationError):
        write_record(target, record)
    assert not (tmp_path / "records").exists()


def test_written_records_follow_the_usual_file_permissions() -> None:
    mask = os.umask(0o022)
    try:
        target = Path("records") / "record.json"
        write_record(target, _Note(dataset=FileName("sample")))
    finally:
        _ = os.umask(mask)
    assert stat.S_IMODE(target.stat().st_mode) == 0o644
    assert list(target.parent.iterdir()) == [target]
