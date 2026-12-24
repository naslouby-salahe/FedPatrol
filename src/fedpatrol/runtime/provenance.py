from fedpatrol.config import runtime_settings, study_config
from fedpatrol.paths import every_source_file, git_file
from fedpatrol.runtime.logs import emit, step
from fedpatrol.runtime.storage import fingerprint, sources_fingerprint
from fedpatrol.types import (
    CommitId,
    FileDigest,
    FileName,
    GitRecord,
    LogEvent,
    LogField,
    LogFields,
    LogLevel,
    TextEncoding,
)


def _checked_out_commit() -> CommitId | None:
    head = git_file(FileName(GitRecord.HEAD))
    if not head.is_file():
        return None
    text = head.read_text(encoding=TextEncoding.UTF8).strip()
    if not text.startswith(GitRecord.SYMBOLIC):
        return CommitId(text)
    reference = FileName(text.removeprefix(GitRecord.SYMBOLIC))
    loose = git_file(reference)
    if loose.is_file():
        return CommitId(loose.read_text(encoding=TextEncoding.UTF8).strip())
    packed = git_file(FileName(GitRecord.PACKED_REFS))
    if not packed.is_file():
        return None
    for line in packed.read_text(encoding=TextEncoding.UTF8).splitlines():
        commit, _, name = line.partition(" ")
        if name == reference:
            return CommitId(commit)
    return None


@step
def record_run() -> FileDigest:
    digest = sources_fingerprint(every_source_file())
    commit = _checked_out_commit()
    identity: LogFields = {
        LogField.CODE: digest,
        LogField.STUDY_CONFIG: fingerprint(study_config()),
        LogField.RUNTIME_CONFIG: fingerprint(runtime_settings()),
    }
    known: LogFields = {} if commit is None else {LogField.COMMIT: commit}
    emit(LogLevel.INFO, LogEvent.RUN_STARTED, {**identity, **known})
    return digest
