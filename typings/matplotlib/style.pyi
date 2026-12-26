from contextlib import AbstractContextManager
from pathlib import Path

def context(style: str | Path) -> AbstractContextManager[None]: ...
