from collections.abc import Mapping
from pathlib import Path
from types import TracebackType

from ..figure import Figure

class PdfPages:
    def __enter__(self) -> PdfPages: ...
    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None: ...
    def __init__(self, filename: Path, *, metadata: Mapping[str, str | None] = ...) -> None: ...
    def savefig(self, figure: Figure) -> None: ...
