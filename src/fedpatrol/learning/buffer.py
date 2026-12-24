from dataclasses import dataclass

import numpy as np

from fedpatrol.config import study_config
from fedpatrol.types import (
    FlowCount,
    FlowMatrix,
    InclusionVector,
    LabelVector,
    RowIndices,
    Seed,
    SelectionMask,
)


@dataclass(frozen=True, slots=True)
class Verdicts:
    flows: FlowMatrix
    labels: LabelVector
    inclusion: InclusionVector

    def __len__(self) -> FlowCount:
        return FlowCount(len(self.labels))

    def rows(self, chosen: RowIndices | SelectionMask) -> "Verdicts":
        return Verdicts(self.flows[chosen], self.labels[chosen], self.inclusion[chosen])

    def followed_by(self, later: "Verdicts") -> "Verdicts":
        if not len(self):
            return later
        return Verdicts(
            np.concatenate([self.flows, later.flows]),
            np.concatenate([self.labels, later.labels]),
            np.concatenate([self.inclusion, later.inclusion]),
        )


class VerdictBuffer:
    def __init__(self, seed: Seed) -> None:
        empty = Verdicts(np.empty((0, 0), np.float32), np.empty(0, np.bool_), np.empty(0))
        self._generator: np.random.Generator = np.random.default_rng(seed)
        self._malicious: Verdicts = empty
        self._benign: Verdicts = empty

    def add(self, verdicts: Verdicts) -> None:
        if not len(verdicts):
            return
        capacity = study_config().learning.verdicts.capacity
        malicious = self._malicious.followed_by(verdicts.rows(verdicts.labels))
        self._malicious = malicious.rows(np.arange(len(malicious))[-(capacity // 2) :])
        self._benign = self._thinned(self._benign.followed_by(verdicts.rows(~verdicts.labels)))

    def _thinned(self, benign: Verdicts) -> Verdicts:
        capacity = study_config().learning.verdicts.capacity
        allowed = capacity - capacity // 2
        if len(benign) <= allowed:
            return benign
        recent = allowed // 2
        older = len(benign) - recent
        sampled = self._generator.choice(older, size=allowed - recent, replace=False)
        return benign.rows(np.concatenate([sampled, np.arange(older, len(benign))]))

    def contents(self) -> Verdicts:
        return self._benign.followed_by(self._malicious)

    def __len__(self) -> FlowCount:
        return FlowCount(len(self._benign) + len(self._malicious))
