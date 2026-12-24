import numpy as np

from fedpatrol.learning.buffer import VerdictBuffer, Verdicts
from fedpatrol.types import Seed


def numbered(start: int, labels: list[bool]) -> Verdicts:
    rows = np.arange(start, start + len(labels), dtype=np.float32)
    return Verdicts(rows[:, np.newaxis], np.array(labels, np.bool_), (rows % 7 + 1) / 8)


def test_an_empty_buffer_holds_nothing() -> None:
    buffer = VerdictBuffer(Seed(0))
    buffer.add(numbered(0, []))
    assert len(buffer) == 0
    assert len(buffer.contents()) == 0


def test_rows_keep_their_labels_and_inclusion() -> None:
    buffer = VerdictBuffer(Seed(0))
    buffer.add(numbered(0, [True, False]))
    buffer.add(numbered(2, [False, True, True]))
    held = buffer.contents()
    numbers = held.flows[:, 0]
    assert set(numbers[held.labels]) == {0, 3, 4}
    assert set(numbers[~held.labels]) == {1, 2}
    np.testing.assert_array_equal(held.inclusion, (numbers % 7 + 1) / 8)
    assert len(buffer) == 5


def test_a_full_buffer_keeps_the_newest_malicious_verdicts() -> None:
    buffer = VerdictBuffer(Seed(0))
    for start in range(0, 3000, 600):
        buffer.add(numbered(start, [True] * 600))
    np.testing.assert_array_equal(buffer.contents().flows[:, 0], np.arange(500, 3000))


def test_a_full_buffer_keeps_recent_benign_verdicts_and_samples_older_ones() -> None:
    buffer = VerdictBuffer(Seed(0))
    buffer.add(numbered(0, [False] * 4000))
    numbers = buffer.contents().flows[:, 0]
    assert len(numbers) == 2500
    assert len(set(numbers)) == 2500
    np.testing.assert_array_equal(numbers[-1250:], np.arange(2750, 4000))
    older = numbers[:1250]
    assert older.max() < 2750
    assert abs(older.mean() - 1375) < 80


def test_the_capacity_holds_for_mixed_verdicts() -> None:
    buffer = VerdictBuffer(Seed(1))
    for start in range(0, 9000, 3000):
        buffer.add(numbered(start, [False, True] * 1500))
    held = buffer.contents()
    assert len(held) == len(buffer) == 5000
    assert np.count_nonzero(held.labels) == 2500


def test_sampling_depends_only_on_the_seed() -> None:
    def kept(seed: int) -> set[float]:
        buffer = VerdictBuffer(Seed(seed))
        buffer.add(numbered(0, [False] * 4000))
        return {float(number) for number in buffer.contents().flows.flat}

    assert kept(0) == kept(0)
    assert kept(0) != kept(1)
