import textwrap
from collections.abc import Callable
from functools import cache

import pytest

from tests.architecture.analysis.duplication import (
    block_clones,
    duplicate_enums,
    function_clones,
    record_clones,
    wrapper_only_classes,
    wrapper_only_functions,
)
from tests.architecture.analysis.rules import (
    SourceUnit,
    read_units,
)
from tests.architecture.analysis.source_index import (
    REPOSITORY_ROOT,
    TYPE_MODULE,
    production_files,
)


def test_no_wrapper_only_functions() -> None:
    assert not wrapper_only_functions(_units())


def test_no_wrapper_only_classes() -> None:
    assert not wrapper_only_classes(_units())


def test_no_two_enums_describe_one_concept() -> None:
    assert not duplicate_enums(_units())


@pytest.mark.parametrize(
    ("check", "source"),
    [
        (wrapper_only_functions, "def outer(a, b):\n    return inner(a, b)\n"),
        (wrapper_only_classes, "class Box:\n    value: Label\n"),
        (
            duplicate_enums,
            """
            class Mode(StrEnum):
                A = "a"

            class Kind(StrEnum):
                A = "a"
            """,
        ),
    ],
)
def test_duplication_rule_rejects_its_mutation(
    check: Callable[[tuple[SourceUnit, ...]], list[str]], source: str
) -> None:
    assert check(_sample(source))


def test_duplication_rules_accept_distinct_code() -> None:
    units = _sample(
        """
        def outer(a, b):
            return inner(b, a)

        class Pair:
            left: Label
            right: Label
        """
    )
    assert not wrapper_only_functions(units)
    assert not wrapper_only_classes(units)
    assert not duplicate_enums(units)


def test_a_class_holding_only_shared_settings_is_not_a_wrapper() -> None:
    unit = SourceUnit.parse(
        "src/fedpatrol/example.py", "class Frozen(Base):\n    model_config: ClassVar[Config]\n"
    )
    assert not wrapper_only_classes((unit,))


@cache
def _units() -> tuple[SourceUnit, ...]:
    return read_units(production_files(), REPOSITORY_ROOT, TYPE_MODULE)


def _sample(source: str) -> tuple[SourceUnit, ...]:
    return (SourceUnit.parse("src/fedpatrol/example.py", textwrap.dedent(source)),)


ORIGINAL = """
def total(rows, weight):
    kept = [row for row in rows if row.active]
    scaled = [row.size * weight for row in kept]
    return sum(scaled) / len(kept)
"""

COPIES = {
    "renamed-variables": """
        def mean(items, factor):
            chosen = [item for item in items if item.active]
            sized = [item.size * factor for item in chosen]
            return sum(sized) / len(chosen)
        """,
    "added-annotations": """
        def mean(items: Rows, factor: Weight) -> Score:
            chosen: Rows = [item for item in items if item.active]
            sized = [item.size * factor for item in chosen]
            return sum(sized) / len(chosen)
        """,
}


@pytest.mark.parametrize("name", sorted(COPIES))
def test_function_clone_is_reported_despite_cosmetic_changes(name: str) -> None:
    assert function_clones(_sample(ORIGINAL + textwrap.dedent(COPIES[name])))


def test_function_clone_is_reported_when_only_literals_differ() -> None:
    source = """
        def first(rows):
            kept = [row for row in rows if row.size > 3]
            return sum(row.size * 2 for row in kept) / len(kept)

        def second(rows):
            kept = [row for row in rows if row.size > 7]
            return sum(row.size * 5 for row in kept) / len(kept)
        """
    assert function_clones(_sample(source))


@pytest.mark.parametrize(
    "variant",
    [
        "    return sum(scaled) * len(kept)\n",
        "    return max(scaled) / len(kept)\n",
        "    return sum(kept) / len(scaled)\n",
    ],
)
def test_function_with_different_behaviour_is_not_a_clone(variant: str) -> None:
    changed = ORIGINAL.replace("def total(", "def other(").replace(
        "    return sum(scaled) / len(kept)\n", variant
    )
    assert not function_clones(_sample(ORIGINAL + changed))


def test_swapped_parameters_are_not_a_clone() -> None:
    source = """
        def first(low, high):
            return (high.value_of(low) - low.value_of(high)) / high.value_of(high)

        def second(high, low):
            return (high.value_of(low) - low.value_of(high)) / high.value_of(high)
        """
    assert not function_clones(_sample(source))


def test_tiny_functions_are_not_clones() -> None:
    source = "def first(a):\n    return a.name\n\ndef second(b):\n    return b.name\n"
    assert not function_clones(_sample(source))


def test_copied_statement_block_inside_two_different_functions_is_reported() -> None:
    block = """
            {0} = load(path)
            {1} = clean({0})
            {2} = group({1}, key)
            {3} = score({2})
            publish({3})
        """
    source = (
        "def first(path, key):\n    start()"
        + textwrap.dedent(block).format("a", "b", "c", "d").replace("\n", "\n    ")
        + "stop()\n\n"
        + "def second(path, key):\n    prepare()\n    check()"
        + textwrap.dedent(block).format("w", "x", "y", "z").replace("\n", "\n    ")
        + "return None\n"
    )
    units = _sample(source)
    assert not function_clones(units)
    assert block_clones(units)


def test_one_function_does_not_clone_itself() -> None:
    source = "def run(a):\n" + "    step(a)\n" * 8
    assert not block_clones(_sample(source))


def test_records_with_the_same_fields_are_reported() -> None:
    source = """
        class Sample:
            name: FileName
            digest: FileDigest

        class Entry:
            digest: FileDigest
            name: FileName
        """
    assert record_clones(_sample(source))


def test_records_with_different_field_types_are_distinct() -> None:
    source = """
        class Sample:
            name: FileName
            digest: FileDigest

        class Entry:
            name: DirectoryName
            digest: FileDigest
        """
    assert not record_clones(_sample(source))


def test_production_has_no_cloned_functions_blocks_or_records() -> None:
    units = _units()
    assert not function_clones(units)
    assert not block_clones(units)
    assert not record_clones(units)


def test_a_nested_function_body_is_not_a_copy_of_itself() -> None:
    source = """
        def outer(path):
            def inner(source):
                a = load(source)
                b = clean(a)
                c = group(b, b)
                d = score(c)
                publish(d)

            return inner
        """
    assert not block_clones(_sample(source))


def test_same_named_functions_in_two_files_are_still_compared() -> None:
    body = textwrap.dedent(
        """
        def run(path, key):
            a = load(path)
            b = clean(a)
            c = group(b, key)
            d = score(c)
            publish(d)
        """
    )
    units = (
        SourceUnit.parse("src/fedpatrol/one.py", body),
        SourceUnit.parse("src/fedpatrol/two.py", body),
    )
    assert block_clones(units)


def test_class_variables_are_not_record_fields() -> None:
    source = """
        class Sample:
            config: ClassVar[Config]
            version: ClassVar[Version]

        class Entry:
            config: ClassVar[Config]
            version: ClassVar[Version]
        """
    assert not record_clones(_sample(source))


def test_the_tests_have_no_cloned_functions_or_blocks() -> None:
    files = tuple(sorted((REPOSITORY_ROOT / "tests").rglob("*.py")))
    units = read_units(files, REPOSITORY_ROOT, TYPE_MODULE)
    assert not function_clones(units)
    assert not block_clones(units)
