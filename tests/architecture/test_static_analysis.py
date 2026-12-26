import textwrap
from collections.abc import Callable
from functools import cache

import pytest

from tests.architecture.analysis.call_graph import (
    CallGraph,
    Reachability,
    SymbolKind,
    build_call_graph,
    build_call_graph_from_sources,
    callable_records,
    dead_enum_members,
    orphans,
    reachability,
)
from tests.architecture.analysis.checks import (
    COMMANDS,
    REPOSITORY_ROOT,
    SOURCE_ROOT,
    TYPE_MODULE,
    FunctionFact,
    block_clones,
    commands_without_stage,
    duplicate_enums,
    function_clones,
    function_facts,
    logging_inside_hot_loops,
    production_files,
    record_clones,
    unobserved_orchestrators,
    wrapper_only_classes,
    wrapper_only_functions,
)
from tests.architecture.analysis.rules import (
    SourceUnit,
    read_units,
    rule_exception_handling,
    rule_print,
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


PRODUCTION_ENTRY_POINTS = ("fedpatrol.cli.main",)


@cache
def _reachability_production() -> tuple[CallGraph, Reachability]:
    graph = build_call_graph(SOURCE_ROOT, production_files(), PRODUCTION_ENTRY_POINTS)
    return graph, reachability(graph)


def _reachability_synthetic(*modules: tuple[str, str]) -> tuple[CallGraph, Reachability]:
    sources = {name: (f"{name}.py", textwrap.dedent(text)) for name, text in modules}
    graph = build_call_graph_from_sources(sources, ("app.cli.main",))
    return graph, reachability(graph)


CLI_MODULE = (
    "app.cli",
    """
    import typer
    from app.service import serve

    app = typer.Typer()

    def hello():
        serve()

    def main():
        app()

    for _command in (hello,):
        app.command()(_command)
    """,
)


SERVICE_MODULE = (
    "app.service",
    """
    def serve():
        return helper()

    def helper():
        return 1
    """,
)


def test_every_cli_command_resolves_to_a_production_handler() -> None:
    graph, _ = _reachability_production()
    assert set(graph.roots) >= set(COMMANDS)
    for command in COMMANDS:
        symbol = graph.symbols[graph.roots[command]]
        assert symbol.kind is SymbolKind.FUNCTION, command


def test_every_production_callable_is_reachable_from_a_cli_root() -> None:
    graph, reached = _reachability_production()
    assert not orphans(graph, reached)


def test_no_enum_member_is_dead() -> None:
    graph, reached = _reachability_production()
    assert not dead_enum_members(graph, reached)


def test_call_graph_has_no_disconnected_component_of_callables() -> None:
    graph, reached = _reachability_production()
    live = reached.reached()
    disconnected = [
        record.qualname
        for record in callable_records(graph, reached)
        if record.qualname not in live
    ]
    assert not disconnected, disconnected


def test_synthetic_live_graph_has_no_orphans() -> None:
    graph, reached = _reachability_synthetic(CLI_MODULE, SERVICE_MODULE)
    assert not orphans(graph, reached)


@pytest.mark.parametrize(
    ("dead_source", "dead_name"),
    [
        ("def unused():\n    return 0\n", "app.dead.unused"),
        (
            "def a():\n    return b()\ndef b():\n    return 0\n",
            "app.dead.a",
        ),
        ("class Dead:\n    pass\n", "app.dead.Dead"),
        (
            "class Dead:\n    def method(self):\n        return 0\n",
            "app.dead.Dead.method",
        ),
        ("UNUSED_NAME = 3\n", "app.dead.UNUSED_NAME"),
        (
            "def a():\n    return b()\ndef b():\n    return c()\ndef c():\n    return 0\n",
            "app.dead.c",
        ),
    ],
)
def test_dead_code_shapes_are_detected(dead_source: str, dead_name: str) -> None:
    graph, reached = _reachability_synthetic(CLI_MODULE, SERVICE_MODULE, ("app.dead", dead_source))
    found = orphans(graph, reached)
    assert any(dead_name in line for line in found), found
    assert all("unreachable from CLI roots" in line for line in found)
    assert all("direct callers" in line for line in found)


@pytest.mark.parametrize(
    ("module", "source", "dead"),
    [
        (
            "app.dead",
            "class Dead:\n def outer(s):\n  return s.inner()\n def inner(s):\n  return 1\n",
            ("app.dead.Dead.outer", "app.dead.Dead.inner"),
        ),
        (
            "app.orphan_module",
            "def entry():\n    return leaf()\ndef leaf():\n    return 0\n",
            ("app.orphan_module.entry", "app.orphan_module.leaf"),
        ),
    ],
)
def test_code_reachable_only_from_dead_code_is_dead(
    module: str, source: str, dead: tuple[str, ...]
) -> None:
    graph, reached = _reachability_synthetic(CLI_MODULE, SERVICE_MODULE, (module, source))
    found = " ".join(orphans(graph, reached))
    assert all(name in found for name in dead), found


def test_unused_enum_members_and_unused_enum_are_detected() -> None:
    graph, reached = _reachability_synthetic(
        CLI_MODULE,
        (
            "app.service",
            """
            from enum import Enum
            from app.kinds import Kind

            def serve():
                return Kind.USED
            """,
        ),
        (
            "app.kinds",
            """
            from enum import Enum

            class Kind(Enum):
                USED = 1
                UNUSED = 2
            """,
        ),
    )
    assert any("Kind.UNUSED" in line for line in dead_enum_members(graph, reached))
    assert not any("Kind.USED" in line for line in dead_enum_members(graph, reached))


def test_dynamically_enumerated_enum_keeps_every_member_alive() -> None:
    graph, reached = _reachability_synthetic(
        CLI_MODULE,
        (
            "app.service",
            """
            from app.kinds import Kind

            def serve():
                return tuple(Kind)
            """,
        ),
        (
            "app.kinds",
            """
            from enum import Enum

            class Kind(Enum):
                A = 1
                B = 2
            """,
        ),
    )
    assert not dead_enum_members(graph, reached)


def test_registration_decorators_and_framework_overrides_are_live_by_semantic_rule() -> None:
    graph, reached = _reachability_synthetic(
        CLI_MODULE,
        (
            "app.service",
            """
            import io
            from pydantic import BaseModel, field_validator

            class Settings(BaseModel):
                value: int

                @field_validator("value")
                @classmethod
                def positive(cls, value):
                    return value

            class Reader(io.RawIOBase):
                def readable(self):
                    return True

            def serve():
                return Settings(value=1), Reader()
            """,
        ),
    )
    assert not orphans(graph, reached)


def test_framework_override_on_unreached_class_stays_dead() -> None:
    graph, reached = _reachability_synthetic(
        CLI_MODULE,
        SERVICE_MODULE,
        (
            "app.dead",
            """
            import io

            class Reader(io.RawIOBase):
                def readable(self):
                    return True
            """,
        ),
    )
    assert any("app.dead.Reader" in line for line in orphans(graph, reached))


def test_type_hint_only_enum_reference_does_not_keep_members_alive() -> None:
    graph, reached = _reachability_synthetic(
        CLI_MODULE,
        (
            "app.service",
            """
            from app.kinds import Kind

            def serve(kind: Kind) -> Kind:
                return kind
            """,
        ),
        (
            "app.kinds",
            """
            from enum import Enum

            class Kind(Enum):
                A = 1
            """,
        ),
    )
    assert any("Kind.A" in line for line in dead_enum_members(graph, reached))


LAYERS = (
    "fedpatrol.runtime.execution",
    "fedpatrol.core",
    "fedpatrol.datasets",
    "fedpatrol.learning",
    "fedpatrol.evaluation",
    "fedpatrol.attacks",
    "fedpatrol.baselines",
    "fedpatrol.federation",
    "fedpatrol.experiment",
    "fedpatrol.reporting",
    "fedpatrol.cli",
)


@cache
def _logging_production() -> tuple[tuple[SourceUnit, ...], CallGraph, dict[str, FunctionFact]]:
    units = read_units(production_files(), REPOSITORY_ROOT, TYPE_MODULE)
    graph = build_call_graph(SOURCE_ROOT, production_files(), ("fedpatrol.cli.main",))
    return units, graph, function_facts(units, graph)


def _logging_synthetic(*modules: tuple[str, str]) -> dict[str, FunctionFact]:
    units = tuple(
        SourceUnit.parse(f"{name.replace('.', '/')}.py", textwrap.dedent(text))
        for name, text in modules
    )
    graph = build_call_graph_from_sources(
        {name: (f"{name}.py", textwrap.dedent(text)) for name, text in modules}
    )
    return function_facts(units, graph)


def test_every_cli_command_is_a_logged_stage() -> None:
    _, graph, facts = _logging_production()
    commands = {name: graph.roots[name] for name in COMMANDS}
    assert not commands_without_stage(facts, commands)


def test_public_orchestration_and_io_functions_are_observable() -> None:
    _, _, facts = _logging_production()
    assert not unobserved_orchestrators(facts, LAYERS)


def test_no_logging_happens_inside_comprehensions_polling_or_per_sample_loops() -> None:
    _, _, facts = _logging_production()
    assert not logging_inside_hot_loops(facts)


def test_command_without_the_stage_decorator_is_rejected() -> None:
    facts = _logging_synthetic(("app.cli", "def serve():\n    logger.info('x')\n"))
    assert commands_without_stage(facts, {"serve": "app.cli.serve"})


def test_command_decorated_as_a_stage_is_accepted() -> None:
    facts = _logging_synthetic(("app.cli", "@stage\ndef serve():\n    return 1\n"))
    assert not commands_without_stage(facts, {"serve": "app.cli.serve"})


def test_decorated_file_boundary_counts_as_observable() -> None:
    source = "@step\ndef load(path):\n    return path.read_text()\n"
    assert not unobserved_orchestrators(
        _logging_synthetic(("app.experiment.io", source)), ("app.experiment",)
    )


def test_expensive_workflow_without_logging_is_rejected() -> None:
    source = """
        def load_a(): return 1
        def load_b(): return 2
        def load_c(): return 3
        def load_d(): return 4
        def load_e(): return 5
        def load_f(): return 6
        def load_g(): return 7
        def load_h(): return 8

        def run_everything():
            return (
                load_a(), load_b(), load_c(), load_d(), load_e(), load_f(), load_g(), load_h()
            )
        """
    facts = _logging_synthetic(("app.experiment.workflow", source))
    assert unobserved_orchestrators(facts, ("app.experiment",))


def _five_step_workflow() -> str:
    return (
        "\n".join(f"def load_{name}(): return 1" for name in "abcde")
        + "\ndef run_five():\n    return (load_a(), load_b(), load_c(), load_d(), load_e())\n"
    )


def test_five_way_orchestration_is_required_to_log_outside_the_presentation_layer() -> None:
    facts = _logging_synthetic(("app.experiment.five", _five_step_workflow()))
    assert unobserved_orchestrators(facts, ("app.experiment",))


def test_presentation_layer_builders_with_the_same_fan_out_are_not_forced_to_log() -> None:
    facts = _logging_synthetic(("fedpatrol.reporting.five", _five_step_workflow()))
    assert not unobserved_orchestrators(facts, ("fedpatrol.reporting",))


def test_workflow_that_logs_or_delegates_to_a_logging_function_is_accepted() -> None:
    logging_source = "def run_everything():\n    logger.info('x')\n    return step_a() + step_b()\n"
    helpers = "def step_a(): return 1\ndef step_b(): return 2\n"
    facts = _logging_synthetic(("app.experiment.workflow", helpers + logging_source))
    assert not unobserved_orchestrators(facts, ("app.experiment",))
    delegating = (
        "def logged_run():\n    logger.info('x')\n    return 1\n"
        + "\n".join(f"def part_{index}(): return {index}" for index in range(8))
        + "\ndef public_run():\n    logged_run()\n    return ("
        + ", ".join(f"part_{index}()" for index in range(8))
        + ")\n"
    )
    facts = _logging_synthetic(("app.experiment.delegate", delegating))
    assert not unobserved_orchestrators(facts, ("app.experiment",))


def test_unlogged_public_file_io_boundary_is_rejected() -> None:
    facts = _logging_synthetic(
        ("app.experiment.io", "def load(path):\n    return path.read_text()\n"),
    )
    assert unobserved_orchestrators(facts, ("app.experiment",))


def test_tiny_pure_numerical_helpers_are_not_forced_to_log() -> None:
    facts = _logging_synthetic(
        ("app.experiment.math", "def mean_of(values):\n    return sum(values) / len(values)\n"),
    )
    assert not unobserved_orchestrators(facts, ("app.experiment",))


def test_private_helpers_and_lower_layers_are_not_forced_to_log() -> None:
    source = "def _read(path):\n    return path.read_text()\n"
    assert not unobserved_orchestrators(
        _logging_synthetic(("app.experiment.private", source)), ("app.experiment",)
    )
    pure_io = "def load(path):\n    return path.read_text()\n"
    assert not unobserved_orchestrators(
        _logging_synthetic(("app.config", pure_io)), ("app.experiment",)
    )


def test_exception_paths_that_swallow_failures_are_rejected() -> None:
    unit = SourceUnit.parse(
        "src/fedpatrol/experiment/example.py",
        "def run():\n    try:\n        work()\n    except OSError:\n        pass\n",
    )
    assert rule_exception_handling(unit)
    logged = SourceUnit.parse(
        "src/fedpatrol/experiment/example.py",
        "def run():\n    try:\n        work()\n    except OSError:\n        logger.error('x')\n",
    )
    assert not rule_exception_handling(logged)


def test_print_in_orchestration_is_rejected_but_logging_is_not() -> None:
    printing = SourceUnit.parse(
        "src/fedpatrol/experiment/example.py", "def run():\n    print('progress')\n"
    )
    assert rule_print(printing)
    logging = SourceUnit.parse(
        "src/fedpatrol/experiment/example.py", "def run():\n    logger.info('progress')\n"
    )
    assert not rule_print(logging)


def test_logging_inside_comprehensions_polling_and_per_sample_loops_is_rejected() -> None:
    nested = """
        def run(rows):
            for outer in rows:
                for inner in outer:
                    logger.info('row')
        """
    comprehension = """
        def run(rows):
            return [logger.info('row') for row in rows]
        """
    polling = """
        def run(queue):
            while queue:
                logger.info('poll')
        """
    per_sample = """
        def run(rows):
            for row in rows:
                logger.info('row')
        """
    allowed = """
        def run(sources):
            for source in sources:
                logger.info('source')
        """
    assert logging_inside_hot_loops(_logging_synthetic(("app.hot2", comprehension)))
    assert logging_inside_hot_loops(_logging_synthetic(("app.hot3", polling)))
    assert logging_inside_hot_loops(_logging_synthetic(("app.hot4", per_sample)))
    assert not logging_inside_hot_loops(_logging_synthetic(("app.ok", allowed)))
    assert not logging_inside_hot_loops(
        _logging_synthetic(("app.nested", nested.replace("rows", "sources")))
    )
