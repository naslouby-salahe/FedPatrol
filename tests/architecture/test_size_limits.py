import ast
import textwrap
from collections import defaultdict
from functools import cache

from tests.architecture.analysis.call_graph import (
    CallGraph,
    SymbolKind,
    build_call_graph,
    build_call_graph_from_sources,
)
from tests.architecture.analysis.rules import (
    SourceUnit,
    argument_count,
    cyclomatic_complexity,
    function_length,
    function_nodes,
    import_cycles,
    read_units,
)
from tests.architecture.analysis.source_index import (
    REPOSITORY_ROOT,
    SOURCE_ROOT,
    TYPE_MODULE,
    production_files,
)

MAX_FUNCTION_LINES = 65
MAX_COMPLEXITY = 10
MAX_ARGUMENTS = 4
MAX_FAN_OUT = 20
MAX_CLASS_METHODS = 10
MAX_CLASS_LINES = 140
MAX_MODULE_LINES = 1000
MAX_MODULE_IMPORTS = 14


@cache
def _units() -> tuple[SourceUnit, ...]:
    return read_units(production_files(), REPOSITORY_ROOT, TYPE_MODULE)


def _violations(units: tuple[SourceUnit, ...]) -> list[str]:
    found: list[str] = []
    for unit in units:
        for name, node in function_nodes(unit):
            where = f"{unit.label}:{node.lineno} {name}"
            if function_length(node) > MAX_FUNCTION_LINES:
                found.append(f"{where}: {function_length(node)} lines")
            if cyclomatic_complexity(node) > MAX_COMPLEXITY:
                found.append(f"{where}: complexity {cyclomatic_complexity(node)}")
            if argument_count(node) > MAX_ARGUMENTS:
                found.append(f"{where}: {argument_count(node)} arguments")
    return found


def _module_imports(units: tuple[SourceUnit, ...]) -> dict[str, set[str]]:
    edges: dict[str, set[str]] = defaultdict(set)
    for unit in units:
        module = unit.label.removeprefix("src/").removesuffix(".py").replace("/", ".")
        module = module.removesuffix(".__init__")
        for node in ast.walk(unit.tree):
            if isinstance(node, ast.ImportFrom) and (node.module or "").startswith("fedpatrol"):
                edges[module].add(node.module or "")
            elif isinstance(node, ast.Import):
                edges[module].update(a.name for a in node.names if a.name.startswith("fedpatrol"))
    return edges


def test_no_function_exceeds_size_complexity_or_argument_limits() -> None:
    assert not _violations(_units())


def _fan_out_offenders(graph: CallGraph) -> list[str]:
    callable_kinds = {SymbolKind.FUNCTION, SymbolKind.METHOD}
    return [
        f"{name}: {count}"
        for name, targets in graph.edges.items()
        if graph.symbols[name].kind in callable_kinds
        and (count := len([item for item in targets if graph.symbols[item].kind in callable_kinds]))
        > MAX_FAN_OUT
    ]


def test_no_function_has_extreme_fan_out() -> None:
    graph = build_call_graph(SOURCE_ROOT, production_files(), ("fedpatrol.cli.main",))
    assert not _fan_out_offenders(graph)


def _god_object_offenders(units: tuple[SourceUnit, ...]) -> list[str]:
    offenders: list[str] = []
    for unit in units:
        if not unit.is_type_module and len(unit.text.splitlines()) > MAX_MODULE_LINES:
            offenders.append(f"{unit.label}: {len(unit.text.splitlines())} lines")
        for node in ast.walk(unit.tree):
            if isinstance(node, ast.ClassDef) and not unit.is_type_module:
                methods = [n for n in node.body if isinstance(n, ast.FunctionDef)]
                if len(methods) > MAX_CLASS_METHODS:
                    offenders.append(f"{unit.label}: {node.name} has {len(methods)} methods")
                length = (node.end_lineno or node.lineno) - node.lineno + 1
                if length > MAX_CLASS_LINES:
                    offenders.append(f"{unit.label}: {node.name} spans {length} lines")
    return offenders


def test_no_class_or_non_type_module_grows_into_a_god_object() -> None:
    assert not _god_object_offenders(_units())


def _coupling_offenders(edges: dict[str, set[str]]) -> dict[str, int]:
    return {
        module: len(targets)
        for module, targets in edges.items()
        if len(targets) > MAX_MODULE_IMPORTS
    }


def test_modules_do_not_couple_to_too_many_project_modules() -> None:
    assert not _coupling_offenders(_module_imports(_units()))


def test_production_import_graph_has_no_dependency_cycles() -> None:
    assert not import_cycles(_module_imports(_units()))


def _unit(source: str) -> SourceUnit:
    return SourceUnit.parse("src/fedpatrol/example.py", textwrap.dedent(source))


def test_size_rules_reject_synthetic_extremes() -> None:
    branches = "\n".join(f"    if x == {i}:\n        y += 1" for i in range(25))
    complex_source = f"def f(x):\n    y = 0\n{branches}\n    return y\n"
    assert any("complexity" in v for v in _violations((_unit(complex_source),)))
    long_source = "def g():\n" + "    value = 1\n" * 80 + "    return value\n"
    assert any("lines" in v for v in _violations((_unit(long_source),)))
    wide = "def h(" + ", ".join(f"a{i}" for i in range(12)) + "):\n    return 1\n"
    assert any("arguments" in v for v in _violations((_unit(wide),)))


def test_size_rules_accept_a_small_function() -> None:
    assert not _violations((_unit("def f(a, b):\n    return a + b\n"),))


def test_fan_out_god_module_and_coupling_rules_reject_synthetic_extremes() -> None:
    callees = "\n".join(f"def leaf{i}():\n    return {i}" for i in range(MAX_FAN_OUT + 2))
    calls = "\n".join(f"    leaf{i}()" for i in range(MAX_FAN_OUT + 2))
    sources = {"app.hub": ("app/hub.py", f"{callees}\ndef hub():\n{calls}\n")}
    graph = build_call_graph_from_sources(sources, ("app.hub.hub",))
    assert any("app.hub.hub" in item for item in _fan_out_offenders(graph))
    modules = "\n".join(
        f"    def m{i}(self):\n        return {i}" for i in range(MAX_CLASS_METHODS + 2)
    )
    big_class = _unit(f"class Big:\n{modules}\n")
    assert any("methods" in item for item in _god_object_offenders((big_class,)))
    long_class = _unit("class Long:\n" + "    x = 1\n" * (MAX_CLASS_LINES + 1))
    assert any("spans" in item for item in _god_object_offenders((long_class,)))
    big_module = _unit("x = 1\n" * (MAX_MODULE_LINES + 5))
    assert any("lines" in item for item in _god_object_offenders((big_module,)))
    coupled = {"a": {f"m{i}" for i in range(MAX_MODULE_IMPORTS + 1)}}
    assert _coupling_offenders(coupled) == {"a": MAX_MODULE_IMPORTS + 1}


def test_fan_out_god_module_and_coupling_rules_accept_small_structures() -> None:
    assert not _god_object_offenders((_unit("class Small:\n    def a(self):\n        return 1\n"),))
    assert not _coupling_offenders({"a": {"b", "c"}})
    graph = build_call_graph_from_sources(
        {"app.hub": ("app/hub.py", "def leaf():\n    return 1\ndef hub():\n    leaf()\n")},
        ("app.hub.hub",),
    )
    assert not _fan_out_offenders(graph)


def test_import_cycles_are_detected_and_acyclic_graphs_pass() -> None:
    assert import_cycles({"a": {"b"}, "b": {"c"}, "c": {"a"}}) == [("a", "b", "c")]
    assert not import_cycles({"a": {"b"}, "b": {"c"}, "c": set()})
