import ast
import copy
import os
import re
import tomllib
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import (
    cast,
    override,
)

from tests.architecture.analysis.call_graph import (
    CallGraph,
    SymbolKind,
)
from tests.architecture.analysis.rules import (
    ENUM_BASE_NAMES,
    LOG_METHODS,
    SourceUnit,
    called_names,
    contains_logging,
    decorator_names,
    function_nodes,
    performs_filesystem_io,
    record_fields,
)

REPOSITORY_ROOT = Path(__file__).resolve().parents[3]


SOURCE_ROOT = REPOSITORY_ROOT / "src" / "fedpatrol"


TYPE_MODULE = SOURCE_ROOT / "types.py"


COMMANDS = (
    "doctor",
    "prepare",
    "experiment",
    "results",
)


class ScanError(AssertionError):
    pass


@dataclass(frozen=True)
class ScanReport:
    discovered: tuple[Path, ...]
    parsed: tuple[Path, ...]


def production_files(root: Path = SOURCE_ROOT) -> tuple[Path, ...]:
    if not root.is_dir():
        raise FileNotFoundError(root)
    return tuple(sorted(path for path in root.rglob("*.py") if path.is_file()))


def filesystem_python_files(root: Path) -> tuple[Path, ...]:
    discovered: list[Path] = []
    for directory, subdirectories, filenames in os.walk(root):
        subdirectories[:] = [name for name in subdirectories if name != "__pycache__"]
        discovered.extend(Path(directory) / name for name in filenames if name.endswith(".py"))
    return tuple(sorted(discovered))


def parse_source(path: Path) -> ast.Module:
    return ast.parse(path.read_text(encoding="utf-8"), filename=str(path))


def project_table(*keys: str, root: Path = REPOSITORY_ROOT) -> dict[str, object]:
    table = cast(
        "dict[str, object]",
        tomllib.loads((root / "pyproject.toml").read_text(encoding="utf-8")),
    )
    for key in keys:
        table = cast("dict[str, object]", table[key])
    return table


def source_roots_declared_by_packaging(repository_root: Path = REPOSITORY_ROOT) -> tuple[Path, ...]:
    wheel = project_table("tool", "hatch", "build", "targets", "wheel", root=repository_root)
    packages = cast("list[str]", wheel["packages"])
    return tuple(repository_root / package for package in packages)


def undeclared_source_roots(source_parent: Path, declared: tuple[Path, ...]) -> tuple[Path, ...]:
    return tuple(
        sorted(
            directory
            for directory in source_parent.iterdir()
            if directory.is_dir()
            and directory.name != "__pycache__"
            and directory not in declared
            and any(directory.rglob("*.py"))
        )
    )


def scan_production(
    root: Path = SOURCE_ROOT, declared: tuple[Path, ...] | None = None
) -> ScanReport:
    declared_roots = declared if declared is not None else source_roots_declared_by_packaging()
    if root not in declared_roots:
        raise ScanError(f"{root} is not a packaging-declared production root")
    stray = undeclared_source_roots(root.parent, declared_roots)
    if stray:
        raise ScanError(f"Python source roots outside the scanner: {stray}")
    by_glob = production_files(root)
    by_walk = filesystem_python_files(root)
    if by_glob != by_walk:
        raise ScanError(f"Discovery disagrees: {sorted(set(by_glob) ^ set(by_walk))}")
    if not by_glob:
        raise ScanError(f"No production Python files discovered under {root}")
    unpackaged = sorted(
        directory
        for directory in {path.parent for path in by_glob}
        if not (directory / "__init__.py").is_file()
    )
    if unpackaged:
        raise ScanError(f"Directories with Python files but no package marker: {unpackaged}")
    parsed: list[Path] = []
    for path in by_glob:
        try:
            parse_source(path)
        except SyntaxError as error:
            raise ScanError(f"Cannot parse {path}: {error}") from error
        parsed.append(path)
    if tuple(parsed) != by_glob:
        raise ScanError("Not every discovered production file was scanned")
    return ScanReport(by_glob, tuple(parsed))


def annotation_names(annotation: ast.expr) -> set[str]:
    return {
        node.id if isinstance(node, ast.Name) else node.attr
        for node in ast.walk(annotation)
        if isinstance(node, ast.Name | ast.Attribute)
    }


def source_location(path: Path, line: int) -> str:
    return f"{path.relative_to(REPOSITORY_ROOT)}:{line}"


MINIMUM_FUNCTION_NODES = 30


MINIMUM_BLOCK_STATEMENTS = 5


MINIMUM_BLOCK_NODES = 35


MINIMUM_RECORD_FIELDS = 2


type Function = ast.FunctionDef | ast.AsyncFunctionDef


class _CloneNormalizer(ast.NodeTransformer):
    def __init__(self, local: frozenset[str]) -> None:
        super().__init__()
        self.local: frozenset[str] = local
        self.aliases: dict[str, str] = {}

    def _alias(self, name: str) -> str:
        return self.aliases.setdefault(name, f"_{len(self.aliases)}")

    @override
    def visit_Name(self, node: ast.Name) -> ast.Name:
        if node.id in self.local:
            node.id = self._alias(node.id)
        return node

    @override
    def visit_arg(self, node: ast.arg) -> ast.arg:
        node.arg = self._alias(node.arg)
        node.annotation = None
        return node

    @override
    def visit_Constant(self, node: ast.Constant) -> ast.Constant:
        return ast.Constant(type(node.value).__name__)

    @override
    def visit_AnnAssign(self, node: ast.AnnAssign) -> ast.stmt:
        value = node.value or ast.Constant(None)
        assignment = ast.Assign(targets=[node.target], value=value)
        _ = self.generic_visit(assignment)
        return assignment


def _local_names(function: Function) -> frozenset[str]:
    return frozenset(
        node.arg if isinstance(node, ast.arg) else node.id
        for node in ast.walk(function)
        if isinstance(node, ast.arg)
        or (isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store))
    )


def _is_docstring(statement: ast.stmt) -> bool:
    return isinstance(statement, ast.Expr) and isinstance(statement.value, ast.Constant)


def _size(nodes: list[ast.stmt]) -> int:
    return sum(1 for statement in nodes for _ in ast.walk(statement))


def _fingerprint(nodes: list[ast.AST], local: frozenset[str]) -> str:
    normalizer = _CloneNormalizer(local)
    return "".join(
        ast.dump(cast("ast.AST", normalizer.visit(node))) for node in copy.deepcopy(nodes)
    )


def function_clones(units: tuple[SourceUnit, ...]) -> list[str]:
    seen: dict[str, str] = {}
    found: list[str] = []
    for unit in units:
        for name, node in function_nodes(unit):
            body = [item for item in node.body if not _is_docstring(item)]
            if _size(body) < MINIMUM_FUNCTION_NODES:
                continue
            key = _fingerprint([node.args, *body], _local_names(node))
            here = f"{unit.at(node)} {name}"
            if key in seen:
                found.append(f"{here} clones {seen[key]}")
            seen.setdefault(key, here)
    return found


def _statement_lists(function: Function) -> Iterator[list[ast.stmt]]:
    for node in ast.walk(function):
        match node:
            case ast.FunctionDef() | ast.AsyncFunctionDef() | ast.With() | ast.AsyncWith():
                yield node.body
            case ast.For() | ast.AsyncFor() | ast.While() | ast.If():
                yield node.body
                yield node.orelse
            case ast.Try():
                yield node.body
                yield node.orelse
                yield node.finalbody
            case ast.ExceptHandler() | ast.match_case():
                yield node.body
            case _:
                pass


def _windows(function: Function) -> Iterator[tuple[int, int, list[ast.stmt]]]:
    for index, statements in enumerate(_statement_lists(function)):
        for start in range(len(statements) - MINIMUM_BLOCK_STATEMENTS + 1):
            yield index, start, statements[start : start + MINIMUM_BLOCK_STATEMENTS]


@dataclass(frozen=True)
class _Window:
    label: str
    function: str
    block: int
    start: int
    line: int

    @override
    def __str__(self) -> str:
        return f"{self.label}:{self.line} {self.function}"

    def overlaps(self, other: "_Window") -> bool:
        if (self.label, self.line) == (other.label, other.line):
            return True
        same_block = (self.label, self.function, self.block) == (
            other.label,
            other.function,
            other.block,
        )
        return same_block and abs(self.start - other.start) < MINIMUM_BLOCK_STATEMENTS


def _keyed_windows(unit: SourceUnit) -> Iterator[tuple[str, _Window]]:
    for name, node in function_nodes(unit):
        local = _local_names(node)
        for block, start, statements in _windows(node):
            if _size(statements) >= MINIMUM_BLOCK_NODES:
                window = _Window(unit.label, name, block, start, statements[0].lineno)
                yield _fingerprint(list(statements), local), window


def block_clones(units: tuple[SourceUnit, ...]) -> list[str]:
    seen: dict[str, _Window] = {}
    found: list[str] = []
    for unit in units:
        for key, window in _keyed_windows(unit):
            first = seen.setdefault(key, window)
            if not window.overlaps(first):
                found.append(f"{window} repeats the block at {first}")
    return found


def record_clones(units: tuple[SourceUnit, ...]) -> list[str]:
    seen: dict[frozenset[tuple[str, str]], str] = {}
    found: list[str] = []
    for unit in units:
        for node in ast.walk(unit.tree):
            if not isinstance(node, ast.ClassDef):
                continue
            fields = frozenset(
                (ast.unparse(item.target), ast.unparse(item.annotation))
                for item in record_fields(node)
            )
            if len(fields) < MINIMUM_RECORD_FIELDS:
                continue
            if fields in seen:
                found.append(f"{unit.at(node)} {node.name} has the same fields as {seen[fields]}")
            seen.setdefault(fields, node.name)
    return found


def _classes(unit: SourceUnit) -> Iterator[ast.ClassDef]:
    return (node for node in ast.walk(unit.tree) if isinstance(node, ast.ClassDef))


def _base_names(node: ast.ClassDef) -> set[str]:
    return {base.id for base in node.bases if isinstance(base, ast.Name)}


def _body_without_docstring(node: ast.FunctionDef | ast.AsyncFunctionDef) -> list[ast.stmt]:
    return [
        statement
        for statement in node.body
        if not (isinstance(statement, ast.Expr) and isinstance(statement.value, ast.Constant))
    ]


def _forwards_own_parameters(node: ast.FunctionDef | ast.AsyncFunctionDef) -> bool:
    body = _body_without_docstring(node)
    if len(body) != 1 or not isinstance(body[0], ast.Return):
        return False
    call = body[0].value
    parameters = [item.arg for item in node.args.args if item.arg not in {"self", "cls"}]
    return (
        isinstance(call, ast.Call)
        and bool(parameters)
        and not call.keywords
        and [item.id for item in call.args if isinstance(item, ast.Name)] == parameters
        and len(call.args) == len(parameters)
    )


def wrapper_only_functions(units: tuple[SourceUnit, ...]) -> list[str]:
    return [
        f"{unit.at(node)} {name}"
        for unit in units
        for name, node in function_nodes(unit)
        if _forwards_own_parameters(node)
    ]


def wrapper_only_classes(units: tuple[SourceUnit, ...]) -> list[str]:
    found: list[str] = []
    for unit in units:
        local = {node.name for node in _classes(unit)}
        for node in _classes(unit):
            fields = record_fields(node)
            methods = [item for item in node.body if isinstance(item, ast.FunctionDef)]
            if len(fields) == 1 and not methods and not _base_names(node) & local:
                found.append(f"{unit.at(node)} {node.name}")
    return found


def duplicate_enums(units: tuple[SourceUnit, ...]) -> list[str]:
    seen: dict[frozenset[str], str] = {}
    found: list[str] = []
    for unit in units:
        for node in _classes(unit):
            if not _base_names(node) & ENUM_BASE_NAMES:
                continue
            values = frozenset(
                ast.dump(item.value) for item in node.body if isinstance(item, ast.Assign)
            )
            if values and values in seen:
                found.append(f"{unit.at(node)} {node.name} duplicates {seen[values]}")
            seen[values] = node.name
    return found


STAGE = "stage"


ORCHESTRATION_FAN_OUT = 5


PRESENTATION_FAN_OUT = 8


PRESENTATION_LAYER = "fedpatrol.reporting"


@dataclass(frozen=True)
class FunctionFact:
    qualname: str
    module: str
    name: str
    node: ast.FunctionDef | ast.AsyncFunctionDef
    logs: bool
    io: bool
    fan_out: int
    calls: frozenset[str]

    @property
    def is_public(self) -> bool:
        return not any(part.startswith("_") for part in self.name.split("."))


def module_of(label: str) -> str:
    stem = label.removeprefix("src/").removesuffix(".py").replace("/", ".")
    return stem.removesuffix(".__init__")


def function_facts(units: tuple[SourceUnit, ...], graph: CallGraph) -> dict[str, FunctionFact]:
    facts: dict[str, FunctionFact] = {}
    for unit in units:
        module = module_of(unit.label)
        for name, node in function_nodes(unit):
            qualname = f"{module}.{name}"
            callees = [
                target
                for target in graph.edges.get(qualname, ())
                if target in graph.symbols
                and graph.symbols[target].kind in {SymbolKind.FUNCTION, SymbolKind.METHOD}
            ]
            facts[qualname] = FunctionFact(
                qualname,
                module,
                name,
                node,
                contains_logging(node),
                performs_filesystem_io(node),
                len(callees),
                frozenset(called_names(node)),
            )
    return facts


def _observable(facts: dict[str, FunctionFact]) -> set[str]:
    by_name: dict[str, list[str]] = {}
    for qualname, fact in facts.items():
        by_name.setdefault(fact.name.rpartition(".")[2], []).append(qualname)
    logging_functions = {qualname for qualname, fact in facts.items() if fact.logs}
    observable = set(logging_functions)
    for qualname, fact in facts.items():
        if any(
            callee in logging_functions for call in fact.calls for callee in by_name.get(call, ())
        ):
            observable.add(qualname)
    return observable


def _fan_out_limit(fact: FunctionFact) -> int:
    return (
        PRESENTATION_FAN_OUT
        if fact.module.startswith(PRESENTATION_LAYER)
        else ORCHESTRATION_FAN_OUT
    )


def unobserved_orchestrators(facts: dict[str, FunctionFact], layers: tuple[str, ...]) -> list[str]:
    observable = _observable(facts)
    return [
        f"{fact.qualname}: public {'I/O ' if fact.io else ''}orchestration "
        + f"(fan-out {fact.fan_out}) neither logs nor delegates to a logging function"
        for fact in sorted(facts.values(), key=lambda item: item.qualname)
        if fact.module.startswith(layers)
        and fact.is_public
        and (fact.io or fact.fan_out >= _fan_out_limit(fact))
        and fact.qualname not in observable
    ]


def commands_without_stage(facts: dict[str, FunctionFact], commands: dict[str, str]) -> list[str]:
    return [
        f"{command}: handler {qualname} is not decorated with stage"
        for command, qualname in sorted(commands.items())
        if qualname not in facts or STAGE not in decorator_names(facts[qualname].node)
    ]


PER_SAMPLE_ITERABLE = re.compile(r"(row|sample|record|packet|flow|feature|batch|chunk|epoch)s?\b")


def _is_log_call(node: ast.AST) -> bool:
    return (
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr in LOG_METHODS
    )


def _hot_logging(node: ast.AST) -> list[ast.AST]:
    found: list[ast.AST] = []
    for child in ast.walk(node):
        hot_body: list[ast.AST] = []
        if isinstance(
            child, ast.ListComp | ast.SetComp | ast.DictComp | ast.GeneratorExp | ast.While
        ) or (
            isinstance(child, ast.For | ast.AsyncFor)
            and PER_SAMPLE_ITERABLE.search(ast.unparse(child.iter))
        ):
            hot_body = [child]
        for body in hot_body:
            found.extend(item for item in ast.walk(body) if _is_log_call(item))
    return found


def logging_inside_hot_loops(facts: dict[str, FunctionFact]) -> list[str]:
    return [
        f"{fact.qualname}: log call inside a comprehension, polling loop or per-sample loop"
        for fact in sorted(facts.values(), key=lambda item: item.qualname)
        if _hot_logging(fact.node)
    ]
