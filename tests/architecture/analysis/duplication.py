import ast
import copy
from collections.abc import Iterator
from dataclasses import dataclass
from typing import cast, override

from tests.architecture.analysis.rules import (
    ENUM_BASE_NAMES,
    SourceUnit,
    function_nodes,
    record_fields,
)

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
