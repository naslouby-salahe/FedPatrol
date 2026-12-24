import ast
import re
import subprocess
import textwrap
from collections import Counter
from collections.abc import Callable
from pathlib import Path

import pytest

from tests.architecture.analysis.rules import (
    LOG_METHODS,
    SourceUnit,
    contains_logging,
    read_units,
    record_fields,
)
from tests.architecture.analysis.source_index import (
    REPOSITORY_ROOT,
    SOURCE_ROOT,
    TYPE_MODULE,
    production_files,
    project_table,
)

LOGS_MODULE = SOURCE_ROOT / "runtime" / "logs.py"
PATHS_MODULE = SOURCE_ROOT / "paths.py"
LOGGING_LIBRARIES = frozenset({"logging", "structlog"})
GENERIC_MODULES = frozenset({"common", "core", "helpers", "misc", "utils"})
DOCKER_FILES = frozenset(
    {".dockerignore", "docker-compose.yaml", "docker-compose.yml", "dockerfile"}
)
REPOSITORY_DIRECTORIES = frozenset(
    {"configs", "data", "docs", "outputs", "results", "src", "tests"}
)
UNFINISHED_MARKER = re.compile(
    r"\b(?:TODO|FIXME|XXX|HACK|NOT\s+IMPLEMENTED|PLACEHOLDER)\b", re.IGNORECASE
)
FILE_LITERAL = re.compile(r"\.(?:csv|gz|json|npy|npz|parquet|pt|toml|yaml|yml)$|/")

FROZEN_BASE = "FrozenRecord"
FIXED_NUMBERS = frozenset({"LogLevel", "Unit"})
FROZEN_DATACLASS = "frozen=True, slots=True"


def _units(*excluded: str) -> tuple[SourceUnit, ...]:
    files = tuple(path for path in production_files() if path.name not in excluded)
    return read_units(files, REPOSITORY_ROOT, TYPE_MODULE)


def docstrings(unit: SourceUnit) -> list[str]:
    return [
        f"{unit.at(node)} has a docstring"
        for node in ast.walk(unit.tree)
        if isinstance(node, ast.Module | ast.ClassDef | ast.FunctionDef | ast.AsyncFunctionDef)
        and ast.get_docstring(node, clean=False) is not None
    ]


def unfinished_markers(unit: SourceUnit) -> list[str]:
    return [
        f"{unit.label}:{number} unfinished work marker"
        for number, line in enumerate(unit.text.splitlines(), start=1)
        if UNFINISHED_MARKER.search(line)
    ]


def numeric_defaults(unit: SourceUnit) -> list[str]:
    return [
        f"{unit.at(node)} {node.name} has a numeric default"
        for node in ast.walk(unit.tree)
        if isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef)
        for default in (*node.args.defaults, *node.args.kw_defaults)
        if isinstance(default, ast.Constant)
        and isinstance(default.value, int | float)
        and not isinstance(default.value, bool)
    ]


def _is_text(node: ast.expr) -> bool:
    return isinstance(node, ast.Constant) and isinstance(node.value, str)


def path_literals(unit: SourceUnit) -> list[str]:
    found: list[str] = []
    for node in ast.walk(unit.tree):
        if (
            isinstance(node, ast.Constant)
            and isinstance(node.value, str)
            and (FILE_LITERAL.search(node.value) or node.value in REPOSITORY_DIRECTORIES)
        ):
            found.append(f"{unit.at(node)} path literal {node.value!r}")
        if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Div) and _is_text(node.right):
            found.append(f"{unit.at(node)} manual path concatenation")
    return found


def logging_library_imports(unit: SourceUnit) -> list[str]:
    found: list[str] = []
    for node in ast.walk(unit.tree):
        modules: list[str] = []
        if isinstance(node, ast.Import):
            modules = [alias.name for alias in node.names]
        elif isinstance(node, ast.ImportFrom):
            modules = [node.module or ""]
        if any(module.split(".")[0] in LOGGING_LIBRARIES for module in modules):
            found.append(f"{unit.at(node)} imports a logging library")
    return found


def log_calls(unit: SourceUnit) -> list[str]:
    return [
        f"{unit.at(node)} logs directly; decorate with stage or step"
        for node in ast.walk(unit.tree)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr in LOG_METHODS
    ]


def unfrozen_records(unit: SourceUnit) -> list[str]:
    found: list[str] = []
    for node in ast.walk(unit.tree):
        if not isinstance(node, ast.ClassDef):
            continue
        bases = {ast.unparse(base) for base in node.bases}
        decorators = [ast.unparse(item) for item in node.decorator_list]
        if "BaseModel" in bases and node.name != FROZEN_BASE:
            found.append(f"{unit.at(node)} {node.name} must extend {FROZEN_BASE}")
        if any(
            item.startswith("dataclass") and FROZEN_DATACLASS not in item for item in decorators
        ):
            found.append(f"{unit.at(node)} {node.name} must be a frozen slotted dataclass")
    return found


def record_defaults(unit: SourceUnit) -> list[str]:
    return [
        f"{unit.at(item)} {node.name} gives a record field a default"
        for node in ast.walk(unit.tree)
        if isinstance(node, ast.ClassDef)
        for item in record_fields(node)
        if item.value is not None
    ]


def hidden_tunables(unit: SourceUnit) -> list[str]:
    return [
        f"{unit.at(node)} {node.name} hides a tunable number; put it in configs/"
        for node in ast.walk(unit.tree)
        if isinstance(node, ast.ClassDef)
        and node.name not in FIXED_NUMBERS
        and "IntEnum" in {ast.unparse(base) for base in node.bases}
    ]


def _config_records() -> frozenset[str]:
    tree = ast.parse((SOURCE_ROOT / "config.py").read_text(encoding="utf-8"))
    return frozenset(node.name for node in tree.body if isinstance(node, ast.ClassDef))


def threaded_config(unit: SourceUnit) -> list[str]:
    records = _config_records()
    found: list[str] = []
    for node in ast.walk(unit.tree):
        if isinstance(node, ast.arg) and node.annotation is not None:
            if records & {
                name.id for name in ast.walk(node.annotation) if isinstance(name, ast.Name)
            }:
                found.append(f"{unit.at(node)} {node.arg} passes configuration; read it instead")
        elif isinstance(node, ast.Name) and node.id == "load_config":
            found.append(f"{unit.at(node)} loads configuration outside the config module")
    return found


def silent_handlers(unit: SourceUnit) -> list[str]:
    return [
        f"{unit.at(node)} handler neither raises nor logs"
        for node in ast.walk(unit.tree)
        if isinstance(node, ast.ExceptHandler)
        and not any(isinstance(item, ast.Raise) for item in ast.walk(node))
        and not contains_logging(node)
    ]


def _tracked_and_new_files() -> list[str]:
    listing = subprocess.run(
        ["git", "ls-files", "--cached", "--others", "--exclude-standard"],
        cwd=REPOSITORY_ROOT,
        capture_output=True,
        text=True,
        check=True,
    )
    return listing.stdout.splitlines()


@pytest.mark.parametrize(
    "check",
    [
        docstrings,
        unfinished_markers,
        numeric_defaults,
        silent_handlers,
        unfrozen_records,
        record_defaults,
        hidden_tunables,
    ],
)
def test_production_follows_hygiene_rule(check: Callable[[SourceUnit], list[str]]) -> None:
    assert not [finding for unit in _units() for finding in check(unit)]


def test_paths_are_built_only_by_the_paths_module() -> None:
    units = _units(PATHS_MODULE.name, TYPE_MODULE.name)
    assert not [finding for unit in units for finding in path_literals(unit)]


def test_only_the_logs_module_imports_logging_libraries_or_calls_a_logger() -> None:
    units = _units(LOGS_MODULE.name)
    assert not [finding for unit in units for finding in logging_library_imports(unit)]
    assert not [finding for unit in units for finding in log_calls(unit)]


def test_no_generic_dumping_ground_modules() -> None:
    assert not [path for path in production_files() if path.stem in GENERIC_MODULES]


def test_no_container_files() -> None:
    names = _tracked_and_new_files()
    assert not [name for name in names if name.rsplit("/", 1)[-1].lower() in DOCKER_FILES]


def test_production_never_generates_narrative_markdown() -> None:
    assert not [
        unit.at(node)
        for unit in _units()
        for node in ast.walk(unit.tree)
        if isinstance(node, ast.Constant)
        and isinstance(node.value, str)
        and node.value.endswith(".md")
    ]


@pytest.mark.parametrize(
    ("check", "source"),
    [
        (docstrings, 'def run():\n    """Explain."""\n'),
        (unfinished_markers, "name = 'TODO'\n"),
        (numeric_defaults, "def run(limit=3): ...\n"),
        (path_literals, "target = 'outputs/run'\n"),
        (path_literals, "target = root / 'run'\n"),
        (logging_library_imports, "import structlog\n"),
        (logging_library_imports, "from logging import getLogger\n"),
        (log_calls, "logger.info(LogEvent.OPERATION_STARTED)\n"),
        (unfrozen_records, "class Loose(BaseModel):\n    name: Name\n"),
        (unfrozen_records, "@dataclass\nclass Loose:\n    name: Name\n"),
        (record_defaults, "class Note(FrozenRecord):\n    name: Name = fallback\n"),
        (hidden_tunables, "class Monitoring(IntEnum):\n    INTERVAL_SECONDS = 5\n"),
        (silent_handlers, "try:\n    run()\nexcept OSError:\n    recover()\n"),
    ],
)
def test_hygiene_rule_rejects_its_mutation(
    check: Callable[[SourceUnit], list[str]], source: str
) -> None:
    assert check(SourceUnit.parse("src/fedpatrol/example.py", textwrap.dedent(source)))


HISTORY_WORDS = frozenset(
    {
        "legacy",
        "old",
        "previous",
        "historical",
        "historically",
        "obsolete",
        "deprecated",
        "workaround",
        "hack",
        "kludge",
        "shim",
        "wip",
        "todo",
        "fixme",
        "xxx",
        "scratch",
        "prototype",
        "interim",
        "stopgap",
        "formerly",
        "previously",
        "milestone",
        "roadmap",
    }
)
PROJECT_STEP_TOKEN = re.compile(
    r"^(?:[mjrtu]\d+|a[1-7]|b[1-7]|e[1-3]|f[1-6]|g[0-2]|p[1-5]|st\d+|fp)$"
)
VERSION_TOKEN = re.compile(r"^v\d+$")


def _tokens(name: str) -> list[str]:
    spaced = re.sub(r"([a-z0-9])([A-Z])", r"\1_\2", name)
    return [token.lower() for token in re.split(r"[_\W]+", spaced) if token]


def _declared_names(tree: ast.Module) -> list[tuple[str, int]]:
    names: list[tuple[str, int]] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef):
            names.append((node.name, node.lineno))
        elif isinstance(node, ast.Name):
            names.append((node.id, node.lineno))
        elif isinstance(node, ast.Attribute):
            names.append((node.attr, node.lineno))
        elif isinstance(node, ast.arg | ast.keyword) and node.arg is not None:
            names.append((node.arg, node.lineno))
    return names


def weird_name_findings(label: str, text: str) -> list[str]:
    findings: list[str] = []
    for name, line in _declared_names(ast.parse(text)):
        for token in _tokens(name):
            if token in HISTORY_WORDS:
                findings.append(f"{label}:{line} {name}: history or scratch word {token!r}")
            elif PROJECT_STEP_TOKEN.match(token) or VERSION_TOKEN.match(token):
                findings.append(f"{label}:{line} {name}: internal step or version tag {token!r}")
    return findings


def _repository_findings() -> list[str]:
    findings: list[str] = []
    for root in (SOURCE_ROOT, REPOSITORY_ROOT / "tests"):
        for path in sorted(root.rglob("*.py")):
            findings.extend(
                weird_name_findings(
                    str(path.relative_to(REPOSITORY_ROOT)), path.read_text(encoding="utf-8")
                )
            )
    return findings


def test_no_history_or_internal_step_names_in_source_or_tests() -> None:
    assert not _repository_findings()


@pytest.mark.parametrize(
    "source",
    [
        "def legacy_loader(): ...\n",
        "class HistoricalPolicy: ...\n",
        "x = obj.deprecated_value\n",
        "def run_m5(): ...\n",
        "def f(u3): ...\n",
        "class Schema:\n    TON_IOT_ZEEK_ENGINEERED_V1 = 1\n",
        "workaround_count = 3\n",
        "def todo_later(): ...\n",
        "call(previously_used=1)\n",
        "milestone_count = 3\n",
        "def load_roadmap(): ...\n",
        "def previous_margins(): ...\n",
        "old_rows = 1\n",
        "run_fp()\n",
        "def camouflage_e2(): ...\n",
    ],
)
def test_naming_rule_rejects_internal_history_and_step_names(source: str) -> None:
    assert weird_name_findings("src/fedpatrol/example.py", source)


@pytest.mark.parametrize(
    "source",
    [
        "def load_scenario(): ...\n",
        "state = ZeekConnectionState.S0\n",
        "x0 = 1\n",
    ],
)
def test_naming_rule_accepts_domain_vocabulary(source: str) -> None:
    assert not weird_name_findings("src/fedpatrol/example.py", source)


def crowded_folders(files: tuple[Path, ...]) -> list[str]:
    modules = Counter(path.parent for path in files if path.name != "__init__.py")
    return [f"{folder} holds {count} modules" for folder, count in modules.items() if count > 9]


def test_source_folders_stay_small_enough_to_scan_at_a_glance() -> None:
    assert not crowded_folders(production_files())


def test_a_crowded_folder_is_rejected() -> None:
    assert crowded_folders(tuple(Path("src/pkg") / f"module_{index}.py" for index in range(10)))


def test_configuration_is_read_globally_and_never_passed_around() -> None:
    units = _units("config.py")
    assert not [finding for unit in units for finding in threaded_config(unit)]


@pytest.mark.parametrize(
    "source",
    [
        "def run(settings: RuntimeSettings) -> None: ...\n",
        "def run(*, config: StudyConfig | None) -> None: ...\n",
        "value = load_config(path, StudyConfig)\n",
    ],
)
def test_threading_or_reloading_configuration_is_rejected(source: str) -> None:
    assert threaded_config(SourceUnit.parse("src/fedpatrol/example.py", source))


def test_source_release_is_limited_to_public_project_inputs() -> None:
    targets = project_table("tool", "hatch", "build", "targets", "sdist")
    assert targets["only-include"] == [
        "src",
        "tests",
        "typings",
        "configs",
        "results",
        "README.md",
        "LICENSE",
        "CITATION.cff",
        "Makefile",
        "pyproject.toml",
        "uv.lock",
        ".python-version",
        ".pre-commit-config.yaml",
    ]
