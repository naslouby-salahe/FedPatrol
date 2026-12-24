import ast
import hashlib
import re
import subprocess

import pytest

from tests.architecture.rules import SourceUnit, read_units
from tests.architecture.source_index import (
    REPOSITORY_ROOT,
    TYPE_MODULE,
    production_files,
    project_table,
)

ASSISTANT_DIGESTS = frozenset(
    {
        "053ea4804ef1bb33d4a3d6fb024a614b6d257cebc2bc7cd915da9c9522f37ffc",
        "3ea125d0bff386e6754b3782b300016fc79a9cf8f8669c0a5c3db64467ddb681",
        "57de4cf40144bdf7d00010f2f5557a7d642c2b9705309bfade167dd313e2ca93",
        "5d72436256ada53828b51895a94bb8489e9f1ac4fe937a8024ef1594e7045ff6",
        "60965168ce762e949600281ba6d01fee136e5b6e8257b1f216f9025ed324474c",
        "7d3194f79e645c42e4396dda38be04766810ec6a00d00aced3ffc2a0a1f1a9ef",
        "c70eca6b0f88f44d81a41311647e50fda1ac454ec04ffd442b0eb4743a993131",
        "c857d09db23e6822e3600bc06ad8d58f92ed62bc8efd81c753f77048662cb97d",
    }
)
PRIVATE_REFERENCE = re.compile(r"docs/[A-Za-z]+\.md|literatur[e]/")
DESIGN_FOLDER = "docs/"
IGNORE_FILE = ".gitignore"
PUBLISHED_PREFIX = "published_"
REPORTING_FOLDER = "src/fedpatrol/reporting/"
LAYER_ORDER = (
    "cli",
    "reporting",
    "experiment",
    "federation",
    "attacks",
    "baselines",
    "core",
    "datasets",
    "learning",
    "evaluation",
    "runtime",
    "paths",
    "config",
    "types",
)


def _tracked_texts() -> dict[str, str]:
    listing = subprocess.run(
        ["git", "ls-files", "--cached", "--others", "--exclude-standard"],
        cwd=REPOSITORY_ROOT,
        capture_output=True,
        text=True,
        check=True,
    )
    paths = [REPOSITORY_ROOT / name for name in listing.stdout.splitlines()]
    return {
        str(path.relative_to(REPOSITORY_ROOT)): path.read_text(encoding="utf-8", errors="replace")
        for path in paths
        if path.is_file()
    }


def names_an_assistant(text: str) -> bool:
    words: set[str] = set(re.findall(r"[a-z]+", text.lower()))
    return any(hashlib.sha256(word.encode()).hexdigest() in ASSISTANT_DIGESTS for word in words)


def publishes_results(unit: SourceUnit) -> list[str]:
    return [
        f"{unit.at(node)} writes published results outside reporting"
        for node in ast.walk(unit.tree)
        if isinstance(node, ast.Name)
        and node.id.startswith(PUBLISHED_PREFIX)
        and not unit.label.startswith(REPORTING_FOLDER)
    ]


def test_no_tracked_file_names_an_assistant() -> None:
    assert not [name for name, text in _tracked_texts().items() if names_an_assistant(text)]


def test_the_assistant_rule_reads_whole_words() -> None:
    assert not names_an_assistant("a plain sentence about malware")


def test_tracked_files_never_point_at_private_documents() -> None:
    assert not [
        name
        for name, text in _tracked_texts().items()
        if name != IGNORE_FILE
        and not name.startswith(DESIGN_FOLDER)
        and PRIVATE_REFERENCE.search(text)
    ]


def test_there_is_no_scripts_folder() -> None:
    assert not [name for name in _tracked_texts() if name.startswith("scripts/")]


def test_only_reporting_writes_published_results() -> None:
    units = read_units(production_files(), REPOSITORY_ROOT, TYPE_MODULE)
    outside = [unit for unit in units if unit.label != "src/fedpatrol/paths.py"]
    assert not [finding for unit in outside for finding in publishes_results(unit)]


@pytest.mark.parametrize(
    ("label", "rejected"),
    [("src/fedpatrol/experiment/runs.py", True), ("src/fedpatrol/reporting/tables.py", False)],
)
def test_the_results_rule_depends_on_the_folder(label: str, *, rejected: bool) -> None:
    unit = SourceUnit.parse(label, "target = published_table_path(name)\n")
    assert bool(publishes_results(unit)) is rejected


def test_the_import_contract_lists_the_layers_in_order() -> None:
    contracts = project_table("tool", "importlinter")["contracts"]
    assert tuple(re.findall(r"fedpatrol\.(\w+)", str(contracts))) == LAYER_ORDER
