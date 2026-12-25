import re
from functools import cache

import numpy as np

from fedpatrol.config import study_config
from fedpatrol.datasets.sites import PreparedDataset, SiteFlows
from fedpatrol.federation.rounds import FederatedRun, complete_rounds
from fedpatrol.federation.setup import (
    FederationSetup,
    RunOptions,
    RunRequest,
    SiteLayout,
    set_up_federation,
    standard_options,
)
from fedpatrol.types import (
    Attack,
    Dataset,
    FamilyName,
    FamilySplit,
    FeatureName,
    FlowMatrix,
    Method,
    Seed,
    Share,
    SiteName,
)
from tests.support.workspace import REPOSITORY_STUDY, write_study_config

LAYOUT = SiteLayout(dataset=Dataset.TON_IOT, concentration=None, site_count=None)
FEATURES = 6
SITES = 4


def shorten_study(rounds: int = 7, window_flows: int = 80) -> None:
    text = re.sub(r"(?m)^  rounds: \d+$", f"  rounds: {rounds}", REPOSITORY_STUDY)
    text = re.sub(r"(?m)^    window_flows: \d+$", f"    window_flows: {window_flows}", text)
    text = text.replace("    epochs: 4\n", "    epochs: 1\n")
    write_study_config(text.replace("    proximal_epochs: 3\n", "    proximal_epochs: 1\n"))


def small_dataset(seed: int = 0) -> PreparedDataset:
    generator = np.random.default_rng(seed)

    def flows(count: int, centre: float, spread: float = 1) -> FlowMatrix:
        place = centre * np.resize([1, -1, 0.5], FEATURES)
        return generator.normal(place, spread, (count, FEATURES)).astype(np.float32)

    sites = tuple(
        SiteFlows(
            name=SiteName(f"site-{index}"),
            bootstrap=flows(60, 0.3 * index),
            threshold=flows(50, 0.3 * index),
            stream=flows(120, 0.3 * index),
            test=flows(60, 0.3 * index),
        )
        for index in range(SITES)
    )
    roles = study_config().datasets.families[Dataset.TON_IOT]
    families = (*roles.known, *roles.validation, *roles.test)
    attacks = {family: flows(60, 1.5 + 0.4 * rank, 0.7) for rank, family in enumerate(families)}
    return PreparedDataset(
        dataset=Dataset.TON_IOT,
        features=tuple(FeatureName(f"feature-{index}") for index in range(FEATURES)),
        sites=sites,
        attacks=attacks,
        known_families=roles.known,
        validation_families=roles.validation,
        test_families=roles.test,
        attack_origins={
            FamilyName(family): np.resize(np.array(["a", "b"]), len(rows))
            for family, rows in attacks.items()
        },
        duplicate_share=Share(0),
    )


@cache
def small_setup(families: FamilySplit = FamilySplit.VALIDATION, seed: int = 1) -> FederationSetup:
    return set_up_federation(small_dataset(), LAYOUT, Seed(seed), families)


def rows_of(*parts: FlowMatrix) -> set[bytes]:
    return {part[[row]].tobytes() for part in parts for row in range(len(part))}


def run_options(**changes: object) -> RunOptions:
    return RunOptions.model_validate({**dict(standard_options()), **changes})


def run_request(
    method: Method = Method.FEDPATROL,
    attack: Attack = Attack.CAMOUFLAGE,
    options: RunOptions | None = None,
    seed: int = 1,
) -> RunRequest:
    return RunRequest(
        layout=LAYOUT,
        method=method,
        attack=attack,
        families=FamilySplit.VALIDATION,
        seed=Seed(seed),
        options=options or standard_options(),
    )


def finished_run(request: RunRequest, setup: FederationSetup) -> FederatedRun:
    run = FederatedRun(request, setup)
    complete_rounds([run])
    return run
