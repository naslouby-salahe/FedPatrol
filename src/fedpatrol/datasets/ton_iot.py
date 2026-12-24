from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np

from fedpatrol.config import study_config
from fedpatrol.core.scaling import fit_scaler
from fedpatrol.datasets.sites import (
    AttackPool,
    MeasuredTraffic,
    PreparedDataset,
    assemble,
    compress,
    first_occurrences,
    without_gaps,
)
from fedpatrol.paths import raw_source
from fedpatrol.runtime.logs import step
from fedpatrol.types import (
    CategoryName,
    CellVector,
    Concentration,
    Dataset,
    FamilyName,
    FeatureMatrix,
    FeatureName,
    HostField,
    LabelTexts,
    Seed,
    Share,
    SiteCount,
    SiteIndex,
    SiteName,
    TrafficLabel,
)


@dataclass(frozen=True, slots=True)
class HostTraffic:
    rows: FeatureMatrix
    hosts: LabelTexts
    families: LabelTexts


def host_features() -> tuple[FeatureName, ...]:
    settings = study_config().datasets.hosts
    return (
        *settings.measures,
        *(FeatureName(f"protocol_{name}") for name in settings.protocols),
        *(FeatureName(f"service_{name}") for name in settings.services),
        *(FeatureName(f"state_{name}") for name in settings.connection_states),
    )


def _indicators(values: LabelTexts, categories: tuple[CategoryName, ...]) -> FeatureMatrix:
    present = [np.char.find(values, f";{category};") >= 0 for category in categories]
    return np.column_stack(present).astype(np.float64)


@step
def read_host_traffic() -> HostTraffic:
    import duckdb

    settings = study_config().datasets.hosts
    with duckdb.connect() as db:
        db.execute("set threads = 1")
        db.execute("set variable source = ?", [raw_source(Dataset.TON_IOT).as_posix()])
        db.execute("set variable measures = ?", [list(settings.measures)])
        db.execute("""
            create temp view traffic as
            select
                src_ip as host,
                if(label = '0', 'benign', type) as family,
                concat(';', proto, ';') as protocol,
                concat(';', service, ';') as service,
                concat(';', conn_state, ';') as state,
                coalesce(try_cast(columns(
                    name -> list_contains(getvariable('measures'), name)
                ) as double), 0)
            from read_csv(getvariable('source'), all_varchar = true, header = true)
        """)
        table = db.table("traffic").fetchnumpy()
    measures = np.column_stack(
        [np.asarray(table[name], dtype=np.float64) for name in settings.measures]
    )
    categories = [
        _indicators(np.asarray(table[HostField.PROTOCOL], np.str_), settings.protocols),
        _indicators(np.asarray(table[HostField.SERVICE], np.str_), settings.services),
        _indicators(np.asarray(table[HostField.STATE], np.str_), settings.connection_states),
    ]
    return HostTraffic(
        rows=np.column_stack([without_gaps(measures), *categories]),
        hosts=np.asarray(table[HostField.HOST], dtype=np.str_),
        families=np.asarray(table[HostField.FAMILY], dtype=np.str_),
    )


def _shuffled(rows: FeatureMatrix, seed: Seed, position: SiteIndex) -> FeatureMatrix:
    return np.random.default_rng([seed, position]).permutation(rows)


def _attack_pools(traffic: HostTraffic) -> dict[FamilyName, AttackPool]:
    settings = study_config().datasets
    roles = settings.families[Dataset.TON_IOT]
    pools: dict[FamilyName, AttackPool] = {}
    for position, family in enumerate((*roles.known, *roles.validation, *roles.test)):
        rows = traffic.rows[np.char.equal(traffic.families, family)]
        unique = rows[first_occurrences(rows)]
        order = SiteIndex(settings.hosts.hosts + position)
        shuffled = _shuffled(unique, settings.partition_seed, order)
        kept = shuffled[: settings.hosts.most_attacks_per_family]
        pools[family] = AttackPool(kept, np.empty(0, dtype=np.str_))
    return pools


def _assemble_sites(
    traffic: HostTraffic, sites: Mapping[SiteName, FeatureMatrix], duplicate_share: Share
) -> PreparedDataset:
    settings = study_config().datasets
    most_benign = settings.most_benign_flows[Dataset.TON_IOT]
    benign = {
        name: _shuffled(rows[:most_benign], settings.partition_seed, SiteIndex(position))
        for position, (name, rows) in enumerate(sites.items())
    }
    return assemble(
        MeasuredTraffic(
            dataset=Dataset.TON_IOT,
            features=host_features(),
            benign=benign,
            attacks=_attack_pools(traffic),
            duplicate_share=duplicate_share,
        )
    )


def load_ton_iot() -> PreparedDataset:
    traffic = read_host_traffic()
    is_benign = np.char.equal(traffic.families, TrafficLabel.BENIGN)
    unique: dict[SiteName, FeatureMatrix] = {}
    hosts = np.unique(traffic.hosts[is_benign])
    for index in range(len(hosts)):
        host = SiteName(f"{hosts[index]}")
        rows = traffic.rows[is_benign & np.char.equal(traffic.hosts, host)]
        unique[host] = rows[first_occurrences(rows)]
    largest = sorted(unique, key=lambda name: (-len(unique[name]), name))
    chosen = {name: unique[name] for name in largest[: study_config().datasets.hosts.hosts]}
    kept = sum(len(rows) for rows in unique.values())
    return _assemble_sites(traffic, chosen, Share(1 - kept / np.count_nonzero(is_benign)))


def _behaviour_modes(rows: FeatureMatrix, seed: Seed) -> CellVector:
    from sklearn.cluster import MiniBatchKMeans

    settings = study_config().datasets.mixture
    flows = compress(rows)
    clusters = MiniBatchKMeans(
        n_clusters=settings.modes,
        random_state=seed,
        n_init=settings.restarts,
        batch_size=settings.batch_size,
    )
    return np.asarray(clusters.fit_predict(fit_scaler([flows]).apply(flows)), dtype=np.int64)


def _deal_flows(
    modes: CellVector, concentration: Concentration, seed: Seed, count: SiteCount
) -> CellVector:
    generator = np.random.default_rng(seed)
    owners = np.zeros(len(modes), dtype=np.int64)
    for mode in range(study_config().datasets.mixture.modes):
        members = generator.permutation(np.flatnonzero(np.equal(modes, mode)))
        shares = generator.dirichlet(np.full(count, concentration))
        owners[members] = np.repeat(np.arange(count), generator.multinomial(len(members), shares))
    return owners


def mixed_sites(concentration: Concentration, seed: Seed, count: SiteCount) -> PreparedDataset:
    traffic = read_host_traffic()
    benign = traffic.rows[np.char.equal(traffic.families, TrafficLabel.BENIGN)]
    unique = benign[first_occurrences(benign)]
    owners = _deal_flows(_behaviour_modes(unique, seed), concentration, seed, count)
    generator = np.random.default_rng([seed, count])
    sites = {
        SiteName(f"mixture_{index}"): generator.permutation(unique[owners == index])
        for index in range(count)
    }
    return _assemble_sites(traffic, sites, Share(1 - len(unique) / len(benign)))
