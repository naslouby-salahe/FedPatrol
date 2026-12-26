# PoC-07: Byzantine Hot-Cell Quorum

## Hypothesis
Because `HotCells` currently clips per-site votes at `5.0` and triggers hot cells at `fewest_malicious = 1.0`, a single dishonest site can forge any hot cell in one round. Requiring multi-site quorum (`>= 2` distinct sites when `K >= 4`) or capping per-site votes at `1.0` with `fewest_malicious = 2.0` upgrades Proposition 5 to single-Byzantine hot-cell immunity and should reduce `missed_malware` under `dishonest_sites=1..3` without hurting clean runs.

## Protocol
- Development validation families, seeds `4–10` (confirmation seeds `201–230` untouched).
- Clean: 4 datasets (`ton_iot`, `nbaiot`, `edge_iiot`, `gotham`) × 3 attacks (`camouflage`, `boundary`, `informed_boundary`).
- Byzantine: `ton_iot`, `gotham` × `camouflage` × `dishonest_sites in {1, 2, 3}`.
- Acceptance gate: adopt only if `dishonest_sites=1..3` improves AND clean overall `missed_malware` does not regress by more than `0.001`.

## Run
```bash
uv run --locked python docs/pocs/poc_07_byzantine_quorum/run.py
```
