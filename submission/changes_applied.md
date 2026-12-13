# Change feed log

What PolicyPilot did with each event of the three releases. Source: the `report.json` of each
release state produced by `scripts.apply_changes` (offline, no model call), applied in folder then
line order after every path and payload SHA-256 was checked. The baseline catalog is only read;
each release produces a new state.

**Not yet done:** no release content is in the serving index (Pinecone/Neo4j), so no answer has
been produced from these states by a model, and no release evaluation has been run.

## Release 1 (2026-11-25)

| Event | Action | Version | Effective | What the system did |
|:--|:--|:--|:--|:--|
| `evt_r1_001` | UPSERT | `CPS-SOP-211@v3` (auto-credit threshold $250 to $500) | 2026-12-01 | Added. Supersedes v2 **from 2026-12-01**; until then v2 stays in force, so the new rule is not applied early. |
| `evt_r1_002` | UPSERT | `OB-2026-21@v1` (bulletin announcing the threshold) | 2026-11-25 | Added. |

## Release 2 (2026-11-27)

| Event | Action | Version | Effective | What the system did |
|:--|:--|:--|:--|:--|
| `evt_r2_003` | UPSERT | `OB-2026-21@v2` (QuickSend not eligible) | 2026-11-27 | Added; supersedes v1. v1 remains for dates before 2026-11-27. |
| `evt_r2_005` | UPSERT | `MEMO-2026-11@v1` (retirement and removal memo) | 2026-11-27 | Added. |
| `evt_r2_090` | RETIRE | `WI-031@v1` (cited the expired 2020 exception) | 2026-11-27 | Not in force from that date; text kept, so earlier dates still see it. |
| `evt_r2_091` | DELETE | path only; holds `DOP-211@v2` | 2026-11-27 | Removed that one shared-drive copy. Another copy remains and the version stays blocked (its identity collision was already unresolved), so it was never usable as evidence. |

## Release 3 (2026-11-28)

| Event | Action | Version | Effective | What the system did |
|:--|:--|:--|:--|:--|
| `evt_r3_004` | UPSERT | `OB-2026-21@v3` (threshold effective 2026-12-01) | 2026-11-28 | Added; supersedes v2. |

## Effect on the serving index

Computed from the three states, against the 329 indexable baseline versions:

| Release | Versions to index | Chunks | Versions to remove |
|:--|:--|--:|:--|
| 1 | `CPS-SOP-211@v3`, `OB-2026-21@v1` | 28 | none |
| 2 | `MEMO-2026-11@v1`, `OB-2026-21@v2` | 11 | none |
| 3 | `OB-2026-21@v3` | 6 | none |

`scripts.ingest --all --release N` performs that increment with the same budget, resume and plan
approval as the baseline run.

## Limitations

- Dates above are **document version** validity. When a rule inside a version takes effect (the
  bulletin's own 2026-12-01 threshold date) is read from the text, not modelled separately.
- Release lineage is kept in the catalog; it is not written to Neo4j as lineage edges.
