# Manuscript data guide

`results/` contains the reported aggregates; `raw/` contains the recorded experimental inputs and outputs. Tables I–VIII belong to the main manuscript. Supplemental Tables S1 and S2 were numbered 9 and 10 before the supplement was separated, so their CSV filenames retain those identifiers.

## Tables

| Manuscript table | Result CSV | Recorded source |
|---|---|---|
| I — Full-round logical resources | [table_01_logical_resources.csv](classic/results/table_01_logical_resources.csv) | `classic/raw/uniform/Z16_P16/keccak_logical.csv` |
| II — Embedding success | [table_02_embedding_success.csv](classic/results/table_02_embedding_success.csv) | Topology-specific embedding CSVs under `classic/raw/uniform/` |
| III — Embedding frontier | [table_03_frontier.csv](classic/results/table_03_frontier.csv) | Same embedding records, first ten attempts per seeded instance |
| IV — Ten- and twenty-attempt resources | [table_04_search_budget.csv](classic/results/table_04_search_budget.csv) | `classic/raw/uniform/Z16_P16/keccak_embedding_full.csv` |
| V — Main QPU results | [table_05_qpu_main.csv](qpu/results/table_05_qpu_main.csv) | `qpu/raw/main/qpu_runs.csv` and `qpu/raw/main/raw_samples/fixed_main/` |
| VI — Chain-strength pilot | [table_06_chain_strength_pilot.csv](qpu/results/table_06_chain_strength_pilot.csv) | `qpu/raw/initial_and_pilot/qpu_runs.csv` and `qpu/raw/initial_and_pilot/raw_samples/chain_pilot/` |
| VII — Round placement | [table_07_round_placement.csv](classic/results/table_07_round_placement.csv) | `classic/raw/first_only/initial_10/` and `classic/raw/round_placement/` |
| VIII — Matched twenty-attempt frontier comparison | [table_08_frontier_20_attempts.csv](classic/results/table_08_frontier_20_attempts.csv) | Both first-only batches and `classic/raw/uniform/Z16_P16/keccak_embedding_full.csv` |
| S1 — QPU chain strengths | [table_09_chain_strength.csv](qpu/results/table_09_chain_strength.csv) | `actual_chain_strength` in `qpu/raw/main/qpu_runs.csv` |
| S2 — Message length and multiple blocks | [table_10_message_length.csv](classic/results/table_10_message_length.csv) | Both run directories under `classic/raw/message_length/` |

## Figures

| Figure | Files |
|---|---|
| 1 — Sponge construction | [TikZ source](classic/results/figure_01.tex); a schematic with no experimental data |
| 2(a) — Logical-resource crossover | [figure_2a.csv](classic/results/figure_2a.csv) |
| 2(b,c) — Physical-resource crossover | [Ideal topologies](classic/results/figure_2bc.csv), [QPU working graph](qpu/results/figure_2bc.csv), [TikZ source](classic/results/figure_02.tex) |
| 3 — Resource changes | [Condition-level observations](classic/results/figure_3_observations.csv), [summary statistics](classic/results/figure_3_statistics.csv), [TikZ source](classic/results/figure_03.tex) |

The TikZ sources are figure-environment fragments, not standalone documents.

## Interpreting the recorded data

- `classic/raw/uniform/Z16_P16/keccak_embedding.csv` represents the initial ten-attempt results. `keccak_embedding_full.csv` includes additional attempts and targets. Select target seeds 0–4 and the intended search budget for the manuscript comparisons; concatenating these files would duplicate records.
- First-only `initial_10/` and `additional_10/` are separate batches. For the twenty-attempt comparison, combine the attempts and select an embedding again using the stated rule; the per-batch selection flags are not the combined selection.
- The [per-target ground-state summary](qpu/results/qpu_target_ground_state.csv) and [per-submission recount](qpu/results/qpu_read_recount_by_submission.csv) supplement the QPU tables. Historical hash-valid metrics in raw files are distinct from the manuscript's full-assignment QUBO ground-state metric.
- `config.json` records settings, `manifest.json` records targets or jobs, and `selected_embeddings.json` records selected chains. Compressed `.json.gz` files store samples, models, or embeddings.
- Historical absolute paths inside raw records describe the original execution environment. Use the locations in this guide to locate files in this repository.

The records needed for the reported tables and figures are included. Complete chain mappings for every historical uniform/frontier search and full physical spin samples before QPU decoding were not retained. The recorded resource measurements and decoded samples used for the reported calculations are included.
