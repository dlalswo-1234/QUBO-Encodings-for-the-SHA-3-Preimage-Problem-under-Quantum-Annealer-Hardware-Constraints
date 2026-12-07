# QUBO Encodings for the SHA-3 Preimage Problem under Quantum Annealer Hardware Constraints

Experimental code and recorded data for the manuscript of the same title. The artifact covers logical QUBO resources, minor embedding, round-aware encoding, QPU ground-state rates and chain integrity, and supplementary message-length experiments.

## Repository layout

```text
code/
  classic/       QUBO construction and classical embedding experiments
  qpu/           QPU experiment drivers and offline sample analysis
data/
  classic/
    results/     Table CSVs, figure data, and TikZ sources
    raw/         Recorded configurations, searches, and saved embeddings
  qpu/
    results/     QPU table CSVs and ground-state summaries
    raw/         Main submissions, pilot submissions, and decoded samples
```

Start with the [table and figure data guide](data/README.md). The manuscript has eight main tables and two supplemental tables; the data filenames retain their original table identifiers.

## Code entry points

| Purpose | Script |
|---|---|
| Four uniform formulations | [run_keccak_experiment.py](code/classic/run_keccak_experiment.py) |
| First-only frontier probes | [run_ra_frontier.py](code/classic/run_ra_frontier.py) |
| Middle-only and last-only placement | [run_middle_only_frontier.py](code/classic/run_middle_only_frontier.py), [run_last_only_frontier.py](code/classic/run_last_only_frontier.py) |
| Message length and multiple absorption blocks | [run_multiblock_message_embedding.py](code/classic/run_multiblock_message_embedding.py) |
| Fixed-parameter QPU experiment | [run_keccak_qpu_fixed_dp_pp.py](code/qpu/run_keccak_qpu_fixed_dp_pp.py) |
| Offline ground-state recount | [recount_ground_states.py](code/qpu/recount_ground_states.py) |

The source and recorded data use internal labels: `DB` denotes conventional theta/conventional chi, `DP` denotes hybrid (conventional theta/compact chi), `PB` denotes compact theta/conventional chi, and `PP` denotes fully compact. `RA` denotes first-only: compact theta in the first instantiated round of the entire sponge, conventional theta thereafter, and compact chi throughout.

`code/protocol_ids.json` preserves identifiers used to generate the experimental seeds. Other Python files support the entry points above.

## Check the recorded baseline results

From the repository root:

```sh
python3 code/analyze_results.py --check-paper
```

This standard-library command checks the baseline logical-resource, embedding, initial frontier, and QPU chain-break calculations against their recorded reference values. The complete current table set, including later experiments and ground-state results, is listed in the data guide.

## Dependencies and execution

Install the experiment dependencies in your Python environment:

```sh
python3 -m pip install -r code/classic/requirements_state_width_iota.txt
```

Both code directories supply the same dependency list. Each experiment entry point provides `--help`. New experiment outputs default to ignored directories under `data/classic/raw/new_runs/` or `data/qpu/raw/new_runs/`.

To recount the saved decoded QPU samples offline:

```sh
python3 code/qpu/recount_ground_states.py --output data/qpu/raw/new_runs/recount
```

This recount requires the experiment dependencies but does not submit QPU jobs. Live QPU execution requires separately configured D-Wave access. Fresh embedding searches or hardware submissions can produce different outcomes from the recorded runs.
