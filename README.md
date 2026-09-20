# QUBO Encodings for the SHA-3 Preimage Problem under Quantum Annealer Hardware Constraints

This repository is the artifact for the anonymous manuscript of the same title. It contains the experimental code and the curated data used for its logical-resource, minor-embedding, round-aware, and QPU chain-integrity results. The supplied results study QUBO encodings and hardware resource requirements; they are not a cryptanalytic security assessment of SHA-3.

## Quick verification

From the repository root, run:

```sh
python code/analyze_date27_results.py --check-paper
```

The command uses only the Python standard library. It recomputes the reported tables, the Figure 2 point set, the analytical count check, the nine round-aware probe outcomes, and the QPU chain-break values from the curated data. It exits with an error if a checked value differs. This check reads the included results; it does not repeat the embedding searches or submit QPU jobs.

## Repository layout

| Path | Contents and paper connection |
|---|---|
| [`code/analyze_date27_results.py`](code/analyze_date27_results.py) | Recomputes the reported values from `data/`. |
| [`code/classic/`](code/classic/) | Logical QUBO construction, ideal-topology embedding, and round-aware experiments. See its [instructions](code/classic/README.md). |
| [`code/qpu/`](code/qpu/) | Advantage2 working-graph embedding and the final fixed-parameter QPU experiment. See its [instructions](code/qpu/README.md). |
| [`data/classic/`](data/classic/) | Logical, ideal Pegasus `P16` and Zephyr `Z12`/`Z16` embedding, and nine round-aware frontier probe results. |
| [`data/qpu/DATE27_keccak_QPU_fixed_DP_PP/`](data/qpu/DATE27_keccak_QPU_fixed_DP_PP/) | Fixed-target manifest, embeddings, per-submission results, summaries, and 1,576 compressed raw-sample files. |
| [`data/paper_evaluation_manifest.json`](data/paper_evaluation_manifest.json) | Effective evaluation subset and protocol. See also the [data guide](data/README.md). |

The dataset is limited to the results used in the manuscript. Simulated-annealing outputs, preliminary QPU parameter pilots, and earlier target-extension runs are not part of the reported evaluation.

## Formulations and instance sizes

The source files and CSV data retain short internal labels:

| Label | Theta encoding | Chi encoding |
|---|---|---|
| `DB` | conventional | conventional |
| `DP` | conventional | compact |
| `PB` | compact | conventional |
| `PP` | compact | compact |
| `RA` | compact in the first instantiated round, conventional thereafter | compact throughout |

For lane width `w`, the experimental instance uses state width `25w`, rate `17w`, capacity `8w`, message length `4w`, and target-hash length `4w`. The setting `w=64`, `R=24` is the full-round SHA3-256 preimage instance with a 256-bit message and target hash. Smaller lane widths and reduced round counts are scaling models; reduced-round instances use the final `R` Keccak rounds and their round constants.

## Where the reported results come from

| Manuscript result | Included data |
|---|---|
| Full-round logical resources (Table I) | `data/classic/Z16_P16/date27_keccak_logical.csv` |
| Encoding effects, embedding frontiers, and Figure 2 ideal-topology points (Tables II-III, Figure 2) | `data/classic/Z16_P16/`, `data/classic/Z12/`, `data/classic/Z12_w1_w2/` |
| Round-aware frontier probes (Section V) | `data/classic/RA_frontier/` |
| QPU chain-break fractions (Table IV) | `data/qpu/DATE27_keccak_QPU_fixed_DP_PP/paper_summary.csv`; per-submission data and raw samples are in the same directory |

The ideal-topology protocol uses five target hashes per condition, ten `minorminer` attempts per target, and a 60-second timeout per attempt. A successful embedding is selected by the fewest physical qubits. The reported topologies are ideal Pegasus `P16` and Zephyr `Z12`/`Z16`. The nine `RA` probes apply the same search budget at one round beyond the observed uniform-formulation frontiers.

The QPU comparison fixes compact Chi and compares `DP` with `PP` on `Advantage2_system1` for `(w,R) = (1,1), (1,2), (1,4), (2,1), (2,2), (2,3)`. The experiment selects one embedding per condition and formulation from 20 attempts and holds it fixed across target hashes. Each submission uses a 100-microsecond anneal, uniform torque compensation with prefactor 1.0, and 250 reads for each of four spin-reversal transforms. Broken chains are decoded by majority vote. The dataset contains 14, 9, and 12 distinct target hashes for the three `w=1` conditions and 54 for each `w=2` condition, producing 1,576 submissions and raw-sample files.

## Re-running experiments

The [classic guide](code/classic/README.md) gives the logical-build and ideal-embedding commands. The [QPU guide](code/qpu/README.md) identifies `run_date27_keccak_qpu_fixed_dp_pp.py` as the final experiment entry point and gives its self-test, embedding, preflight, and run stages. Experiment drivers require the Ocean packages listed in their `requirements_state_width_iota.txt` files. QPU submission additionally requires access to a compatible D-Wave solver and a separately configured credential; it consumes QPU time. No credential is included here.

`minorminer` is heuristic, and the available QPU working graph may differ from the one used for the reported run. The included data and quick verification command reproduce the paper's calculations from the recorded evaluation; a fresh hardware run may produce different embeddings or samples.

## Portable path metadata

All paths stored in the curated CSV and JSON files are relative to this repository root. In `qpu_runs.csv`, `raw_samples_path` points to an included compressed sample. In the classic configuration JSON files, `logical_csv` points to the included logical CSV, while `out_dir` records a relative destination for generated outputs that are not bundled. These path fields were normalized for portability and anonymous release after the experiments; the recorded run hashes and numerical results were retained.
