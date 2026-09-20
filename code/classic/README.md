# Classic logical and minor-embedding experiments

This directory contains the code used for the logical-resource, ideal-topology
minor-embedding, embedding-frontier, and round-aware results in the paper.

The internal formulation labels map to the paper as follows:

| Label | Theta encoding | Chi encoding |
|---|---|---|
| `DB` | conventional | conventional |
| `DP` | conventional | compact |
| `PB` | compact | conventional |
| `PP` | compact | compact |
| `RA` | compact in the first instantiated round, conventional thereafter | compact |

The reported classic protocol uses target seeds 0--4, ten `minorminer`
attempts per target, and a 60-second timeout per attempt. Simulated annealing is
disabled because it is not part of the reported evaluation.

## Requirements

```sh
python3 -m pip install -r requirements_state_width_iota.txt
```

## P16 and Z16 sweep

On Windows, the two numerical arguments are the logical-build and embedding
worker counts:

```bat
run_date27_keccak_windows.bat self-test
run_date27_keccak_windows.bat build 1 0
run_date27_keccak_windows.bat hardware 1 2
```

The wrapper fixes the paper protocol and evaluates `DB`, `DP`, `PB`, and `PP`.

## Z12 sweep

The Z12 runner consumes the logical CSV produced by the main sweep. The paper
uses `run_date27_z12_ideal.py` for lane widths 4--64 and the same runner with
lane widths 1 and 2 for the follow-up sweep. Example:

```sh
python3 run_date27_z12_ideal.py \
  --stage embedding \
  --logical-csv outputs/DATE27_keccak_main/date27_keccak_logical.csv \
  --lane-widths 1,2,4,8,16,32,64 \
  --rounds full \
  --target-seeds 0:4 \
  --embedding-seeds 10 \
  --embedding-timeout 60 \
  --no-logical-sa --no-embedded-sa
```

## Round-aware frontier probes

The following command runs the exact nine probes reported in the paper:

```sh
python3 run_date27_ra_frontier.py --self-test
python3 run_date27_ra_frontier.py --build-jobs 1 --jobs 1
```

Use `--only Z16_w1_R12 Z16_w2_R5` to run a selected subset.
