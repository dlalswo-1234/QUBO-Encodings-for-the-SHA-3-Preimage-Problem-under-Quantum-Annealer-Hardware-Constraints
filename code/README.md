# Keccak-to-QUBO DATE'27 artifact

The artifact is organized into `code/classic`, `code/qpu`, and `data`.

- `code/classic` reproduces the four uniform formulations on ideal P16, Z12,
  and Z16 graphs and the nine round-aware frontier probes.
- `code/qpu` contains the final fixed-parameter DP-versus-PP experiment on an
  Advantage2 working graph.
- `data` contains only the results used in the paper, plus source-run
  configuration metadata and the paper evaluation manifest.

Internal labels are retained in CSV files and code for compatibility:

| Label | Theta | Chi |
|---|---|---|
| `DB` | conventional | conventional |
| `DP` | conventional | compact |
| `PB` | compact | conventional |
| `PP` | compact | compact |
| `RA` | compact first round, conventional later | compact |

To recompute the reported tables, Figure 2 point set, analytical count check,
round-aware outcomes, and QPU chain-break values, run from `code`:

```sh
python3 analyze_date27_results.py --check-paper
```

The command exits with an error if any reported value differs from the curated
data. See the README in each code subdirectory for experiment commands.

No D-Wave token is stored in this artifact.
