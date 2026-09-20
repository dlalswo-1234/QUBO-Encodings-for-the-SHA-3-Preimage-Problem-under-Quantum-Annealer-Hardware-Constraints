# DATE'27 paper evaluation data

This directory contains the data used for the paper's reported logical-resource,
minor-embedding, embedding-frontier, round-aware, and QPU chain-break results.

## Classic data

- `classic/Z16_P16/date27_keccak_logical.csv` supports the full-round logical
  resource table, logical percentage changes, and the analytical count checks.
- `classic/Z16_P16/date27_keccak_embedding.csv` contains only target seeds 0--4
  and embedding seeds 0--9. Its `selected_embedding` field was recomputed within
  those ten attempts by minimizing physical-qubit count, followed by maximum
  chain length, mean chain length, embedding time, and embedding seed.
- `classic/Z12` and `classic/Z12_w1_w2` contain the corresponding Z12 embedding
  data for the same five-target, ten-attempt evaluation protocol.
- `classic/RA_frontier` contains all nine targeted round-aware frontier probes.
  The two successful and seven unsuccessful probes are all retained.

The JSON configuration files record the source runs from which the paper subset
was obtained. The effective evaluation subset is specified in
`paper_evaluation_manifest.json`.

## QPU data

`qpu/DATE27_keccak_QPU_fixed_DP_PP` contains the final fixed-parameter QPU
experiment used for the paper. It includes the six evaluated conditions, the
two compared formulations, selected embeddings, target manifest, per-submission
results, per-target and paper summaries, and all 1,576 raw sample files.

Simulated-annealing outputs, preliminary QPU parameter pilots, and the earlier
target-extension runs are not part of the reported evaluation and are excluded.
