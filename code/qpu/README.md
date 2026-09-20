# Advantage2 QPU experiment

The paper compares the following two formulations on the working graph of
`Advantage2_system1`:

| Internal label | Theta encoding | Chi encoding |
|---|---|---|
| `DP` | conventional | compact |
| `PP` | compact | compact |

The six conditions are `(w,R) = (1,1), (1,2), (1,4), (2,1), (2,2), (2,3)`.
Every submission uses a 100-microsecond anneal, uniform torque compensation
with prefactor 1.0, four spin-reversal transforms, and 250 reads per transform.

`run_date27_keccak_qpu_fixed_dp_pp.py` is the paper entry point.
`run_date27_keccak_qpu.py` is retained because the final runner imports its
checkpointing, embedding, sampling, and evaluation utilities; it is not the
reported pilot experiment entry point.

## Requirements

Install the Ocean dependencies and configure the token outside the source code:

```sh
python3 -m pip install -r requirements_state_width_iota.txt
dwave config create
dwave ping
```

## Execution

When the repository keeps `code` and `data` as sibling directories, the final
target manifest is detected automatically.

```sh
python3 run_date27_keccak_qpu_fixed_dp_pp.py --stage self-test
python3 run_date27_keccak_qpu_fixed_dp_pp.py \
  --stage embed --solver Advantage2_system1
python3 run_date27_keccak_qpu_fixed_dp_pp.py --stage preflight
python3 run_date27_keccak_qpu_fixed_dp_pp.py --stage run --confirm-qpu
python3 run_date27_keccak_qpu_fixed_dp_pp.py --stage status
```

If the data directory is elsewhere, pass the paper manifest explicitly:

```sh
python3 run_date27_keccak_qpu_fixed_dp_pp.py \
  --stage self-test \
  --target-manifest-template /path/to/target_manifest.json
```

The `embed` stage performs 20 `minorminer` attempts with a 60-second timeout
and selects the embedding using the fewest physical qubits. `preflight` freezes
and validates the exact paper targets without QPU access. Only `run` submits
paid QPU jobs, and it requires `--confirm-qpu`.

The output directory contains the configuration, fixed target manifest,
embedding attempts, selected embeddings, per-submission QPU results, raw
samples, and the per-target and paper summaries.
