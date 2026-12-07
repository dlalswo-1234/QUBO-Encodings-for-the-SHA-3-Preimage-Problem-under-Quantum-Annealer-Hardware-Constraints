#!/usr/bin/env python3
"""State-width scaling for 5x5 Keccak-style QUBOs with optional iota.

The script deliberately leaves the earlier benchmark files unchanged. It
imports their baseline and compact-chi encodings, adds the Keccak iota step to
both the QUBO builder and the forward target generator, and evaluates logical
and minor-embedding scaling for lane widths selected by the user.

The default experiment keeps rate, message length, and output length fixed
while sweeping both lane/state width and round count:

    5x5x2   =  50 bits
    5x5x4   = 100 bits
    5x5x8   = 200 bits
    5x5x16  = 400 bits
    5x5x32  = 800 bits

Every width is evaluated at rounds 1 through 4. Widths 16 and 32 are
build-only capacity-frontier points by default. QUBO
construction is kept serial to bound peak memory, while independent minor-
embedding attempts can be distributed across worker processes.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import csv
import hashlib
import importlib.util
import json
import math
import os
import random
import statistics
import sys
import time
import traceback
from concurrent.futures.process import BrokenProcessPool
from pathlib import Path
from typing import Any, Iterable


SCRIPT_DIR = Path(__file__).resolve().parent


def resolve_legacy_dir() -> Path:
    configured = os.environ.get("KECCAK_LEGACY_DIR")
    if configured:
        return Path(configured).expanduser().resolve()
    candidates = (
        SCRIPT_DIR,
        SCRIPT_DIR / "legacy_keccak",
    )
    for candidate in candidates:
        if (candidate / "hardware_aware_keccak_benchmark.py").exists():
            return candidate
    return candidates[0]


LEGACY_DIR = resolve_legacy_dir()
DEFAULT_OUT_DIR = Path(__file__).resolve().parents[2] / "data" / "classic" / "raw" / "new_runs" / "R3_state_width_iota"
EXPECTED_INTERPRETER = os.environ.get("KECCAK_EXPECTED_PYTHON", "")
EXPERIMENT_ID = "R3_state_width_iota"
STATE_BIT_ORDER = "keccak_lane_v1"
FORMULATIONS = ("baseline", "chi_opt")
RHO_OFFSETS_5X5 = (
    (0, 36, 3, 41, 18),
    (1, 44, 10, 45, 2),
    (62, 6, 43, 15, 61),
    (28, 55, 25, 21, 56),
    (27, 20, 39, 8, 14),
)

# Standard Keccak-f round constants. For lane width w, only the low w bits
# participate in iota.
KECCAK_ROUND_CONSTANTS_64 = (
    0x0000000000000001,
    0x0000000000008082,
    0x800000000000808A,
    0x8000000080008000,
    0x000000000000808B,
    0x0000000080000001,
    0x8000000080008081,
    0x8000000000008009,
    0x000000000000008A,
    0x0000000000000088,
    0x0000000080008009,
    0x000000008000000A,
    0x000000008000808B,
    0x800000000000008B,
    0x8000000000008089,
    0x8000000000008003,
    0x8000000000008002,
    0x8000000000000080,
    0x000000000000800A,
    0x800000008000000A,
    0x8000000080008081,
    0x8000000000008080,
    0x0000000080000001,
    0x8000000080008008,
)


LOGICAL_FIELDS = [
    "run_config_hash",
    "experiment_id",
    "state_width",
    "lane_width",
    "model_label",
    "rounds",
    "round_schedule",
    "first_round_index",
    "round_indices",
    "round_constants_hex",
    "iota_enabled",
    "padding_mode",
    "rate_bits",
    "message_bits",
    "hash_bits",
    "target_seed",
    "target_message",
    "target_hash",
    "formulation",
    "embedding_requested",
    "build_only",
    "build_succeeded",
    "build_seconds",
    "logical_variables",
    "logical_couplers",
    "logical_density",
    "mean_degree",
    "max_degree",
    "qubo_terms",
    "and_variables",
    "chi_slack_variables",
    "xor_slack_variables",
    "iota_temp_variables",
    "iota_relation_count",
    "formulation_constraint_total",
    "coefficient_min_nonzero",
    "coefficient_max_abs",
    "coefficient_dynamic_range",
    "normalization_divisor",
    "fixed_hash_nodes",
    "build_error",
]


EMBEDDING_FIELDS = [
    "run_config_hash",
    "experiment_id",
    "state_width",
    "lane_width",
    "model_label",
    "rounds",
    "round_schedule",
    "first_round_index",
    "iota_enabled",
    "rate_bits",
    "message_bits",
    "hash_bits",
    "target_seed",
    "target_message",
    "target_hash",
    "formulation",
    "topology",
    "embedding_seed",
    "embedding_found",
    "selected_embedding",
    "embedding_seconds",
    "logical_variables",
    "logical_couplers",
    "physical_qubits",
    "physical_couplers",
    "expansion_ratio",
    "chain_length_mean",
    "chain_length_median",
    "chain_length_p90",
    "chain_length_p95",
    "chain_length_max",
    "nontrivial_chain_fraction",
    "embedding_error",
]


TARGET_SUMMARY_FIELDS = [
    "run_config_hash",
    "experiment_id",
    "state_width",
    "lane_width",
    "model_label",
    "rounds",
    "round_schedule",
    "first_round_index",
    "iota_enabled",
    "rate_bits",
    "message_bits",
    "hash_bits",
    "target_seed",
    "target_message",
    "target_hash",
    "formulation",
    "topology",
    "attempted_embedding_seeds",
    "successful_embedding_seeds",
    "embedding_success_rate",
    "target_has_any_embedding",
    "selected_embedding_seed",
    "selected_physical_qubits",
    "selected_physical_couplers",
    "selected_expansion_ratio",
    "selected_chain_length_mean",
    "selected_chain_length_max",
    "selected_embedding_seconds",
]


PAIRED_FIELDS = [
    "run_config_hash",
    "experiment_id",
    "row_type",
    "state_width",
    "lane_width",
    "rounds",
    "target_seed",
    "topology",
    "baseline_available",
    "chi_opt_available",
    "paired_embeddable",
    "capacity_extension",
    "baseline_logical_variables",
    "chi_opt_logical_variables",
    "logical_variable_reduction_percent",
    "baseline_logical_couplers",
    "chi_opt_logical_couplers",
    "logical_coupler_reduction_percent",
    "baseline_logical_density",
    "chi_opt_logical_density",
    "density_change_percent",
    "baseline_physical_qubits",
    "chi_opt_physical_qubits",
    "physical_qubit_reduction_percent",
    "baseline_max_chain",
    "chi_opt_max_chain",
    "max_chain_reduction_percent",
]


FAILURE_FIELDS = [
    "run_config_hash",
    "experiment_id",
    "failure_stage",
    "state_width",
    "lane_width",
    "rounds",
    "target_seed",
    "formulation",
    "topology",
    "embedding_seed",
    "error_type",
    "error_message",
]


def load_module(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Could not load module from {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def load_legacy_modules():
    hw_path = LEGACY_DIR / "hardware_aware_keccak_benchmark.py"
    if not hw_path.exists():
        raise FileNotFoundError(
            f"Legacy benchmark not found: {hw_path}\n"
            "Set KECCAK_LEGACY_DIR if the earlier scripts were moved."
        )
    hw_module = load_module(hw_path, "_state_width_iota_hw")
    return hw_module, hw_module.bench, hw_module.embed


hw, bench, embed = load_legacy_modules()


def parse_int_values(spec: str) -> tuple[int, ...]:
    values: list[int] = []
    for part in spec.split(","):
        token = part.strip()
        if not token:
            continue
        if ":" in token:
            fields = [field.strip() for field in token.split(":")]
            if len(fields) not in (2, 3):
                raise ValueError(f"Invalid integer range: {token}")
            start, end = int(fields[0]), int(fields[1])
            step = int(fields[2]) if len(fields) == 3 else 1
            if step <= 0:
                raise ValueError(f"Range step must be positive: {token}")
            values.extend(range(start, end + 1, step))
        else:
            values.append(int(token))
    result = tuple(sorted(dict.fromkeys(values)))
    if not result:
        raise ValueError("Integer list cannot be empty")
    return result


def bits_to_str(bits: Iterable[int]) -> str:
    return "".join(str(int(bit) & 1) for bit in bits)


def atomic_write_csv(path: Path, rows: list[dict[str, Any]], fields: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    with temporary.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({field: row.get(field, "") for field in fields})
    os.replace(temporary, path)


def atomic_write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    with temporary.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, sort_keys=True)
        handle.write("\n")
    os.replace(temporary, path)


def read_csv_rows(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        return []
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def width_log2(lane_width: int) -> int:
    if lane_width < 1 or lane_width & (lane_width - 1):
        raise ValueError(f"Lane width must be a power of two: {lane_width}")
    return lane_width.bit_length() - 1


def full_round_count(lane_width: int) -> int:
    return 12 + 2 * width_log2(lane_width)


def selected_round_indices(
    lane_width: int,
    rounds: int,
    schedule: str,
    first_round_index: int | None,
) -> tuple[int, ...]:
    total = full_round_count(lane_width)
    if rounds < 1 or rounds > total:
        raise ValueError(
            f"rounds={rounds} is invalid for lane width {lane_width}; "
            f"Keccak-f[{25 * lane_width}] has {total} rounds"
        )
    if schedule == "first":
        start = 0
    elif schedule == "last":
        start = total - rounds
    elif schedule == "custom":
        if first_round_index is None:
            raise ValueError("--first-round-index is required for custom schedule")
        start = first_round_index
    else:
        raise ValueError(f"Unknown round schedule: {schedule}")
    indices = tuple(range(start, start + rounds))
    if indices[-1] >= total:
        raise ValueError(
            f"Round indices {indices} exceed the valid range 0..{total - 1}"
        )
    return indices


def round_constant(round_index: int, lane_width: int) -> int:
    if not 0 <= round_index < len(KECCAK_ROUND_CONSTANTS_64):
        raise ValueError(f"Unsupported Keccak round index: {round_index}")
    return KECCAK_ROUND_CONSTANTS_64[round_index] & ((1 << lane_width) - 1)


class IotaAnnotatedBuilder(hw.AnnotatedToyBuilder):
    X_DIM = 5
    Y_DIM = 5
    RHO_OFFSETS = RHO_OFFSETS_5X5

    @classmethod
    def keccak_bit_indices(cls) -> tuple[int, ...]:
        """Map Keccak string-bit order to the builder's internal state order.

        FIPS 202 defines A[x,y,z] = S[w(5y+x)+z].  The inherited builder
        stores its arrays with x varying first, followed by y and then z, so
        the two orders are not identical when w > 1.
        """
        return tuple(
            cls.idx(x, y, z)
            for y in range(cls.Y_DIM)
            for x in range(cls.X_DIM)
            for z in range(cls.W)
        )

    def __init__(
        self,
        *args: Any,
        iota_enabled: bool = True,
        round_schedule: str = "last",
        first_round_index: int | None = None,
        **kwargs: Any,
    ) -> None:
        self.iota_enabled = bool(iota_enabled)
        self.round_schedule = round_schedule
        self.first_round_index = first_round_index
        self.keccak_round_indices: tuple[int, ...] = ()
        self.round_constants: tuple[int, ...] = ()
        self.iota_temp_counter = 0
        self.iota_relation_count = 0
        self._active_round_slot = 0
        self._active_round_constant = 0
        super().__init__(*args, **kwargs)
        self.keccak_round_indices = selected_round_indices(
            self.W,
            self.rounds,
            self.round_schedule,
            self.first_round_index,
        )
        self.round_constants = tuple(
            round_constant(index, self.W) if self.iota_enabled else 0
            for index in self.keccak_round_indices
        )

    def initial_state(self) -> list[bench.StateBit]:
        """Construct the padded input in standard Keccak string-bit order."""
        state: list[bench.StateBit] = [None] * self.STATE_SIZE
        bit_indices = self.keccak_bit_indices()
        for message_index in range(self.message_bits):
            state[bit_indices[message_index]] = self.message_var(message_index)

        padding_start = self.message_bits
        state[bit_indices[padding_start]] = None
        state[bit_indices[padding_start + 1]] = 1
        state[bit_indices[padding_start + 2]] = 1
        state[bit_indices[self.rate_bits - 1]] = 1
        return self.cube_like_state_aliases(state)

    def final_round_output_indices(self) -> tuple[int, ...]:
        """Return only requested digest positions, in Keccak output order."""
        bit_indices = self.keccak_bit_indices()
        if not self.prune_final_nonhash or self.final_hash_bits is None:
            return bit_indices
        return bit_indices[: self.final_hash_bits]

    def ordered_final_state(self) -> list[str]:
        """Expose final-state variables in standard Keccak output order."""
        if len(self.final_state) != self.STATE_SIZE:
            raise RuntimeError(
                "Final state is incomplete; expected "
                f"{self.STATE_SIZE} variables, found {len(self.final_state)}"
            )
        return [
            self.final_state[index]
            for index in self.keccak_bit_indices()
        ]

    def add_chi_bit(
        self,
        chi_input: list[str],
        output_state: list[str],
        x: int,
        y: int,
        z: int,
    ) -> None:
        output_index = self.idx(x, y, z)
        rc_bit = (
            self.iota_enabled
            and x == 0
            and y == 0
            and ((self._active_round_constant >> z) & 1)
        )
        if not rc_bit:
            super().add_chi_bit(chi_input, output_state, x, y, z)
            return

        post_iota = output_state[output_index]
        pre_iota = f"iota_pre_{self._active_round_slot}_{output_index}"
        chi_outputs = list(output_state)
        chi_outputs[output_index] = pre_iota
        super().add_chi_bit(chi_input, chi_outputs, x, y, z)
        with self.qubo_category("round_constant"):
            self.add_xor_zero_constraint([pre_iota, post_iota], constant=1)
        self.iota_temp_counter += 1
        self.iota_relation_count += 1

    def build(self) -> tuple[dict[tuple[str, str], float], dict[str, object]]:
        if not self.iota_enabled:
            qubo, metadata = super().build()
            metadata = dict(metadata)
            metadata.update(
                {
                    "hash_nodes": self.ordered_final_state(),
                    "state_bit_order": STATE_BIT_ORDER,
                    "iota_enabled": False,
                    "round_schedule": self.round_schedule,
                    "first_round_index": self.keccak_round_indices[0],
                    "round_indices": list(self.keccak_round_indices),
                    "round_constants": list(self.round_constants),
                    "iota_temp_variables_created": 0,
                    "iota_relation_count": 0,
                }
            )
            return qubo, metadata

        state: list[bench.StateBit] = self.initial_state()
        for round_slot, constant in enumerate(self.round_constants):
            self._active_round_slot = round_slot
            self._active_round_constant = constant
            theta_state = self.add_theta(state, round_slot)
            chi_input = self.apply_rho_pi(theta_state)
            next_state = self.output_state(round_slot)
            if round_slot == self.rounds - 1:
                self.add_chi_for_indices(
                    chi_input,
                    next_state,
                    self.final_round_output_indices(),
                )
            else:
                self.add_chi(chi_input, next_state)
            state = next_state

        self.final_state = [value for value in state if isinstance(value, str)]
        metadata: dict[str, object] = {
            "case": bench.CASE_LABELS[self.case],
            "case_key": self.case,
            "message_bits": self.message_bits,
            "hash_nodes": self.ordered_final_state(),
            "rounds": self.rounds,
            "rate_bits": self.rate_bits,
            "state_bits": self.STATE_SIZE,
            "state_bit_order": STATE_BIT_ORDER,
            "and_penalty_weight": self.qubo.and_penalty_weight,
            "chi_penalty_weight": self.qubo.chi_penalty_weight,
            "xor_penalty_weight": self.xor_penalty_weight,
            "and_variables_created": self.and_counter,
            "chi_slack_variables_created": self.chi_slack_counter,
            "k_variables_created": self.k_counter,
            "prune_final_nonhash": self.prune_final_nonhash,
            "final_chi_constraints_emitted": len(
                list(self.final_round_output_indices())
            ),
            "iota_enabled": True,
            "round_schedule": self.round_schedule,
            "first_round_index": self.keccak_round_indices[0],
            "round_indices": list(self.keccak_round_indices),
            "round_constants": list(self.round_constants),
            "iota_temp_variables_created": self.iota_temp_counter,
            "iota_relation_count": self.iota_relation_count,
        }
        return dict(self.qubo.coeffs), metadata


def builder_for_lane_width(lane_width: int) -> type[IotaAnnotatedBuilder]:
    width_log2(lane_width)
    return type(
        f"Keccak5x5x{lane_width}IotaBuilder",
        (IotaAnnotatedBuilder,),
        {
            "W": lane_width,
            "STATE_SIZE": 25 * lane_width,
            "__module__": __name__,
        },
    )


def initial_state_bits(
    message: list[int],
    *,
    builder_class: type[IotaAnnotatedBuilder],
    rate_bits: int,
) -> list[int]:
    if len(message) > rate_bits - 3:
        raise ValueError(
            "The inherited single-block padding needs positions m, m+1, and "
            "m+2 inside the rate block"
        )
    state = [0] * builder_class.STATE_SIZE
    bit_indices = builder_class.keccak_bit_indices()
    for index, bit in enumerate(message):
        state[bit_indices[index]] = int(bit) & 1
    state[bit_indices[len(message)]] = 0
    state[bit_indices[len(message) + 1]] = 1
    state[bit_indices[len(message) + 2]] = 1
    state[bit_indices[rate_bits - 1]] = 1
    return state


def apply_keccak_round(
    state: list[int],
    *,
    builder_class: type[IotaAnnotatedBuilder],
    round_index: int,
    iota_enabled: bool,
) -> list[int]:
    x_dim = builder_class.X_DIM
    y_dim = builder_class.Y_DIM
    lane_width = builder_class.W
    state_width = builder_class.STATE_SIZE
    idx = builder_class.idx

    columns = [[0] * lane_width for _ in range(x_dim)]
    for x in range(x_dim):
        for z in range(lane_width):
            value = 0
            for y in range(y_dim):
                value ^= state[idx(x, y, z)]
            columns[x][z] = value

    deltas = [[0] * lane_width for _ in range(x_dim)]
    for x in range(x_dim):
        for z in range(lane_width):
            deltas[x][z] = (
                columns[(x - 1) % x_dim][z]
                ^ columns[(x + 1) % x_dim][(z - 1) % lane_width]
            )

    theta = [0] * state_width
    for x in range(x_dim):
        for y in range(y_dim):
            for z in range(lane_width):
                theta[idx(x, y, z)] = (
                    state[idx(x, y, z)] ^ deltas[x][z]
                )

    routed = [0] * state_width
    for x in range(x_dim):
        for y in range(y_dim):
            offset = builder_class.RHO_OFFSETS[x][y] % lane_width
            destination_x = y
            destination_y = (2 * x + 3 * y) % y_dim
            for z in range(lane_width):
                destination_z = (z + offset) % lane_width
                routed[idx(destination_x, destination_y, destination_z)] = theta[
                    idx(x, y, z)
                ]

    chi = [0] * state_width
    for x in range(x_dim):
        for y in range(y_dim):
            for z in range(lane_width):
                chi[idx(x, y, z)] = routed[idx(x, y, z)] ^ (
                    (routed[idx((x + 1) % x_dim, y, z)] ^ 1)
                    & routed[idx((x + 2) % x_dim, y, z)]
                )

    if iota_enabled:
        constant = round_constant(round_index, lane_width)
        for z in range(lane_width):
            if (constant >> z) & 1:
                chi[idx(0, 0, z)] ^= 1
    return chi


def forward_hash_bits_iota(
    message: list[int],
    *,
    builder_class: type[IotaAnnotatedBuilder],
    hash_bits: int,
    rounds: int,
    rate_bits: int,
    iota_enabled: bool,
    round_schedule: str,
    first_round_index: int | None,
) -> list[int]:
    indices = selected_round_indices(
        builder_class.W,
        rounds,
        round_schedule,
        first_round_index,
    )
    state = initial_state_bits(
        message,
        builder_class=builder_class,
        rate_bits=rate_bits,
    )
    for index in indices:
        state = apply_keccak_round(
            state,
            builder_class=builder_class,
            round_index=index,
            iota_enabled=iota_enabled,
        )
    return [
        state[index]
        for index in builder_class.keccak_bit_indices()[:hash_bits]
    ]


def target_message_for_seed(
    target_seed: int,
    *,
    global_seed: int,
    message_bits: int,
) -> list[int]:
    # The width is intentionally absent so every width receives the same
    # target message for a given target seed.
    rng = random.Random(global_seed + 10_000_019 * target_seed + 131 * message_bits)
    return [rng.randrange(2) for _ in range(message_bits)]


def build_fixed_hash_qubo(
    *,
    builder_class: type[IotaAnnotatedBuilder],
    formulation: str,
    target_hash: list[int],
    message_bits: int,
    hash_bits: int,
    rounds: int,
    rate_bits: int,
    iota_enabled: bool,
    round_schedule: str,
    first_round_index: int | None,
    and_penalty_weight: float,
    chi_penalty_weight: float,
    xor_penalty_weight: float,
    normalize_coefficients: bool,
    prune_final_nonhash: bool,
) -> dict[str, Any]:
    if len(target_hash) != hash_bits:
        raise ValueError(
            "target_hash length must equal hash_bits: "
            f"{len(target_hash)} != {hash_bits}"
        )
    if any(bit not in (0, 1) for bit in target_hash):
        raise ValueError("target_hash must contain only binary values 0 or 1")
    start = time.perf_counter()
    builder = builder_class(
        case=formulation,
        message_bits=message_bits,
        rounds=rounds,
        rate_bits=rate_bits,
        and_penalty_weight=and_penalty_weight,
        chi_penalty_weight=chi_penalty_weight,
        xor_penalty_weight=xor_penalty_weight,
        final_hash_bits=hash_bits,
        prune_final_nonhash=prune_final_nonhash,
        iota_enabled=iota_enabled,
        round_schedule=round_schedule,
        first_round_index=first_round_index,
    )
    full_qubo, metadata = builder.build()
    hash_nodes = list(metadata["hash_nodes"])[:hash_bits]
    if len(hash_nodes) != hash_bits:
        raise RuntimeError(
            f"Expected {hash_bits} post-iota hash nodes, found {len(hash_nodes)}"
        )
    fixed_values = dict(zip(hash_nodes, target_hash))
    reduced, offset = bench.fix_variables(full_qubo, fixed_values)
    divisor = 1.0
    if normalize_coefficients:
        reduced, offset, divisor = bench.normalize_qubo_coefficients(reduced, offset)
    graph = embed.source_graph_stats(reduced)
    coefficients = [abs(float(value)) for value in reduced.values() if value]
    minimum = min(coefficients, default=0.0)
    maximum = max(coefficients, default=0.0)
    degrees = [len(graph["adjacency"][node]) for node in graph["nodes"]]
    return {
        "builder": builder,
        "qubo": reduced,
        "offset": offset,
        "metadata": metadata,
        "fixed_values": fixed_values,
        "graph": graph,
        "build_seconds": time.perf_counter() - start,
        "normalization_divisor": divisor,
        "coefficient_min_nonzero": minimum,
        "coefficient_max_abs": maximum,
        "coefficient_dynamic_range": (
            maximum / minimum if minimum > 0 else math.inf
        ),
        "mean_degree": statistics.mean(degrees) if degrees else 0.0,
        "max_degree": max(degrees, default=0),
    }


def topology_graphs(
    topology_names: tuple[str, ...],
    *,
    pegasus_size: int,
    zephyr_size: int,
) -> dict[
    str,
    tuple[
        list[Any],
        list[tuple[Any, Any]],
        dict[Any, set[Any]],
        set[frozenset[Any]],
    ],
]:
    import dwave_networkx as dnx

    result = {}
    for name in topology_names:
        if name == "pegasus":
            graph = embed.make_dwave_networkx_graph(
                dnx.pegasus_graph, pegasus_size
            )
            label = f"pegasus_m{pegasus_size}"
        elif name == "zephyr":
            graph = embed.make_dwave_networkx_graph(
                dnx.zephyr_graph, zephyr_size
            )
            label = f"zephyr_m{zephyr_size}"
        else:
            raise ValueError(f"Unknown topology: {name}")
        nodes = list(graph.nodes)
        edges = list(graph.edges)
        adjacency = embed.adjacency_from_edges(nodes, edges)
        edge_set = {embed.edge_key(left, right) for left, right in edges}
        result[label] = (nodes, edges, adjacency, edge_set)
    return result


def physical_coupler_count(
    embedding: dict[str, list[Any]],
    source_edges: list[tuple[str, str]],
    target_edge_set: set[frozenset[Any]],
) -> int:
    physical_edges: set[frozenset[Any]] = set()
    for chain in embedding.values():
        for index, left in enumerate(chain):
            for right in chain[index + 1 :]:
                edge = embed.edge_key(left, right)
                if edge in target_edge_set:
                    physical_edges.add(edge)
    for source_left, source_right in source_edges:
        for physical_left in embedding[source_left]:
            for physical_right in embedding[source_right]:
                edge = embed.edge_key(physical_left, physical_right)
                if edge in target_edge_set:
                    physical_edges.add(edge)
    return len(physical_edges)


_EMBEDDING_WORKER_TOPOLOGIES: dict[
    str,
    tuple[
        list[Any],
        list[tuple[Any, Any]],
        dict[Any, set[Any]],
        set[frozenset[Any]],
    ],
] = {}


def resolve_jobs(requested_jobs: int, task_count: int) -> int:
    if task_count <= 1:
        return 1
    if requested_jobs == 0:
        return min(max(1, (os.cpu_count() or 1) // 2), task_count)
    return min(max(1, requested_jobs), task_count)


def initialize_embedding_worker(
    topologies: dict[
        str,
        tuple[
            list[Any],
            list[tuple[Any, Any]],
            dict[Any, set[Any]],
            set[frozenset[Any]],
        ],
    ],
) -> None:
    global _EMBEDDING_WORKER_TOPOLOGIES
    _EMBEDDING_WORKER_TOPOLOGIES = topologies


def embedding_attempt_sort_key(row: dict[str, Any]) -> tuple[str, int]:
    return str(row["topology"]), int(row["embedding_seed"])


def run_embedding_attempt_payload(payload: dict[str, Any]) -> dict[str, Any]:
    topology = str(payload["topology"])
    seed_index = int(payload["embedding_seed"])
    (
        target_nodes,
        target_edges,
        target_adjacency,
        target_edge_set,
    ) = _EMBEDDING_WORKER_TOPOLOGIES[topology]
    try:
        embedding, metrics, elapsed, error = embed.find_best_embedding(
            payload["source_nodes"],
            payload["source_edges"],
            target_nodes,
            target_edges,
            target_adjacency,
            target_edge_set,
            repeats=1,
            timeout=int(payload["timeout"]),
            seed=int(payload["seed"]),
        )
        result = {
            "topology": topology,
            "embedding_seed": seed_index,
            "embedding_found": embedding is not None and metrics is not None,
            "embedding_seconds": elapsed,
            "embedding_error": error,
        }
        if embedding is not None and metrics is not None:
            result.update(
                {
                    "physical_qubits": metrics["physical_qubits"],
                    "physical_couplers": physical_coupler_count(
                        embedding,
                        payload["source_edges"],
                        target_edge_set,
                    ),
                    "expansion_ratio": metrics["embedding_expansion"],
                    "chain_length_mean": metrics["chain_length_mean"],
                    "chain_length_median": metrics["chain_length_median"],
                    "chain_length_p90": metrics["chain_length_p90"],
                    "chain_length_p95": metrics["chain_length_p95"],
                    "chain_length_max": metrics["chain_length_max"],
                    "nontrivial_chain_fraction": metrics[
                        "nontrivial_chain_fraction"
                    ],
                }
            )
        return result
    except Exception as exc:
        return {
            "topology": topology,
            "embedding_seed": seed_index,
            "embedding_found": False,
            "embedding_seconds": "",
            "embedding_error": f"{type(exc).__name__}: {exc}",
            "worker_error_type": type(exc).__name__,
            "worker_error_message": str(exc),
        }


def run_embedding_attempts(
    payloads: list[dict[str, Any]],
    *,
    topologies: dict[
        str,
        tuple[
            list[Any],
            list[tuple[Any, Any]],
            dict[Any, set[Any]],
            set[frozenset[Any]],
        ],
    ],
    jobs: int,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    if not payloads:
        return [], {
            "worker_count": 0,
            "parallel_fallback": False,
            "parallel_fallback_reason": "",
        }
    worker_count = resolve_jobs(jobs, len(payloads))
    if worker_count == 1:
        initialize_embedding_worker(topologies)
        results = [run_embedding_attempt_payload(item) for item in payloads]
        return sorted(results, key=embedding_attempt_sort_key), {
            "worker_count": 1,
            "parallel_fallback": False,
            "parallel_fallback_reason": "",
        }
    try:
        with concurrent.futures.ProcessPoolExecutor(
            max_workers=worker_count,
            initializer=initialize_embedding_worker,
            initargs=(topologies,),
        ) as executor:
            results = list(executor.map(run_embedding_attempt_payload, payloads))
        return sorted(results, key=embedding_attempt_sort_key), {
            "worker_count": worker_count,
            "parallel_fallback": False,
            "parallel_fallback_reason": "",
        }
    except (PermissionError, OSError, RuntimeError, BrokenProcessPool) as exc:
        reason = f"{type(exc).__name__}: {exc}"
        print(
            "WARNING: parallel embedding failed; falling back to serial "
            f"execution ({reason})",
            file=sys.stderr,
        )
        initialize_embedding_worker(topologies)
        results = [run_embedding_attempt_payload(item) for item in payloads]
        return sorted(results, key=embedding_attempt_sort_key), {
            "worker_count": 1,
            "parallel_fallback": True,
            "parallel_fallback_reason": reason,
        }


def percent_reduction(baseline: Any, optimized: Any) -> float | None:
    if baseline in (None, "", 0) or optimized in (None, ""):
        return None
    return 100.0 * (float(baseline) - float(optimized)) / float(baseline)


def logical_row(
    *,
    run_hash: str,
    lane_width: int,
    rounds: int,
    target_seed: int,
    target_message: list[int],
    target_hash: list[int],
    formulation: str,
    args: argparse.Namespace,
    build: dict[str, Any] | None,
    error: str,
) -> dict[str, Any]:
    indices = selected_round_indices(
        lane_width, rounds, args.round_schedule, args.first_round_index
    )
    constants = [
        round_constant(index, lane_width) if args.iota else 0 for index in indices
    ]
    base = {
        "run_config_hash": run_hash,
        "experiment_id": EXPERIMENT_ID,
        "state_width": 25 * lane_width,
        "lane_width": lane_width,
        "model_label": f"5x5x{lane_width}",
        "rounds": rounds,
        "round_schedule": args.round_schedule,
        "first_round_index": indices[0],
        "round_indices": ",".join(map(str, indices)),
        "round_constants_hex": ",".join(
            f"0x{value:0{max(1, math.ceil(lane_width / 4))}x}"
            for value in constants
        ),
        "iota_enabled": args.iota,
        "padding_mode": "legacy_single_block_011_final1",
        "rate_bits": args.rate_bits,
        "message_bits": args.message_bits,
        "hash_bits": args.hash_bits,
        "target_seed": target_seed,
        "target_message": bits_to_str(target_message),
        "target_hash": bits_to_str(target_hash),
        "formulation": formulation,
        "embedding_requested": lane_width not in set(
            parse_int_values(args.build_only_widths)
        )
        if args.build_only_widths
        else True,
        "build_only": lane_width in set(parse_int_values(args.build_only_widths))
        if args.build_only_widths
        else False,
        "build_succeeded": build is not None,
        "build_error": error,
    }
    if build is None:
        return base
    metadata = build["metadata"]
    graph = build["graph"]
    base.update(
        {
            "build_seconds": build["build_seconds"],
            "logical_variables": graph["logical_variables"],
            "logical_couplers": graph["logical_couplers"],
            "logical_density": graph["source_edge_density"],
            "mean_degree": build["mean_degree"],
            "max_degree": build["max_degree"],
            "qubo_terms": graph["qubo_terms"],
            "and_variables": metadata["and_variables_created"],
            "chi_slack_variables": metadata["chi_slack_variables_created"],
            "xor_slack_variables": metadata["k_variables_created"],
            "iota_temp_variables": metadata["iota_temp_variables_created"],
            "iota_relation_count": metadata["iota_relation_count"],
            "formulation_constraint_total": len(build["builder"].constraints),
            "coefficient_min_nonzero": build["coefficient_min_nonzero"],
            "coefficient_max_abs": build["coefficient_max_abs"],
            "coefficient_dynamic_range": build["coefficient_dynamic_range"],
            "normalization_divisor": build["normalization_divisor"],
            "fixed_hash_nodes": len(build["fixed_values"]),
        }
    )
    return base


def mark_selected_embeddings(rows: list[dict[str, Any]]) -> None:
    groups: dict[tuple[str, ...], list[dict[str, Any]]] = {}
    for row in rows:
        row["selected_embedding"] = False
        if not boolish(row.get("embedding_found")):
            continue
        key = (
            str(row["run_config_hash"]),
            str(row["state_width"]),
            str(row["rounds"]),
            str(row["target_seed"]),
            str(row["formulation"]),
            str(row["topology"]),
        )
        groups.setdefault(key, []).append(row)
    for group in groups.values():
        selected = min(
            group,
            key=lambda row: (
                float(row["physical_qubits"]),
                float(row["chain_length_max"]),
                float(row["chain_length_mean"]),
                int(row["embedding_seed"]),
            ),
        )
        selected["selected_embedding"] = True


def boolish(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    return str(value).strip().lower() in {"1", "true", "yes"}


def target_summaries(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    groups: dict[tuple[str, ...], list[dict[str, Any]]] = {}
    for row in rows:
        key = (
            str(row["run_config_hash"]),
            str(row["state_width"]),
            str(row["rounds"]),
            str(row["target_seed"]),
            str(row["formulation"]),
            str(row["topology"]),
        )
        groups.setdefault(key, []).append(row)
    output = []
    for group in groups.values():
        first = group[0]
        successful = [row for row in group if boolish(row["embedding_found"])]
        selected = next(
            (row for row in successful if boolish(row["selected_embedding"])),
            None,
        )
        row = {
            field: first.get(field, "")
            for field in TARGET_SUMMARY_FIELDS
            if field in first
        }
        row.update(
            {
                "attempted_embedding_seeds": len(group),
                "successful_embedding_seeds": len(successful),
                "embedding_success_rate": len(successful) / len(group),
                "target_has_any_embedding": bool(successful),
                "selected_embedding_seed": (
                    selected["embedding_seed"] if selected else ""
                ),
                "selected_physical_qubits": (
                    selected["physical_qubits"] if selected else ""
                ),
                "selected_physical_couplers": (
                    selected["physical_couplers"] if selected else ""
                ),
                "selected_expansion_ratio": (
                    selected["expansion_ratio"] if selected else ""
                ),
                "selected_chain_length_mean": (
                    selected["chain_length_mean"] if selected else ""
                ),
                "selected_chain_length_max": (
                    selected["chain_length_max"] if selected else ""
                ),
                "selected_embedding_seconds": (
                    selected["embedding_seconds"] if selected else ""
                ),
            }
        )
        output.append(row)
    return sorted(
        output,
        key=lambda row: (
            int(row["state_width"]),
            int(row["target_seed"]),
            str(row["formulation"]),
            str(row["topology"]),
        ),
    )


def paired_rows(
    logical_rows: list[dict[str, Any]],
    summaries: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    output: list[dict[str, Any]] = []
    logical_index = {
        (
            str(row["run_config_hash"]),
            str(row["state_width"]),
            str(row["rounds"]),
            str(row["target_seed"]),
            str(row["formulation"]),
        ): row
        for row in logical_rows
        if boolish(row.get("build_succeeded"))
    }
    logical_conditions = sorted(
        {
            key[:4]
            for key in logical_index
        },
        key=lambda key: (int(key[1]), int(key[2]), int(key[3])),
    )
    for condition in logical_conditions:
        baseline = logical_index.get((*condition, "baseline"))
        chi = logical_index.get((*condition, "chi_opt"))
        if baseline is None and chi is None:
            continue
        row = {
            "run_config_hash": condition[0],
            "experiment_id": EXPERIMENT_ID,
            "row_type": "logical",
            "state_width": condition[1],
            "lane_width": int(condition[1]) // 25,
            "rounds": condition[2],
            "target_seed": condition[3],
            "topology": "",
            "baseline_available": baseline is not None,
            "chi_opt_available": chi is not None,
            "paired_embeddable": "",
            "capacity_extension": "",
        }
        if baseline and chi:
            for metric in (
                "logical_variables",
                "logical_couplers",
                "logical_density",
            ):
                row[f"baseline_{metric}"] = baseline[metric]
                row[f"chi_opt_{metric}"] = chi[metric]
            row["logical_variable_reduction_percent"] = percent_reduction(
                baseline["logical_variables"], chi["logical_variables"]
            )
            row["logical_coupler_reduction_percent"] = percent_reduction(
                baseline["logical_couplers"], chi["logical_couplers"]
            )
            row["density_change_percent"] = (
                100.0
                * (
                    float(chi["logical_density"])
                    - float(baseline["logical_density"])
                )
                / float(baseline["logical_density"])
            )
        output.append(row)

    summary_index = {
        (
            str(row["run_config_hash"]),
            str(row["state_width"]),
            str(row["rounds"]),
            str(row["target_seed"]),
            str(row["topology"]),
            str(row["formulation"]),
        ): row
        for row in summaries
    }
    conditions = sorted(
        {key[:5] for key in summary_index},
        key=lambda key: (int(key[1]), int(key[2]), int(key[3]), key[4]),
    )
    for condition in conditions:
        baseline = summary_index.get((*condition, "baseline"))
        chi = summary_index.get((*condition, "chi_opt"))
        baseline_success = bool(
            baseline and boolish(baseline["target_has_any_embedding"])
        )
        chi_success = bool(chi and boolish(chi["target_has_any_embedding"]))
        row = {
            "run_config_hash": condition[0],
            "experiment_id": EXPERIMENT_ID,
            "row_type": "embedding",
            "state_width": condition[1],
            "lane_width": int(condition[1]) // 25,
            "rounds": condition[2],
            "target_seed": condition[3],
            "topology": condition[4],
            "baseline_available": baseline_success,
            "chi_opt_available": chi_success,
            "paired_embeddable": baseline_success and chi_success,
            "capacity_extension": chi_success and not baseline_success,
        }
        if baseline_success and chi_success and baseline and chi:
            row.update(
                {
                    "baseline_physical_qubits": baseline[
                        "selected_physical_qubits"
                    ],
                    "chi_opt_physical_qubits": chi[
                        "selected_physical_qubits"
                    ],
                    "physical_qubit_reduction_percent": percent_reduction(
                        baseline["selected_physical_qubits"],
                        chi["selected_physical_qubits"],
                    ),
                    "baseline_max_chain": baseline[
                        "selected_chain_length_max"
                    ],
                    "chi_opt_max_chain": chi["selected_chain_length_max"],
                    "max_chain_reduction_percent": percent_reduction(
                        baseline["selected_chain_length_max"],
                        chi["selected_chain_length_max"],
                    ),
                }
            )
        output.append(row)
    return output


def dedupe(
    rows: list[dict[str, Any]],
    key_fields: tuple[str, ...],
) -> list[dict[str, Any]]:
    result: dict[tuple[str, ...], dict[str, Any]] = {}
    for row in rows:
        key = tuple(str(row.get(field, "")) for field in key_fields)
        result[key] = row
    return list(result.values())


def config_hash(args: argparse.Namespace) -> str:
    ignored = {
        "out_dir",
        "overwrite",
        "resume",
        "stop_after_formulations",
        "self_test",
    }
    payload = {
        key: value
        for key, value in sorted(vars(args).items())
        if key not in ignored
    }
    payload["legacy_dir"] = str(LEGACY_DIR.resolve())
    payload["state_bit_order"] = STATE_BIT_ORDER
    encoded = json.dumps(payload, sort_keys=True, default=str).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()[:16]


def output_paths(out_dir: Path) -> dict[str, Path]:
    return {
        "logical": out_dir / "state_width_iota_logical_metrics.csv",
        "embedding": out_dir / "state_width_iota_embedding_metrics.csv",
        "target_summary": out_dir / "state_width_iota_embedding_target_summary.csv",
        "paired": out_dir / "state_width_iota_paired.csv",
        "failures": out_dir / "state_width_iota_failures.csv",
        "config": out_dir / "state_width_iota_config.json",
        "report": out_dir / "state_width_iota_report.json",
    }


def validate_args(args: argparse.Namespace) -> None:
    widths = parse_int_values(args.lane_widths)
    rounds_values = parse_int_values(args.rounds)
    build_only = set(parse_int_values(args.build_only_widths)) if args.build_only_widths else set()
    for width in widths:
        width_log2(width)
        if width not in {1, 2, 4, 8, 16, 32, 64}:
            raise ValueError(
                "Keccak lane width must be one of 1,2,4,8,16,32,64"
            )
        for rounds in rounds_values:
            selected_round_indices(
                width,
                rounds,
                args.round_schedule,
                args.first_round_index,
            )
    for width in build_only:
        width_log2(width)
        if width not in {1, 2, 4, 8, 16, 32, 64}:
            raise ValueError(
                "Build-only lane width must be one of 1,2,4,8,16,32,64"
            )
    smallest_state = 25 * min(widths)
    if not 1 <= args.rate_bits <= smallest_state:
        raise ValueError(
            f"--rate-bits must fit the smallest state (1..{smallest_state})"
        )
    if args.message_bits < 0:
        raise ValueError("--message-bits must be nonnegative")
    if args.message_bits > args.rate_bits - 3:
        raise ValueError("--message-bits exceeds the inherited padding limit")
    if not 1 <= args.hash_bits <= smallest_state:
        raise ValueError("--hash-bits must fit the smallest state")
    if args.embedding_seeds < 1:
        raise ValueError("--embedding-seeds must be positive")
    if args.embedding_timeout < 1:
        raise ValueError("--embedding-timeout must be positive")
    if args.jobs < 0:
        raise ValueError("--jobs must be nonnegative; use 0 for auto half-core")
    if args.checkpoint_every < 1:
        raise ValueError("--checkpoint-every must be positive")
    if args.round_schedule != "custom" and args.first_round_index is not None:
        raise ValueError(
            "--first-round-index is only valid with --round-schedule custom"
        )
    if EXPECTED_INTERPRETER and Path(sys.executable) != Path(EXPECTED_INTERPRETER):
        print(
            f"WARNING: running with {sys.executable}; expected "
            f"{EXPECTED_INTERPRETER}",
            file=sys.stderr,
        )


def self_test(args: argparse.Namespace) -> None:
    builder_class = builder_for_lane_width(4)
    zero = [0] * builder_class.STATE_SIZE
    first = apply_keccak_round(
        zero,
        builder_class=builder_class,
        round_index=0,
        iota_enabled=True,
    )
    expected = [0] * builder_class.STATE_SIZE
    expected[builder_class.idx(0, 0, 0)] = 1
    if first != expected:
        raise AssertionError("Zero-state one-round iota test failed")

    # Keccak-f[1600] permutation of the all-zero state. These are the first
    # five lanes of the standard known-answer result in x-major lane order.
    builder_1600 = builder_for_lane_width(64)
    state_1600 = [0] * builder_1600.STATE_SIZE
    for round_index in range(24):
        state_1600 = apply_keccak_round(
            state_1600,
            builder_class=builder_1600,
            round_index=round_index,
            iota_enabled=True,
        )
    observed_lanes = [
        sum(
            (state_1600[builder_1600.idx(x, 0, z)] & 1) << z
            for z in range(64)
        )
        for x in range(5)
    ]
    expected_lanes = [
        0xF1258F7940E1DDE7,
        0x84D5CCF933C0478A,
        0xD598261EA65AA9EE,
        0xBD1547306F80494D,
        0x8B284E056253D057,
    ]
    if observed_lanes != expected_lanes:
        raise AssertionError(
            "Keccak-f[1600] zero-state known-answer test failed"
        )

    empty_sha3 = forward_hash_bits_iota(
        [],
        builder_class=builder_1600,
        hash_bits=256,
        rounds=24,
        rate_bits=1088,
        iota_enabled=True,
        round_schedule="last",
        first_round_index=None,
    )
    expected_empty_sha3 = [
        (byte >> bit_index) & 1
        for byte in hashlib.sha3_256(b"").digest()
        for bit_index in range(8)
    ]
    if empty_sha3 != expected_empty_sha3:
        raise AssertionError(
            "Empty-message SHA3-256 known-answer test failed"
        )

    expected_first_eight = tuple(
        builder_class.idx(x, 0, z)
        for x in range(2)
        for z in range(4)
    )
    if builder_class.keccak_bit_indices()[:8] != expected_first_eight:
        raise AssertionError("Keccak lane-order mapping test failed")

    rng = random.Random(20260723)
    message = [rng.randrange(2) for _ in range(8)]
    target = forward_hash_bits_iota(
        message,
        builder_class=builder_class,
        hash_bits=8,
        rounds=1,
        rate_bits=68,
        iota_enabled=True,
        round_schedule="last",
        first_round_index=None,
    )
    builds = []
    for formulation in FORMULATIONS:
        builds.append(
            build_fixed_hash_qubo(
                builder_class=builder_class,
                formulation=formulation,
                target_hash=target,
                message_bits=8,
                hash_bits=8,
                rounds=1,
                rate_bits=68,
                iota_enabled=True,
                round_schedule="last",
                first_round_index=None,
                and_penalty_weight=args.and_penalty_weight,
                chi_penalty_weight=args.chi_penalty_weight,
                xor_penalty_weight=args.xor_penalty_weight,
                normalize_coefficients=True,
                prune_final_nonhash=True,
            )
        )
    for build in builds:
        if not build["metadata"]["iota_enabled"]:
            raise AssertionError("Builder did not record iota")
        if build["metadata"]["iota_relation_count"] < 1:
            raise AssertionError("Builder emitted no iota relation")
        if len(build["fixed_values"]) != 8:
            raise AssertionError("Post-iota target fixing is incomplete")
    print(
        "Self-test passed: Keccak-f[1600] and SHA3-256 KATs, "
        "iota forward model, standard lane ordering, and QUBO metadata"
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Controlled 5x5 Keccak state-width QUBO and embedding scaling "
            "with iota included in both the QUBO and target hash."
        )
    )
    parser.add_argument("--out-dir", default=str(DEFAULT_OUT_DIR))
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--checkpoint-every", type=int, default=1)
    parser.add_argument("--stop-after-formulations", type=int, default=0)
    parser.add_argument("--self-test", action="store_true")
    parser.add_argument(
        "--lane-widths",
        default="2,4,8,16,32",
        help="Keccak lane widths; state width is 25 times this value",
    )
    parser.add_argument(
        "--build-only-widths",
        default="16,32",
        help="requested lane widths for which minor embedding is skipped",
    )
    parser.add_argument(
        "--rounds",
        default="1:4",
        help="comma list or inclusive range of round counts, e.g. 1:4",
    )
    parser.add_argument(
        "--round-schedule",
        choices=["first", "last", "custom"],
        default="first",
    )
    parser.add_argument("--first-round-index", type=int, default=None)
    parser.add_argument(
        "--iota",
        dest="iota",
        action="store_true",
        default=True,
    )
    parser.add_argument("--no-iota", dest="iota", action="store_false")
    parser.add_argument(
        "--rate-bits",
        type=int,
        default=40,
        help="fixed rate shared by every lane width in the controlled sweep",
    )
    parser.add_argument("--message-bits", type=int, default=32)
    parser.add_argument("--hash-bits", type=int, default=8)
    parser.add_argument("--target-seeds", default="0:9")
    parser.add_argument(
        "--formulations",
        nargs="+",
        choices=list(FORMULATIONS),
        default=list(FORMULATIONS),
    )
    parser.add_argument(
        "--topologies",
        nargs="+",
        choices=["pegasus", "zephyr"],
        default=["pegasus", "zephyr"],
    )
    parser.add_argument("--pegasus-size", type=int, default=16)
    parser.add_argument("--zephyr-size", type=int, default=16)
    parser.add_argument("--embedding-seeds", type=int, default=20)
    parser.add_argument("--embedding-timeout", type=int, default=60)
    parser.add_argument(
        "--jobs",
        type=int,
        default=1,
        help=(
            "parallel embedding worker processes; 0 uses about half of "
            "available CPU cores, 1 disables multiprocessing"
        ),
    )
    parser.add_argument("--seed", type=int, default=20260719)
    parser.add_argument("--and-penalty-weight", type=float, default=6)
    parser.add_argument("--chi-penalty-weight", type=float, default=1)
    parser.add_argument("--xor-penalty-weight", type=float, default=1)
    parser.add_argument(
        "--normalize-coefficients",
        dest="normalize_coefficients",
        action="store_true",
        default=True,
    )
    parser.add_argument(
        "--no-normalize-coefficients",
        dest="normalize_coefficients",
        action="store_false",
    )
    parser.add_argument(
        "--prune-final-nonhash",
        dest="prune_final_nonhash",
        action="store_true",
        default=True,
    )
    parser.add_argument(
        "--no-prune-final-nonhash",
        dest="prune_final_nonhash",
        action="store_false",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    validate_args(args)
    if args.self_test:
        self_test(args)
        return

    widths = parse_int_values(args.lane_widths)
    rounds_values = parse_int_values(args.rounds)
    build_only = (
        set(parse_int_values(args.build_only_widths))
        if args.build_only_widths
        else set()
    )
    build_only &= set(widths)
    target_seeds = parse_int_values(args.target_seeds)
    run_hash = config_hash(args)
    out_dir = Path(args.out_dir).expanduser().resolve()
    paths = output_paths(out_dir)

    if out_dir.exists() and args.overwrite and not args.resume:
        for path in paths.values():
            if path.exists():
                path.unlink()
    out_dir.mkdir(parents=True, exist_ok=True)

    existing_config = None
    if paths["config"].exists():
        existing_config = json.loads(paths["config"].read_text(encoding="utf-8"))
    if args.resume:
        if existing_config and existing_config.get("run_config_hash") != run_hash:
            raise RuntimeError(
                "Resume configuration hash mismatch: "
                f"existing={existing_config.get('run_config_hash')} current={run_hash}"
            )
    elif any(path.exists() for path in paths.values()) and not args.overwrite:
        raise FileExistsError(
            f"Output already exists in {out_dir}; use --resume or --overwrite"
        )

    logical_rows: list[dict[str, Any]] = read_csv_rows(paths["logical"])
    embedding_rows: list[dict[str, Any]] = read_csv_rows(paths["embedding"])
    failure_rows: list[dict[str, Any]] = read_csv_rows(paths["failures"])

    logical_key_fields = (
        "run_config_hash",
        "state_width",
        "rounds",
        "target_seed",
        "formulation",
    )
    embedding_key_fields = (
        "run_config_hash",
        "state_width",
        "rounds",
        "target_seed",
        "formulation",
        "topology",
        "embedding_seed",
    )
    logical_keys = {
        tuple(str(row.get(field, "")) for field in logical_key_fields)
        for row in logical_rows
    }
    embedding_keys = {
        tuple(str(row.get(field, "")) for field in embedding_key_fields)
        for row in embedding_rows
    }

    topologies = (
        topology_graphs(
            tuple(args.topologies),
            pegasus_size=args.pegasus_size,
            zephyr_size=args.zephyr_size,
        )
        if set(widths) - build_only
        else {}
    )

    config_payload = {
        "run_config_hash": run_hash,
        "experiment_id": EXPERIMENT_ID,
        "python_executable": sys.executable,
        "legacy_dir": str(LEGACY_DIR.resolve()),
        "arguments": vars(args),
        "controlled_variables": {
            "state_bit_order": STATE_BIT_ORDER,
            "rate_bits": args.rate_bits,
            "message_bits": args.message_bits,
            "hash_bits": args.hash_bits,
            "rounds": list(rounds_values),
            "round_schedule": args.round_schedule,
            "iota_enabled": args.iota,
            "padding_mode": "legacy_single_block_011_final1",
        },
        "execution_policy": {
            "build_mode": "serial_memory_bounded",
            "embedding_mode": (
                "serial" if args.jobs == 1 else "parallel_processes"
            ),
            "requested_jobs": args.jobs,
            "effective_embedding_workers": resolve_jobs(
                args.jobs,
                max(1, len(topologies) * args.embedding_seeds),
            ),
            "build_only_lane_widths": sorted(build_only),
        },
    }
    atomic_write_json(paths["config"], config_payload)

    total_formulations = (
        len(widths)
        * len(rounds_values)
        * len(target_seeds)
        * len(args.formulations)
    )
    completed = 0
    checkpoint_counter = 0
    start_time = time.perf_counter()
    parallel_fallback_count = 0
    maximum_worker_count = 0

    print(
        "Embedding workers: "
        f"requested={args.jobs}, effective per formulation up to "
        f"{resolve_jobs(args.jobs, max(1, len(topologies) * args.embedding_seeds))}"
    )
    print(
        "Build policy: serial for bounded memory; build-only lane widths "
        f"{sorted(build_only)}"
    )
    print(f"Round counts: {list(rounds_values)}")

    for target_seed in target_seeds:
        target_message = target_message_for_seed(
            target_seed,
            global_seed=args.seed,
            message_bits=args.message_bits,
        )
        for lane_width, rounds in (
            (lane_width, rounds)
            for lane_width in widths
            for rounds in rounds_values
        ):
            builder_class = builder_for_lane_width(lane_width)
            target_hash = forward_hash_bits_iota(
                target_message,
                builder_class=builder_class,
                hash_bits=args.hash_bits,
                rounds=rounds,
                rate_bits=args.rate_bits,
                iota_enabled=args.iota,
                round_schedule=args.round_schedule,
                first_round_index=args.first_round_index,
            )
            for formulation in args.formulations:
                completed += 1
                logical_key = (
                    run_hash,
                    str(25 * lane_width),
                    str(rounds),
                    str(target_seed),
                    formulation,
                )
                expected_embedding_keys = {
                    (
                        run_hash,
                        str(25 * lane_width),
                        str(rounds),
                        str(target_seed),
                        formulation,
                        topology,
                        str(seed_index),
                    )
                    for topology in topologies
                    for seed_index in range(args.embedding_seeds)
                }
                if (
                    logical_key in logical_keys
                    and (
                        lane_width in build_only
                        or expected_embedding_keys <= embedding_keys
                    )
                ):
                    continue

                print(
                    f"[{completed:03d}/{total_formulations:03d}] "
                    f"5x5x{lane_width} r={rounds} "
                    f"seed={target_seed} {formulation}"
                )
                build = None
                build_error = ""
                try:
                    build = build_fixed_hash_qubo(
                        builder_class=builder_class,
                        formulation=formulation,
                        target_hash=target_hash,
                        message_bits=args.message_bits,
                        hash_bits=args.hash_bits,
                        rounds=rounds,
                        rate_bits=args.rate_bits,
                        iota_enabled=args.iota,
                        round_schedule=args.round_schedule,
                        first_round_index=args.first_round_index,
                        and_penalty_weight=args.and_penalty_weight,
                        chi_penalty_weight=args.chi_penalty_weight,
                        xor_penalty_weight=args.xor_penalty_weight,
                        normalize_coefficients=args.normalize_coefficients,
                        prune_final_nonhash=args.prune_final_nonhash,
                    )
                except Exception as exc:
                    build_error = f"{type(exc).__name__}: {exc}"
                    failure_rows.append(
                        {
                            "run_config_hash": run_hash,
                            "experiment_id": EXPERIMENT_ID,
                            "failure_stage": "build",
                            "state_width": 25 * lane_width,
                            "lane_width": lane_width,
                            "rounds": rounds,
                            "target_seed": target_seed,
                            "formulation": formulation,
                            "topology": "",
                            "embedding_seed": "",
                            "error_type": type(exc).__name__,
                            "error_message": (
                                f"{exc}\n{traceback.format_exc(limit=8)}"
                            ),
                        }
                    )

                if logical_key not in logical_keys:
                    logical_rows.append(
                        logical_row(
                            run_hash=run_hash,
                            lane_width=lane_width,
                            rounds=rounds,
                            target_seed=target_seed,
                            target_message=target_message,
                            target_hash=target_hash,
                            formulation=formulation,
                            args=args,
                            build=build,
                            error=build_error,
                        )
                    )
                    logical_keys.add(logical_key)

                if build is not None and lane_width not in build_only:
                    graph = build["graph"]
                    payloads: list[dict[str, Any]] = []
                    pending_keys: dict[tuple[str, int], tuple[str, ...]] = {}
                    for topology in topologies:
                        for seed_index in range(args.embedding_seeds):
                            embedding_key = (
                                run_hash,
                                str(25 * lane_width),
                                str(rounds),
                                str(target_seed),
                                formulation,
                                topology,
                                str(seed_index),
                            )
                            if embedding_key in embedding_keys:
                                continue
                            seed = (
                                args.seed
                                + 4_000_037 * target_seed
                                + 17_171 * (25 * lane_width)
                                + 100_003 * list(topologies).index(topology)
                                + seed_index
                            )
                            payloads.append(
                                {
                                    "topology": topology,
                                    "embedding_seed": seed_index,
                                    "seed": seed,
                                    "timeout": args.embedding_timeout,
                                    "source_nodes": graph["nodes"],
                                    "source_edges": graph["edges"],
                                }
                            )
                            pending_keys[(topology, seed_index)] = embedding_key

                    attempt_rows, parallel_info = run_embedding_attempts(
                        payloads,
                        topologies=topologies,
                        jobs=args.jobs,
                    )
                    maximum_worker_count = max(
                        maximum_worker_count,
                        int(parallel_info["worker_count"]),
                    )
                    if parallel_info["parallel_fallback"]:
                        parallel_fallback_count += 1

                    for attempt in attempt_rows:
                        topology = str(attempt["topology"])
                        seed_index = int(attempt["embedding_seed"])
                        embedding_key = pending_keys[(topology, seed_index)]
                        if attempt.get("worker_error_type"):
                            failure_rows.append(
                                {
                                    "run_config_hash": run_hash,
                                    "experiment_id": EXPERIMENT_ID,
                                    "failure_stage": "embedding",
                                    "state_width": 25 * lane_width,
                                    "lane_width": lane_width,
                                    "rounds": rounds,
                                    "target_seed": target_seed,
                                    "formulation": formulation,
                                    "topology": topology,
                                    "embedding_seed": seed_index,
                                    "error_type": attempt[
                                        "worker_error_type"
                                    ],
                                    "error_message": attempt[
                                        "worker_error_message"
                                    ],
                                }
                            )

                        row = {
                            "run_config_hash": run_hash,
                            "experiment_id": EXPERIMENT_ID,
                            "state_width": 25 * lane_width,
                            "lane_width": lane_width,
                            "model_label": f"5x5x{lane_width}",
                            "rounds": rounds,
                            "round_schedule": args.round_schedule,
                            "first_round_index": selected_round_indices(
                                lane_width,
                                rounds,
                                args.round_schedule,
                                args.first_round_index,
                            )[0],
                            "iota_enabled": args.iota,
                            "rate_bits": args.rate_bits,
                            "message_bits": args.message_bits,
                            "hash_bits": args.hash_bits,
                            "target_seed": target_seed,
                            "target_message": bits_to_str(target_message),
                            "target_hash": bits_to_str(target_hash),
                            "formulation": formulation,
                            "topology": topology,
                            "embedding_seed": seed_index,
                            "embedding_found": attempt["embedding_found"],
                            "selected_embedding": False,
                            "embedding_seconds": attempt[
                                "embedding_seconds"
                            ],
                            "logical_variables": graph["logical_variables"],
                            "logical_couplers": graph["logical_couplers"],
                            "embedding_error": attempt["embedding_error"],
                        }
                        for metric in (
                            "physical_qubits",
                            "physical_couplers",
                            "expansion_ratio",
                            "chain_length_mean",
                            "chain_length_median",
                            "chain_length_p90",
                            "chain_length_p95",
                            "chain_length_max",
                            "nontrivial_chain_fraction",
                        ):
                            if metric in attempt:
                                row[metric] = attempt[metric]
                        embedding_rows.append(row)
                        embedding_keys.add(embedding_key)

                logical_rows = dedupe(logical_rows, logical_key_fields)
                embedding_rows = dedupe(embedding_rows, embedding_key_fields)
                failure_rows = dedupe(
                    failure_rows,
                    (
                        "run_config_hash",
                        "failure_stage",
                        "state_width",
                        "rounds",
                        "target_seed",
                        "formulation",
                        "topology",
                        "embedding_seed",
                        "error_type",
                    ),
                )
                mark_selected_embeddings(embedding_rows)
                checkpoint_counter += 1
                if checkpoint_counter >= args.checkpoint_every:
                    checkpoint_counter = 0
                    atomic_write_csv(paths["logical"], logical_rows, LOGICAL_FIELDS)
                    atomic_write_csv(
                        paths["embedding"], embedding_rows, EMBEDDING_FIELDS
                    )
                    atomic_write_csv(
                        paths["failures"], failure_rows, FAILURE_FIELDS
                    )
                    summaries = target_summaries(embedding_rows)
                    atomic_write_csv(
                        paths["target_summary"],
                        summaries,
                        TARGET_SUMMARY_FIELDS,
                    )
                    atomic_write_csv(
                        paths["paired"],
                        paired_rows(logical_rows, summaries),
                        PAIRED_FIELDS,
                    )
                if (
                    args.stop_after_formulations
                    and completed >= args.stop_after_formulations
                ):
                    mark_selected_embeddings(embedding_rows)
                    summaries = target_summaries(embedding_rows)
                    atomic_write_csv(
                        paths["logical"], logical_rows, LOGICAL_FIELDS
                    )
                    atomic_write_csv(
                        paths["embedding"], embedding_rows, EMBEDDING_FIELDS
                    )
                    atomic_write_csv(
                        paths["target_summary"],
                        summaries,
                        TARGET_SUMMARY_FIELDS,
                    )
                    atomic_write_csv(
                        paths["paired"],
                        paired_rows(logical_rows, summaries),
                        PAIRED_FIELDS,
                    )
                    atomic_write_csv(
                        paths["failures"], failure_rows, FAILURE_FIELDS
                    )
                    print("Stopped early at requested formulation count")
                    return

    mark_selected_embeddings(embedding_rows)
    summaries = target_summaries(embedding_rows)
    paired = paired_rows(logical_rows, summaries)
    atomic_write_csv(paths["logical"], logical_rows, LOGICAL_FIELDS)
    atomic_write_csv(paths["embedding"], embedding_rows, EMBEDDING_FIELDS)
    atomic_write_csv(paths["target_summary"], summaries, TARGET_SUMMARY_FIELDS)
    atomic_write_csv(paths["paired"], paired, PAIRED_FIELDS)
    atomic_write_csv(paths["failures"], failure_rows, FAILURE_FIELDS)

    report = {
        "run_config_hash": run_hash,
        "experiment_id": EXPERIMENT_ID,
        "elapsed_seconds": time.perf_counter() - start_time,
        "logical_rows": len(logical_rows),
        "embedding_rows": len(embedding_rows),
        "embedding_success_rows": sum(
            boolish(row["embedding_found"]) for row in embedding_rows
        ),
        "target_summary_rows": len(summaries),
        "paired_rows": len(paired),
        "failure_rows": len(failure_rows),
        "iota_enabled": args.iota,
        "round_counts": list(rounds_values),
        "lane_widths": list(widths),
        "state_widths": [25 * width for width in widths],
        "build_only_lane_widths": sorted(build_only),
        "embedding_lane_widths": sorted(set(widths) - build_only),
        "requested_jobs": args.jobs,
        "maximum_embedding_worker_count": maximum_worker_count,
        "parallel_fallback_count": parallel_fallback_count,
        "build_execution_mode": "serial_memory_bounded",
    }
    atomic_write_json(paths["report"], report)
    print("\nState-width iota experiment complete")
    for key, value in report.items():
        print(f"  {key:28s}: {value}")


if __name__ == "__main__":
    main()
