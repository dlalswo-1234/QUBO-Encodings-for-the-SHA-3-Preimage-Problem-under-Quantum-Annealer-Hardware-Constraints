#!/usr/bin/env python3
"""Keccak QUBO formulation, embedding, and preimage-SA sweep.

The primary experiment scales every boundary parameter by the lane width z:

    state width  b = 25 z
    rate         r = 17 z
    capacity     c =  8 z
    message      m =  4 z
    digest       d =  4 z

For every requested standard Keccak lane width, the logical stage builds all
round counts from one through the full Keccak-f round count.  Four controlled
formulations are compared:

    DB: decomposed theta + baseline chi
    DP: decomposed theta + direct-pattern chi
    PB: pattern theta    + baseline chi
    PP: pattern theta    + direct-pattern chi
    RA: pattern theta in the first instantiated round, decomposed theta later,
        and direct-pattern chi

The hardware stage uses the reference logical build as a cheap node-bound
filter.  Conditions with at least as many reduced-QUBO variables as target
hardware nodes are recorded as ``skipped_node_bound`` without calling the
minor embedder.  Conditions that pass are rebuilt for every requested target,
embedded, and sampled with logical and/or embedded simulated annealing.

This script uses ideal Pegasus/Zephyr working graphs.  It does not submit work
to a QPU.  Independent logical builds and embedding seeds can use separate
process pools.  Every output is checkpointed in CSV form and can be resumed.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import csv
import gc
import hashlib
import json
import os
import random
import sys
import time
from concurrent.futures.process import BrokenProcessPool
from pathlib import Path
from typing import Any, Iterable

import run_state_width_iota_embedding as core
import run_state_width_iota_preimage_sa as sa
import theta_pattern_compare as theta


PROTOCOL_IDS = json.loads(
    (Path(__file__).resolve().parents[2] / "code" / "protocol_ids.json").read_text(encoding="utf-8")
)
BASE_EXPERIMENT_ID = PROTOCOL_IDS["uniform"]
ROUND_AWARE_EXPERIMENT_ID = PROTOCOL_IDS["first_only"]
EXPERIMENT_ID = BASE_EXPERIMENT_ID
STANDARD_LANE_WIDTHS = (1, 2, 4, 8, 16, 32, 64)
FORMULATIONS: dict[str, tuple[str, str]] = {
    "DB": ("decomposed", "baseline"),
    "DP": ("decomposed", "chi_opt"),
    "PB": ("pattern_flat_delta", "baseline"),
    "PP": ("pattern_flat_delta", "chi_opt"),
    "RA": ("round_aware_compact_first", "chi_opt"),
}

LOGICAL_FIELDS = [
    "run_config_hash",
    "experiment_id",
    "lane_width",
    "state_width",
    "rounds",
    "full_rounds",
    "round_schedule",
    "round_indices",
    "rate_bits",
    "capacity_bits",
    "message_bits",
    "hash_bits",
    "target_seed",
    "target_message",
    "target_hash",
    "formulation",
    "theta_formulation",
    "chi_formulation",
    "build_status",
    "build_seconds",
    "logical_variables",
    "logical_couplers",
    "qubo_terms",
    "logical_density",
    "mean_degree",
    "max_degree",
    "coefficient_min_nonzero",
    "coefficient_max_abs",
    "coefficient_dynamic_range",
    "normalization_divisor",
    "and_variables",
    "chi_slack_variables",
    "xor_slack_variables",
    "iota_temp_variables",
    "iota_relation_count",
    "final_chi_constraints_emitted",
    "fixed_hash_nodes",
    "formulation_constraint_total",
    "build_error",
]

EMBEDDING_FIELDS = [
    "run_config_hash",
    "experiment_id",
    "lane_width",
    "state_width",
    "rounds",
    "full_rounds",
    "round_schedule",
    "rate_bits",
    "capacity_bits",
    "message_bits",
    "hash_bits",
    "target_seed",
    "target_message",
    "target_hash",
    "formulation",
    "theta_formulation",
    "chi_formulation",
    "topology",
    "target_hardware_nodes",
    "target_hardware_edges",
    "logical_variables",
    "logical_couplers",
    "node_bound_passed",
    "embedding_status",
    "embedding_seed",
    "minorminer_seed",
    "embedding_found",
    "selected_embedding",
    "embedding_seconds",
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

SA_FIELDS = [
    "run_config_hash",
    "experiment_id",
    "lane_width",
    "state_width",
    "rounds",
    "full_rounds",
    "round_schedule",
    "rate_bits",
    "capacity_bits",
    "message_bits",
    "hash_bits",
    "target_seed",
    "target_message",
    "target_hash",
    "formulation",
    "theta_formulation",
    "chi_formulation",
    "stage",
    "topology",
    "selected_embedding_seed",
    "minorminer_seed",
    "chain_strength_multiplier",
    "actual_chain_strength",
    "reads",
    "sweeps",
    "sampler_seed",
    "sampling_status",
    "sampling_seconds",
    "total_occurrences",
    "hash_valid_probability",
    "qubo_feasible_probability",
    "feasible_preimage_probability",
    "hash_valid_success_any",
    "qubo_feasible_success_any",
    "feasible_preimage_success_any",
    "distinct_hash_valid_messages",
    "distinct_feasible_preimages",
    "minimum_hash_hamming_distance",
    "mean_hash_hamming_distance",
    "minimum_formulation_constraint_violations",
    "mean_formulation_constraint_violations",
    "formulation_constraint_total",
    "best_energy",
    "median_energy",
    "chain_break_fraction_mean",
    "chain_break_fraction_max",
    "zero_chain_break_probability",
    "random_hash_valid_probability",
    "hash_valid_enrichment",
    "sa_wallclock_tts99_feasible_preimage_seconds",
    "sampling_error",
]


def scaled_parameters(lane_width: int) -> dict[str, int]:
    """Return the lane-scaled SHA3-256-like boundary parameters."""
    return {
        "state_width": 25 * lane_width,
        "rate_bits": 17 * lane_width,
        "capacity_bits": 8 * lane_width,
        "message_bits": 4 * lane_width,
        "hash_bits": 4 * lane_width,
    }


def parse_float_values(spec: str) -> tuple[float, ...]:
    values = tuple(float(part.strip()) for part in spec.split(",") if part.strip())
    if not values:
        raise ValueError("Expected at least one floating-point value")
    return values


def parse_round_spec(spec: str, lane_width: int) -> tuple[int, ...]:
    full_rounds = core.full_round_count(lane_width)
    if spec.strip().lower() == "full":
        return tuple(range(1, full_rounds + 1))
    values = core.parse_int_values(spec)
    if any(value < 1 or value > full_rounds for value in values):
        raise ValueError(
            f"Rounds for z={lane_width} must be in 1..{full_rounds}"
        )
    return values



# Immutable seed bytes preserve the archived pseudorandom sequences.
_PROTOCOL_SEED_BYTES = {'keccak_compact_last_only_v1': [84, 69, 84, 67, 95, 107, 101, 99, 99, 97, 107, 95, 99, 111, 109, 112, 97, 99, 116, 95, 108, 97, 115, 116, 95, 111, 110, 108, 121, 95, 118, 49], 'keccak_ideal_Z12_followup_v1': [68, 65, 84, 69, 50, 55, 95, 107, 101, 99, 99, 97, 107, 95, 105, 100, 101, 97, 108, 95, 90, 49, 50, 95, 102, 111, 108, 108, 111, 119, 117, 112, 95, 118, 49], 'keccak_layer_formulation_v1': [68, 65, 84, 69, 50, 55, 95, 107, 101, 99, 99, 97, 107, 95, 108, 97, 121, 101, 114, 95, 102, 111, 114, 109, 117, 108, 97, 116, 105, 111, 110, 95, 118, 49], 'keccak_layer_formulation_v2_round_aware': [68, 65, 84, 69, 50, 55, 95, 107, 101, 99, 99, 97, 107, 95, 108, 97, 121, 101, 114, 95, 102, 111, 114, 109, 117, 108, 97, 116, 105, 111, 110, 95, 118, 50, 95, 114, 111, 117, 110, 100, 95, 97, 119, 97, 114, 101], 'keccak_live_qpu_target_extension_v1': [68, 65, 84, 69, 50, 55, 95, 107, 101, 99, 99, 97, 107, 95, 108, 105, 118, 101, 95, 113, 112, 117, 95, 116, 97, 114, 103, 101, 116, 95, 101, 120, 116, 101, 110, 115, 105, 111, 110, 95, 118, 49], 'keccak_live_qpu_v1': [68, 65, 84, 69, 50, 55, 95, 107, 101, 99, 99, 97, 107, 95, 108, 105, 118, 101, 95, 113, 112, 117, 95, 118, 49], 'keccak_middle_lower_center_v1': [84, 69, 84, 67, 95, 107, 101, 99, 99, 97, 107, 95, 109, 105, 100, 100, 108, 101, 95, 108, 111, 119, 101, 114, 95, 99, 101, 110, 116, 101, 114, 95, 118, 49], 'keccak_qpu_fixed_dp_pp_v1': [68, 65, 84, 69, 50, 55, 95, 107, 101, 99, 99, 97, 107, 95, 113, 112, 117, 95, 102, 105, 120, 101, 100, 95, 100, 112, 95, 112, 112, 95, 118, 49]}

def derive_seed(*parts: Any) -> int:
    parts = tuple(bytes(_PROTOCOL_SEED_BYTES[str(part)]).decode("utf-8") if str(part) in _PROTOCOL_SEED_BYTES else part for part in parts)
    encoded = "|".join(str(part) for part in parts).encode("utf-8")
    value = int.from_bytes(hashlib.sha256(encoded).digest()[:4], "big")
    return max(1, value & 0x7FFFFFFF)


def master_target_message(
    target_seed: int,
    *,
    global_seed: int,
    message_bits: int,
) -> list[int]:
    """Generate nested messages: smaller widths use a prefix of larger ones."""
    maximum_bits = 4 * max(STANDARD_LANE_WIDTHS)
    rng = random.Random(
        global_seed + 10_000_019 * target_seed + 131 * maximum_bits
    )
    master = [rng.randrange(2) for _ in range(maximum_bits)]
    return master[:message_bits]


def target_for_condition(
    *,
    lane_width: int,
    rounds: int,
    target_seed: int,
    global_seed: int,
    round_schedule: str,
) -> tuple[list[int], list[int]]:
    parameters = scaled_parameters(lane_width)
    message = master_target_message(
        target_seed,
        global_seed=global_seed,
        message_bits=parameters["message_bits"],
    )
    target_hash = core.forward_hash_bits_iota(
        message,
        builder_class=core.builder_for_lane_width(lane_width),
        hash_bits=parameters["hash_bits"],
        rounds=rounds,
        rate_bits=parameters["rate_bits"],
        iota_enabled=True,
        round_schedule=round_schedule,
        first_round_index=None,
    )
    return message, target_hash


def build_condition(
    *,
    lane_width: int,
    rounds: int,
    target_seed: int,
    formulation: str,
    args: argparse.Namespace,
) -> tuple[dict[str, Any] | None, list[int], list[int], str]:
    parameters = scaled_parameters(lane_width)
    target_message, target_hash = target_for_condition(
        lane_width=lane_width,
        rounds=rounds,
        target_seed=target_seed,
        global_seed=args.seed,
        round_schedule=args.round_schedule,
    )
    theta_formulation, chi_formulation = FORMULATIONS[formulation]
    try:
        builder_class = theta.builder_for_formulation(
            lane_width,
            theta_formulation,
        )
        build = core.build_fixed_hash_qubo(
            builder_class=builder_class,
            formulation=chi_formulation,
            target_hash=target_hash,
            message_bits=parameters["message_bits"],
            hash_bits=parameters["hash_bits"],
            rounds=rounds,
            rate_bits=parameters["rate_bits"],
            iota_enabled=True,
            round_schedule=args.round_schedule,
            first_round_index=None,
            and_penalty_weight=args.and_penalty_weight,
            chi_penalty_weight=args.chi_penalty_weight,
            xor_penalty_weight=args.xor_penalty_weight,
            normalize_coefficients=args.normalize_coefficients,
            prune_final_nonhash=True,
        )
        return build, target_message, target_hash, ""
    except Exception as exc:
        return (
            None,
            target_message,
            target_hash,
            f"{type(exc).__name__}: {exc}",
        )


def logical_key(row: dict[str, Any]) -> tuple[str, ...]:
    return (
        str(row["run_config_hash"]),
        str(row["lane_width"]),
        str(row["rounds"]),
        str(row["target_seed"]),
        str(row["formulation"]),
    )


def embedding_key(row: dict[str, Any]) -> tuple[str, ...]:
    return (
        str(row["run_config_hash"]),
        str(row["lane_width"]),
        str(row["rounds"]),
        str(row["target_seed"]),
        str(row["formulation"]),
        str(row["topology"]),
        str(row["embedding_seed"]),
    )


def sa_key(row: dict[str, Any]) -> tuple[str, ...]:
    return (
        str(row["run_config_hash"]),
        str(row["lane_width"]),
        str(row["rounds"]),
        str(row["target_seed"]),
        str(row["formulation"]),
        str(row["stage"]),
        str(row["topology"]),
        str(row["chain_strength_multiplier"]),
    )


def dedupe(
    rows: list[dict[str, Any]],
    key_function: Any,
) -> list[dict[str, Any]]:
    keyed: dict[tuple[str, ...], dict[str, Any]] = {}
    for row in rows:
        keyed[key_function(row)] = row
    return list(keyed.values())


def read_csv(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def checkpoint(
    *,
    paths: dict[str, Path],
    logical_rows: list[dict[str, Any]],
    embedding_rows: list[dict[str, Any]],
    sa_rows: list[dict[str, Any]],
) -> None:
    core.atomic_write_csv(
        paths["logical"],
        sorted(
            dedupe(logical_rows, logical_key),
            key=lambda row: (
                int(row["lane_width"]),
                int(row["rounds"]),
                str(row["formulation"]),
            ),
        ),
        LOGICAL_FIELDS,
    )
    core.atomic_write_csv(
        paths["embedding"],
        sorted(
            dedupe(embedding_rows, embedding_key),
            key=lambda row: (
                int(row["lane_width"]),
                int(row["rounds"]),
                int(row["target_seed"]),
                str(row["formulation"]),
                str(row["topology"]),
                -1
                if str(row["embedding_seed"]) == ""
                else int(row["embedding_seed"]),
            ),
        ),
        EMBEDDING_FIELDS,
    )
    core.atomic_write_csv(
        paths["sa"],
        sorted(
            dedupe(sa_rows, sa_key),
            key=lambda row: (
                int(row["lane_width"]),
                int(row["rounds"]),
                int(row["target_seed"]),
                str(row["formulation"]),
                str(row["stage"]),
                str(row["topology"]),
                str(row["chain_strength_multiplier"]),
            ),
        ),
        SA_FIELDS,
    )


def logical_row_from_build(
    *,
    run_hash: str,
    lane_width: int,
    rounds: int,
    target_seed: int,
    formulation: str,
    target_message: list[int],
    target_hash: list[int],
    build: dict[str, Any] | None,
    error: str,
    args: argparse.Namespace,
) -> dict[str, Any]:
    parameters = scaled_parameters(lane_width)
    theta_formulation, chi_formulation = FORMULATIONS[formulation]
    round_indices = core.selected_round_indices(
        lane_width,
        rounds,
        args.round_schedule,
        None,
    )
    row: dict[str, Any] = {
        "run_config_hash": run_hash,
        "experiment_id": EXPERIMENT_ID,
        "lane_width": lane_width,
        "state_width": parameters["state_width"],
        "rounds": rounds,
        "full_rounds": core.full_round_count(lane_width),
        "round_schedule": args.round_schedule,
        "round_indices": ",".join(str(value) for value in round_indices),
        "rate_bits": parameters["rate_bits"],
        "capacity_bits": parameters["capacity_bits"],
        "message_bits": parameters["message_bits"],
        "hash_bits": parameters["hash_bits"],
        "target_seed": target_seed,
        "target_message": core.bits_to_str(target_message),
        "target_hash": core.bits_to_str(target_hash),
        "formulation": formulation,
        "theta_formulation": theta_formulation,
        "chi_formulation": chi_formulation,
        "build_status": "built" if build is not None else "build_failed",
        "build_error": error,
    }
    if build is None:
        return row
    metadata = build["metadata"]
    graph = build["graph"]
    row.update(
        {
            "build_seconds": build["build_seconds"],
            "logical_variables": graph["logical_variables"],
            "logical_couplers": graph["logical_couplers"],
            "qubo_terms": graph["qubo_terms"],
            "logical_density": graph["source_edge_density"],
            "mean_degree": build["mean_degree"],
            "max_degree": build["max_degree"],
            "coefficient_min_nonzero": build["coefficient_min_nonzero"],
            "coefficient_max_abs": build["coefficient_max_abs"],
            "coefficient_dynamic_range": build[
                "coefficient_dynamic_range"
            ],
            "normalization_divisor": build["normalization_divisor"],
            "and_variables": metadata["and_variables_created"],
            "chi_slack_variables": metadata[
                "chi_slack_variables_created"
            ],
            "xor_slack_variables": metadata["k_variables_created"],
            "iota_temp_variables": metadata[
                "iota_temp_variables_created"
            ],
            "iota_relation_count": metadata["iota_relation_count"],
            "final_chi_constraints_emitted": metadata[
                "final_chi_constraints_emitted"
            ],
            "fixed_hash_nodes": len(build["fixed_values"]),
            "formulation_constraint_total": len(
                build["builder"].constraints
            ),
        }
    )
    return row


def resolve_build_jobs(requested_jobs: int, task_count: int) -> int:
    """Resolve a memory-conscious process count for independent QUBO builds."""
    if task_count <= 1:
        return 1
    if requested_jobs == 0:
        # Large z/R builds are memory intensive.  Auto mode still uses
        # multiple cores, but does not launch an unbounded number of copies.
        automatic = max(2, (os.cpu_count() or 1) // 2)
        return min(4, automatic, task_count)
    return min(max(1, requested_jobs), task_count)


def logical_worker_args(args: argparse.Namespace) -> dict[str, Any]:
    """Return only the picklable arguments needed inside a build worker."""
    return {
        "seed": args.seed,
        "round_schedule": args.round_schedule,
        "and_penalty_weight": args.and_penalty_weight,
        "chi_penalty_weight": args.chi_penalty_weight,
        "xor_penalty_weight": args.xor_penalty_weight,
        "normalize_coefficients": args.normalize_coefficients,
    }


def run_logical_build_payload(payload: dict[str, Any]) -> dict[str, Any]:
    """Build one logical condition in a Windows-spawn-safe worker process."""
    worker_args = argparse.Namespace(**payload["worker_args"])
    build, message, target_hash, error = build_condition(
        lane_width=int(payload["lane_width"]),
        rounds=int(payload["rounds"]),
        target_seed=int(payload["target_seed"]),
        formulation=str(payload["formulation"]),
        args=worker_args,
    )
    row = logical_row_from_build(
        run_hash=str(payload["run_hash"]),
        lane_width=int(payload["lane_width"]),
        rounds=int(payload["rounds"]),
        target_seed=int(payload["target_seed"]),
        formulation=str(payload["formulation"]),
        target_message=message,
        target_hash=target_hash,
        build=build,
        error=error,
        args=worker_args,
    )
    build = None
    gc.collect()
    return row


def run_logical_sweep(
    *,
    run_hash: str,
    logical_rows: list[dict[str, Any]],
    embedding_rows: list[dict[str, Any]],
    sa_rows: list[dict[str, Any]],
    paths: dict[str, Path],
    args: argparse.Namespace,
) -> None:
    existing = {logical_key(row) for row in logical_rows}
    payloads: list[dict[str, Any]] = []
    worker_args = logical_worker_args(args)
    for lane_width in core.parse_int_values(args.lane_widths):
        for rounds in parse_round_spec(args.rounds, lane_width):
            for formulation in args.formulations:
                condition_stub = {
                    "run_config_hash": run_hash,
                    "lane_width": lane_width,
                    "rounds": rounds,
                    "target_seed": args.reference_target_seed,
                    "formulation": formulation,
                }
                key = logical_key(condition_stub)
                if key in existing:
                    continue
                payloads.append(
                    {
                        "run_hash": run_hash,
                        "lane_width": lane_width,
                        "rounds": rounds,
                        "target_seed": args.reference_target_seed,
                        "formulation": formulation,
                        "worker_args": worker_args,
                    }
                )

    if args.stop_after_builds > 0:
        payloads = payloads[: args.stop_after_builds]
    if not payloads:
        return

    worker_count = resolve_build_jobs(args.build_jobs, len(payloads))
    print(
        f"[build] {len(payloads)} pending conditions; "
        f"using {worker_count} worker process(es)"
    )
    completed = 0

    def record(row: dict[str, Any]) -> None:
        nonlocal completed
        logical_rows.append(row)
        existing.add(logical_key(row))
        completed += 1
        print(
            "[build done] "
            f"z={row['lane_width']} b={row['state_width']} "
            f"R={row['rounds']}/{row['full_rounds']} "
            f"{row['formulation']} status={row['build_status']} "
            f"({completed}/{len(payloads)})"
        )
        if completed % args.checkpoint_every == 0:
            checkpoint(
                paths=paths,
                logical_rows=logical_rows,
                embedding_rows=embedding_rows,
                sa_rows=sa_rows,
            )

    if worker_count == 1:
        for payload in payloads:
            record(run_logical_build_payload(payload))
        return

    try:
        with concurrent.futures.ProcessPoolExecutor(
            max_workers=worker_count
        ) as executor:
            future_to_payload = {
                executor.submit(run_logical_build_payload, payload): payload
                for payload in payloads
            }
            for future in concurrent.futures.as_completed(future_to_payload):
                payload = future_to_payload[future]
                try:
                    row = future.result()
                except Exception as exc:
                    print(
                        "WARNING: a parallel build worker failed; retrying "
                        "that condition serially "
                        f"({type(exc).__name__}: {exc})",
                        file=sys.stderr,
                    )
                    row = run_logical_build_payload(payload)
                record(row)
    except (PermissionError, OSError, RuntimeError, BrokenProcessPool) as exc:
        print(
            "WARNING: parallel build pool failed; completing remaining "
            f"conditions serially ({type(exc).__name__}: {exc})",
            file=sys.stderr,
        )
        for payload in payloads:
            stub = {
                "run_config_hash": run_hash,
                "lane_width": payload["lane_width"],
                "rounds": payload["rounds"],
                "target_seed": payload["target_seed"],
                "formulation": payload["formulation"],
            }
            if logical_key(stub) not in existing:
                record(run_logical_build_payload(payload))


def embedding_seed_value(
    *,
    args: argparse.Namespace,
    lane_width: int,
    rounds: int,
    target_seed: int,
    formulation: str,
    topology: str,
    seed_index: int,
) -> int:
    return derive_seed(
        EXPERIMENT_ID,
        args.seed,
        lane_width,
        rounds,
        target_seed,
        formulation,
        topology,
        seed_index,
    )


def embedding_base_row(
    *,
    run_hash: str,
    lane_width: int,
    rounds: int,
    target_seed: int,
    formulation: str,
    topology: str,
    topology_data: tuple[Any, ...],
    target_message: list[int],
    target_hash: list[int],
    build: dict[str, Any] | None,
    args: argparse.Namespace,
) -> dict[str, Any]:
    parameters = scaled_parameters(lane_width)
    theta_formulation, chi_formulation = FORMULATIONS[formulation]
    target_nodes, target_edges, _, _ = topology_data
    logical_variables = (
        build["graph"]["logical_variables"] if build is not None else ""
    )
    logical_couplers = (
        build["graph"]["logical_couplers"] if build is not None else ""
    )
    node_bound_passed = (
        build is not None and int(logical_variables) < len(target_nodes)
    )
    return {
        "run_config_hash": run_hash,
        "experiment_id": EXPERIMENT_ID,
        "lane_width": lane_width,
        "state_width": parameters["state_width"],
        "rounds": rounds,
        "full_rounds": core.full_round_count(lane_width),
        "round_schedule": args.round_schedule,
        "rate_bits": parameters["rate_bits"],
        "capacity_bits": parameters["capacity_bits"],
        "message_bits": parameters["message_bits"],
        "hash_bits": parameters["hash_bits"],
        "target_seed": target_seed,
        "target_message": core.bits_to_str(target_message),
        "target_hash": core.bits_to_str(target_hash),
        "formulation": formulation,
        "theta_formulation": theta_formulation,
        "chi_formulation": chi_formulation,
        "topology": topology,
        "target_hardware_nodes": len(target_nodes),
        "target_hardware_edges": len(target_edges),
        "logical_variables": logical_variables,
        "logical_couplers": logical_couplers,
        "node_bound_passed": node_bound_passed,
    }


def select_embedding_rows(
    rows: list[dict[str, Any]],
    *,
    run_hash: str,
    lane_width: int,
    rounds: int,
    target_seed: int,
    formulation: str,
    topology: str,
) -> dict[str, Any] | None:
    candidates = [
        row
        for row in rows
        if str(row.get("run_config_hash")) == run_hash
        and int(row["lane_width"]) == lane_width
        and int(row["rounds"]) == rounds
        and int(row["target_seed"]) == target_seed
        and str(row["formulation"]) == formulation
        and str(row["topology"]) == topology
        and core.boolish(row.get("embedding_found"))
    ]
    for row in rows:
        if (
            str(row.get("run_config_hash")) == run_hash
            and int(row["lane_width"]) == lane_width
            and int(row["rounds"]) == rounds
            and int(row["target_seed"]) == target_seed
            and str(row["formulation"]) == formulation
            and str(row["topology"]) == topology
        ):
            row["selected_embedding"] = False
    if not candidates:
        return None
    selected = min(
        candidates,
        key=lambda row: (
            int(float(row["physical_qubits"])),
            int(float(row["chain_length_max"])),
            float(row["chain_length_mean"]),
            float(row["embedding_seconds"]),
            int(row["embedding_seed"]),
        ),
    )
    selected["selected_embedding"] = True
    return selected


def hardware_condition_complete(
    *,
    run_hash: str,
    lane_width: int,
    rounds: int,
    target_seed: int,
    formulation: str,
    topology_names: Iterable[str],
    embedding_rows: list[dict[str, Any]],
    sa_rows: list[dict[str, Any]],
    args: argparse.Namespace,
) -> bool:
    condition_rows = [
        row
        for row in embedding_rows
        if str(row.get("run_config_hash")) == run_hash
        and int(row["lane_width"]) == lane_width
        and int(row["rounds"]) == rounds
        and int(row["target_seed"]) == target_seed
        and str(row["formulation"]) == formulation
    ]
    if not condition_rows:
        return False

    for topology in topology_names:
        topology_rows = [
            row
            for row in condition_rows
            if str(row["topology"]) == topology
        ]
        if not topology_rows:
            return False
        terminal_skip = any(
            str(row.get("embedding_status"))
            in {"skipped_node_bound", "build_failed"}
            for row in topology_rows
        )
        attempted_seeds = {
            int(row["embedding_seed"])
            for row in topology_rows
            if str(row.get("embedding_seed", "")) != ""
        }
        if not terminal_skip and len(attempted_seeds) < args.embedding_seeds:
            return False

    selected = [
        row
        for row in condition_rows
        if core.boolish(row.get("selected_embedding"))
    ]
    if not selected:
        return True

    existing_sa = {sa_key(row) for row in sa_rows}
    if args.logical_sa:
        logical_stub = {
            "run_config_hash": run_hash,
            "lane_width": lane_width,
            "rounds": rounds,
            "target_seed": target_seed,
            "formulation": formulation,
            "stage": "logical_sa",
            "topology": "logical",
            "chain_strength_multiplier": "",
        }
        if sa_key(logical_stub) not in existing_sa:
            return False
    if args.embedded_sa:
        for selected_row in selected:
            for multiplier in args.chain_strength_values:
                embedded_stub = {
                    "run_config_hash": run_hash,
                    "lane_width": lane_width,
                    "rounds": rounds,
                    "target_seed": target_seed,
                    "formulation": formulation,
                    "stage": "embedded_sa",
                    "topology": selected_row["topology"],
                    "chain_strength_multiplier": multiplier,
                }
                if sa_key(embedded_stub) not in existing_sa:
                    return False
    return True


def sample_logical(
    *,
    build: dict[str, Any],
    lane_width: int,
    rounds: int,
    target_seed: int,
    target_hash: list[int],
    formulation: str,
    args: argparse.Namespace,
) -> tuple[dict[str, Any] | None, str]:
    import neal

    parameters = scaled_parameters(lane_width)
    sampler_seed = derive_seed(
        EXPERIMENT_ID,
        "logical_sa",
        args.seed,
        lane_width,
        rounds,
        target_seed,
        formulation,
    )
    try:
        start = time.perf_counter()
        sampleset = neal.SimulatedAnnealingSampler().sample_qubo(
            build["qubo"],
            num_reads=args.reads,
            num_sweeps=args.sweeps,
            seed=sampler_seed,
        )
        elapsed = time.perf_counter() - start
        metrics = sa.evaluate_samples(
            sample_rows=sa.sample_rows_from_sampleset(sampleset),
            build=build,
            lane_width=lane_width,
            rounds=rounds,
            round_schedule=args.round_schedule,
            first_round_index=None,
            iota_enabled=True,
            rate_bits=parameters["rate_bits"],
            message_bits=parameters["message_bits"],
            hash_bits=parameters["hash_bits"],
            target_hash=target_hash,
            elapsed=elapsed,
        )
        metrics.update(
            {
                "sampler_seed": sampler_seed,
                "sampling_seconds": elapsed,
            }
        )
        return metrics, ""
    except Exception as exc:
        return None, f"{type(exc).__name__}: {exc}"


def reproduce_embedding(
    *,
    build: dict[str, Any],
    selected: dict[str, Any],
    topology_data: tuple[Any, ...],
    args: argparse.Namespace,
) -> tuple[dict[str, list[Any]] | None, str]:
    target_nodes, target_edges, target_adjacency, target_edge_set = topology_data
    try:
        embedding, _, _, error = core.embed.find_best_embedding(
            build["graph"]["nodes"],
            build["graph"]["edges"],
            target_nodes,
            target_edges,
            target_adjacency,
            target_edge_set,
            repeats=1,
            timeout=args.embedding_timeout,
            seed=int(selected["minorminer_seed"]),
        )
        if embedding is None:
            return None, error or "Selected embedding was not reproduced"
        return embedding, ""
    except Exception as exc:
        return None, f"{type(exc).__name__}: {exc}"


def sample_embedded(
    *,
    build: dict[str, Any],
    embedding: dict[str, list[Any]],
    topology_data: tuple[Any, ...],
    lane_width: int,
    rounds: int,
    target_seed: int,
    target_hash: list[int],
    formulation: str,
    topology: str,
    selected_seed: int,
    chain_multiplier: float,
    args: argparse.Namespace,
) -> tuple[dict[str, Any] | None, str]:
    import dimod
    import neal
    from dwave.embedding import chain_breaks, embed_bqm, unembed_sampleset

    parameters = scaled_parameters(lane_width)
    _, _, target_adjacency, _ = topology_data
    source_bqm = dimod.BinaryQuadraticModel.from_qubo(
        build["qubo"],
        offset=build["offset"],
    )
    reference_scale = max(
        (abs(float(value)) for value in build["qubo"].values()),
        default=0.0,
    )
    actual_chain_strength = chain_multiplier * reference_scale
    sampler_seed = derive_seed(
        EXPERIMENT_ID,
        "embedded_sa",
        args.seed,
        lane_width,
        rounds,
        target_seed,
        formulation,
        topology,
        selected_seed,
        chain_multiplier,
    )
    try:
        physical_bqm = embed_bqm(
            source_bqm,
            embedding,
            target_adjacency,
            chain_strength=actual_chain_strength,
        )
        start = time.perf_counter()
        physical_sampleset = neal.SimulatedAnnealingSampler().sample(
            physical_bqm,
            num_reads=args.reads,
            num_sweeps=args.sweeps,
            seed=sampler_seed,
        )
        logical_sampleset = unembed_sampleset(
            physical_sampleset,
            embedding,
            source_bqm,
            chain_break_method=chain_breaks.MinimizeEnergy(
                source_bqm,
                embedding,
            ),
            chain_break_fraction=True,
        )
        elapsed = time.perf_counter() - start
        metrics = sa.evaluate_samples(
            sample_rows=sa.sample_rows_from_sampleset(logical_sampleset),
            build=build,
            lane_width=lane_width,
            rounds=rounds,
            round_schedule=args.round_schedule,
            first_round_index=None,
            iota_enabled=True,
            rate_bits=parameters["rate_bits"],
            message_bits=parameters["message_bits"],
            hash_bits=parameters["hash_bits"],
            target_hash=target_hash,
            elapsed=elapsed,
        )
        metrics.update(
            {
                "sampler_seed": sampler_seed,
                "sampling_seconds": elapsed,
                "actual_chain_strength": actual_chain_strength,
            }
        )
        return metrics, ""
    except Exception as exc:
        return None, f"{type(exc).__name__}: {exc}"


def sa_row(
    *,
    run_hash: str,
    lane_width: int,
    rounds: int,
    target_seed: int,
    target_message: list[int],
    target_hash: list[int],
    formulation: str,
    stage: str,
    topology: str,
    selected_embedding_seed: Any,
    minorminer_seed: Any,
    chain_multiplier: Any,
    metrics: dict[str, Any] | None,
    error: str,
    args: argparse.Namespace,
) -> dict[str, Any]:
    parameters = scaled_parameters(lane_width)
    theta_formulation, chi_formulation = FORMULATIONS[formulation]
    row: dict[str, Any] = {
        "run_config_hash": run_hash,
        "experiment_id": EXPERIMENT_ID,
        "lane_width": lane_width,
        "state_width": parameters["state_width"],
        "rounds": rounds,
        "full_rounds": core.full_round_count(lane_width),
        "round_schedule": args.round_schedule,
        "rate_bits": parameters["rate_bits"],
        "capacity_bits": parameters["capacity_bits"],
        "message_bits": parameters["message_bits"],
        "hash_bits": parameters["hash_bits"],
        "target_seed": target_seed,
        "target_message": core.bits_to_str(target_message),
        "target_hash": core.bits_to_str(target_hash),
        "formulation": formulation,
        "theta_formulation": theta_formulation,
        "chi_formulation": chi_formulation,
        "stage": stage,
        "topology": topology,
        "selected_embedding_seed": selected_embedding_seed,
        "minorminer_seed": minorminer_seed,
        "chain_strength_multiplier": chain_multiplier,
        "reads": args.reads,
        "sweeps": args.sweeps,
        "sampling_status": "sampled" if metrics is not None else "sampling_failed",
        "sampling_error": error,
    }
    if metrics is not None:
        for field in SA_FIELDS:
            if field in metrics:
                row[field] = metrics[field]
    return row


def run_sa_for_condition(
    *,
    run_hash: str,
    lane_width: int,
    rounds: int,
    target_seed: int,
    formulation: str,
    target_message: list[int],
    target_hash: list[int],
    build: dict[str, Any],
    topologies: dict[str, tuple[Any, ...]],
    embedding_rows: list[dict[str, Any]],
    sa_rows: list[dict[str, Any]],
    args: argparse.Namespace,
) -> None:
    existing_sa = {sa_key(row) for row in sa_rows}
    if args.logical_sa:
        stub = {
            "run_config_hash": run_hash,
            "lane_width": lane_width,
            "rounds": rounds,
            "target_seed": target_seed,
            "formulation": formulation,
            "stage": "logical_sa",
            "topology": "logical",
            "chain_strength_multiplier": "",
        }
        if sa_key(stub) not in existing_sa:
            metrics, error = sample_logical(
                build=build,
                lane_width=lane_width,
                rounds=rounds,
                target_seed=target_seed,
                target_hash=target_hash,
                formulation=formulation,
                args=args,
            )
            sa_rows.append(
                sa_row(
                    run_hash=run_hash,
                    lane_width=lane_width,
                    rounds=rounds,
                    target_seed=target_seed,
                    target_message=target_message,
                    target_hash=target_hash,
                    formulation=formulation,
                    stage="logical_sa",
                    topology="logical",
                    selected_embedding_seed="",
                    minorminer_seed="",
                    chain_multiplier="",
                    metrics=metrics,
                    error=error,
                    args=args,
                )
            )

    if not args.embedded_sa:
        return
    for topology, topology_data in topologies.items():
        selected = select_embedding_rows(
            embedding_rows,
            run_hash=run_hash,
            lane_width=lane_width,
            rounds=rounds,
            target_seed=target_seed,
            formulation=formulation,
            topology=topology,
        )
        if selected is None:
            continue
        embedding, reproduction_error = reproduce_embedding(
            build=build,
            selected=selected,
            topology_data=topology_data,
            args=args,
        )
        for multiplier in args.chain_strength_values:
            stub = {
                "run_config_hash": run_hash,
                "lane_width": lane_width,
                "rounds": rounds,
                "target_seed": target_seed,
                "formulation": formulation,
                "stage": "embedded_sa",
                "topology": topology,
                "chain_strength_multiplier": multiplier,
            }
            if sa_key(stub) in existing_sa:
                continue
            if embedding is None:
                metrics = None
                error = reproduction_error
            else:
                metrics, error = sample_embedded(
                    build=build,
                    embedding=embedding,
                    topology_data=topology_data,
                    lane_width=lane_width,
                    rounds=rounds,
                    target_seed=target_seed,
                    target_hash=target_hash,
                    formulation=formulation,
                    topology=topology,
                    selected_seed=int(selected["embedding_seed"]),
                    chain_multiplier=multiplier,
                    args=args,
                )
            sa_rows.append(
                sa_row(
                    run_hash=run_hash,
                    lane_width=lane_width,
                    rounds=rounds,
                    target_seed=target_seed,
                    target_message=target_message,
                    target_hash=target_hash,
                    formulation=formulation,
                    stage="embedded_sa",
                    topology=topology,
                    selected_embedding_seed=selected["embedding_seed"],
                    minorminer_seed=selected["minorminer_seed"],
                    chain_multiplier=multiplier,
                    metrics=metrics,
                    error=error,
                    args=args,
                )
            )


def add_skip_rows(
    *,
    run_hash: str,
    lane_width: int,
    rounds: int,
    target_seed: int,
    formulation: str,
    target_message: list[int],
    target_hash: list[int],
    build: dict[str, Any] | None,
    build_error: str,
    topologies: dict[str, tuple[Any, ...]],
    embedding_rows: list[dict[str, Any]],
    args: argparse.Namespace,
) -> None:
    for topology, topology_data in topologies.items():
        base = embedding_base_row(
            run_hash=run_hash,
            lane_width=lane_width,
            rounds=rounds,
            target_seed=target_seed,
            formulation=formulation,
            topology=topology,
            topology_data=topology_data,
            target_message=target_message,
            target_hash=target_hash,
            build=build,
            args=args,
        )
        if build is None:
            status = "build_failed"
            error = build_error
        else:
            status = "skipped_node_bound"
            error = (
                f"logical_variables={base['logical_variables']} >= "
                f"target_hardware_nodes={base['target_hardware_nodes']}"
            )
        base.update(
            {
                "embedding_status": status,
                "embedding_seed": "",
                "minorminer_seed": "",
                "embedding_found": False,
                "selected_embedding": False,
                "embedding_error": error,
            }
        )
        embedding_rows.append(base)


def run_hardware_sweep(
    *,
    run_hash: str,
    logical_rows: list[dict[str, Any]],
    embedding_rows: list[dict[str, Any]],
    sa_rows: list[dict[str, Any]],
    paths: dict[str, Path],
    args: argparse.Namespace,
) -> None:
    topologies = core.topology_graphs(
        tuple(args.topologies),
        pegasus_size=args.pegasus_size,
        zephyr_size=args.zephyr_size,
    )
    reference_lookup = {
        (
            int(row["lane_width"]),
            int(row["rounds"]),
            str(row["formulation"]),
        ): row
        for row in logical_rows
        if str(row.get("run_config_hash")) == run_hash
        and int(row["target_seed"]) == args.reference_target_seed
        and str(row.get("build_status")) == "built"
    }
    hardware_targets = core.parse_int_values(args.target_seeds)
    completed_conditions = 0

    for lane_width in core.parse_int_values(args.lane_widths):
        for rounds in parse_round_spec(args.rounds, lane_width):
            for formulation in args.formulations:
                reference = reference_lookup.get(
                    (lane_width, rounds, formulation)
                )
                if reference is None:
                    continue
                reference_variables = int(reference["logical_variables"])
                candidate_topologies = {
                    topology: data
                    for topology, data in topologies.items()
                    if reference_variables < len(data[0])
                }
                for target_seed in hardware_targets:
                    completed_conditions += 1
                    if hardware_condition_complete(
                        run_hash=run_hash,
                        lane_width=lane_width,
                        rounds=rounds,
                        target_seed=target_seed,
                        formulation=formulation,
                        topology_names=topologies,
                        embedding_rows=embedding_rows,
                        sa_rows=sa_rows,
                        args=args,
                    ):
                        continue
                    print(
                        "[hardware] "
                        f"z={lane_width} R={rounds} seed={target_seed} "
                        f"{formulation}"
                    )
                    message, target_hash = target_for_condition(
                        lane_width=lane_width,
                        rounds=rounds,
                        target_seed=target_seed,
                        global_seed=args.seed,
                        round_schedule=args.round_schedule,
                    )
                    if not candidate_topologies:
                        add_skip_rows(
                            run_hash=run_hash,
                            lane_width=lane_width,
                            rounds=rounds,
                            target_seed=target_seed,
                            formulation=formulation,
                            target_message=message,
                            target_hash=target_hash,
                            build={
                                "graph": {
                                    "logical_variables": reference_variables,
                                    "logical_couplers": int(
                                        reference["logical_couplers"]
                                    ),
                                }
                            },
                            build_error="",
                            topologies=topologies,
                            embedding_rows=embedding_rows,
                            args=args,
                        )
                        checkpoint(
                            paths=paths,
                            logical_rows=logical_rows,
                            embedding_rows=embedding_rows,
                            sa_rows=sa_rows,
                        )
                        if (
                            args.max_hardware_conditions > 0
                            and completed_conditions
                            >= args.max_hardware_conditions
                        ):
                            return
                        continue

                    build, message, target_hash, build_error = build_condition(
                        lane_width=lane_width,
                        rounds=rounds,
                        target_seed=target_seed,
                        formulation=formulation,
                        args=args,
                    )
                    if build is None:
                        add_skip_rows(
                            run_hash=run_hash,
                            lane_width=lane_width,
                            rounds=rounds,
                            target_seed=target_seed,
                            formulation=formulation,
                            target_message=message,
                            target_hash=target_hash,
                            build=None,
                            build_error=build_error,
                            topologies=topologies,
                            embedding_rows=embedding_rows,
                            args=args,
                        )
                        checkpoint(
                            paths=paths,
                            logical_rows=logical_rows,
                            embedding_rows=embedding_rows,
                            sa_rows=sa_rows,
                        )
                        if (
                            args.max_hardware_conditions > 0
                            and completed_conditions
                            >= args.max_hardware_conditions
                        ):
                            return
                        continue

                    existing_embedding = {
                        embedding_key(row): row for row in embedding_rows
                    }
                    for topology, topology_data in topologies.items():
                        base = embedding_base_row(
                            run_hash=run_hash,
                            lane_width=lane_width,
                            rounds=rounds,
                            target_seed=target_seed,
                            formulation=formulation,
                            topology=topology,
                            topology_data=topology_data,
                            target_message=message,
                            target_hash=target_hash,
                            build=build,
                            args=args,
                        )
                        if not base["node_bound_passed"]:
                            skip = dict(base)
                            skip.update(
                                {
                                    "embedding_status": "skipped_node_bound",
                                    "embedding_seed": "",
                                    "minorminer_seed": "",
                                    "embedding_found": False,
                                    "selected_embedding": False,
                                    "embedding_error": (
                                        f"logical_variables="
                                        f"{base['logical_variables']} >= "
                                        f"target_hardware_nodes="
                                        f"{base['target_hardware_nodes']}"
                                    ),
                                }
                            )
                            embedding_rows.append(skip)
                            continue

                        payloads: list[dict[str, Any]] = []
                        for seed_index in range(args.embedding_seeds):
                            stub = {
                                "run_config_hash": run_hash,
                                "lane_width": lane_width,
                                "rounds": rounds,
                                "target_seed": target_seed,
                                "formulation": formulation,
                                "topology": topology,
                                "embedding_seed": seed_index,
                            }
                            if embedding_key(stub) in existing_embedding:
                                continue
                            minorminer_seed = embedding_seed_value(
                                args=args,
                                lane_width=lane_width,
                                rounds=rounds,
                                target_seed=target_seed,
                                formulation=formulation,
                                topology=topology,
                                seed_index=seed_index,
                            )
                            payloads.append(
                                {
                                    "topology": topology,
                                    "embedding_seed": seed_index,
                                    "source_nodes": build["graph"]["nodes"],
                                    "source_edges": build["graph"]["edges"],
                                    "timeout": args.embedding_timeout,
                                    "seed": minorminer_seed,
                                }
                            )
                        attempts, _ = core.run_embedding_attempts(
                            payloads,
                            topologies=topologies,
                            jobs=args.jobs,
                        )
                        for attempt in attempts:
                            row = dict(base)
                            row.update(attempt)
                            row["minorminer_seed"] = embedding_seed_value(
                                args=args,
                                lane_width=lane_width,
                                rounds=rounds,
                                target_seed=target_seed,
                                formulation=formulation,
                                topology=topology,
                                seed_index=int(attempt["embedding_seed"]),
                            )
                            row["embedding_status"] = (
                                "embedded"
                                if core.boolish(attempt["embedding_found"])
                                else "embedding_failed"
                            )
                            row["selected_embedding"] = False
                            embedding_rows.append(row)
                        select_embedding_rows(
                            embedding_rows,
                            run_hash=run_hash,
                            lane_width=lane_width,
                            rounds=rounds,
                            target_seed=target_seed,
                            formulation=formulation,
                            topology=topology,
                        )

                    has_selected_embedding = any(
                        select_embedding_rows(
                            embedding_rows,
                            run_hash=run_hash,
                            lane_width=lane_width,
                            rounds=rounds,
                            target_seed=target_seed,
                            formulation=formulation,
                            topology=topology,
                        )
                        is not None
                        for topology in topologies
                    )
                    if has_selected_embedding:
                        run_sa_for_condition(
                            run_hash=run_hash,
                            lane_width=lane_width,
                            rounds=rounds,
                            target_seed=target_seed,
                            formulation=formulation,
                            target_message=message,
                            target_hash=target_hash,
                            build=build,
                            topologies=topologies,
                            embedding_rows=embedding_rows,
                            sa_rows=sa_rows,
                            args=args,
                        )
                    build = None
                    gc.collect()
                    checkpoint(
                        paths=paths,
                        logical_rows=logical_rows,
                        embedding_rows=embedding_rows,
                        sa_rows=sa_rows,
                    )
                    if (
                        args.max_hardware_conditions > 0
                        and completed_conditions
                        >= args.max_hardware_conditions
                    ):
                        return


def config_hash(args: argparse.Namespace) -> str:
    ignored = {
        "stage",
        "out_dir",
        "overwrite",
        "resume",
        "checkpoint_every",
        "stop_after_builds",
        "max_hardware_conditions",
        "build_jobs",
        "jobs",
        "self_test",
    }
    payload = {
        key: value
        for key, value in sorted(vars(args).items())
        if key not in ignored
    }
    payload.update(
        {
            "experiment_id": EXPERIMENT_ID,
            "state_bit_order": core.STATE_BIT_ORDER,
            "parameter_rule": {
                "rate_bits": "17*z",
                "capacity_bits": "8*z",
                "message_bits": "4*z",
                "hash_bits": "4*z",
            },
        }
    )
    encoded = json.dumps(payload, sort_keys=True, default=str).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()[:16]


def output_paths(out_dir: Path) -> dict[str, Path]:
    return {
        "config": out_dir / "keccak_config.json",
        "logical": out_dir / "keccak_logical.csv",
        "embedding": out_dir / "keccak_embedding.csv",
        "sa": out_dir / "keccak_sa.csv",
    }


def validate_args(args: argparse.Namespace) -> None:
    lane_widths = core.parse_int_values(args.lane_widths)
    if any(value not in STANDARD_LANE_WIDTHS for value in lane_widths):
        raise ValueError(
            "Lane widths must be standard Keccak values "
            "1,2,4,8,16,32,64"
        )
    for lane_width in lane_widths:
        parse_round_spec(args.rounds, lane_width)
        parameters = scaled_parameters(lane_width)
        if parameters["message_bits"] + 3 > parameters["rate_bits"]:
            raise AssertionError("Scaled message does not fit the rate")
        if parameters["hash_bits"] > parameters["rate_bits"]:
            raise AssertionError("Scaled digest exceeds one squeeze block")
    if any(value not in FORMULATIONS for value in args.formulations):
        raise ValueError(f"Formulations must be selected from {FORMULATIONS}")
    if args.round_schedule != "last":
        raise ValueError(
            "The main experiment uses canonical Keccak-p last rounds"
        )
    if args.embedding_seeds < 1:
        raise ValueError("--embedding-seeds must be positive")
    if args.embedding_timeout < 1:
        raise ValueError("--embedding-timeout must be positive")
    if args.reads < 1 or args.sweeps < 1:
        raise ValueError("--reads and --sweeps must be positive")
    if args.build_jobs < 0 or args.jobs < 0:
        raise ValueError("--build-jobs and --jobs must be nonnegative")
    if args.checkpoint_every < 1:
        raise ValueError("--checkpoint-every must be positive")


def self_test(args: argparse.Namespace) -> None:
    expected = {
        1: (25, 17, 8, 4, 4, 12),
        64: (1600, 1088, 512, 256, 256, 24),
    }
    for lane_width, values in expected.items():
        parameters = scaled_parameters(lane_width)
        observed = (
            parameters["state_width"],
            parameters["rate_bits"],
            parameters["capacity_bits"],
            parameters["message_bits"],
            parameters["hash_bits"],
            core.full_round_count(lane_width),
        )
        if observed != values:
            raise AssertionError(
                f"Scaled parameters for z={lane_width}: "
                f"{observed} != {values}"
            )
    smoke_builds: dict[str, dict[str, Any]] = {}
    for formulation in FORMULATIONS:
        build, _, target_hash, error = build_condition(
            lane_width=1,
            rounds=1,
            target_seed=0,
            formulation=formulation,
            args=args,
        )
        if build is None:
            raise AssertionError(f"{formulation} smoke build failed: {error}")
        metadata = build["metadata"]
        if metadata["final_chi_constraints_emitted"] != 4:
            raise AssertionError(
                f"{formulation} did not prune final outputs to four bits"
            )
        if len(build["fixed_values"]) != len(target_hash):
            raise AssertionError(
                f"{formulation} did not fix the complete digest"
            )
        smoke_builds[formulation] = build
    if smoke_builds["RA"]["qubo"] != smoke_builds["PP"]["qubo"]:
        raise AssertionError(
            "One-round RA must be identical to compact-theta/compact-chi PP"
        )
    mixed_build, _, _, mixed_error = build_condition(
        lane_width=1,
        rounds=2,
        target_seed=0,
        formulation="RA",
        args=args,
    )
    if mixed_build is None:
        raise AssertionError(f"RA two-round smoke build failed: {mixed_error}")
    mixed_nodes = {str(node) for node in mixed_build["graph"]["nodes"]}
    if any(node.startswith("c0_") for node in mixed_nodes):
        raise AssertionError("RA round 1 unexpectedly used conventional theta")
    if not any(node.startswith("c1_") for node in mixed_nodes):
        raise AssertionError("RA round 2 did not use conventional theta")
    print(
        "Self-test passed: scaled parameters, five formulations, "
        "round-aware theta dispatch, standard bit order, and final digest pruning."
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "full-round Keccak formulation, embedding, and "
            "preimage-SA experiment."
        )
    )
    parser.add_argument(
        "--stage",
        choices=["build", "hardware", "all"],
        default="all",
    )
    parser.add_argument(
        "--lane-widths",
        default="1,2,4,8,16,32,64",
    )
    parser.add_argument(
        "--rounds",
        default="full",
        help="'full', a comma list, or an inclusive range such as 1:4",
    )
    parser.add_argument(
        "--round-schedule",
        choices=["last"],
        default="last",
    )
    parser.add_argument(
        "--formulations",
        nargs="+",
        choices=list(FORMULATIONS),
        default=list(FORMULATIONS),
    )
    parser.add_argument("--reference-target-seed", type=int, default=0)
    parser.add_argument("--target-seeds", default="0:4")
    parser.add_argument(
        "--topologies",
        nargs="+",
        choices=["pegasus", "zephyr"],
        default=["pegasus", "zephyr"],
    )
    parser.add_argument("--pegasus-size", type=int, default=16)
    parser.add_argument("--zephyr-size", type=int, default=16)
    parser.add_argument("--embedding-seeds", type=int, default=10)
    parser.add_argument("--embedding-timeout", type=int, default=60)
    parser.add_argument(
        "--build-jobs",
        type=int,
        default=0,
        help=(
            "parallel logical-QUBO build processes; 0 automatically uses "
            "up to four workers, 1 disables build multiprocessing"
        ),
    )
    parser.add_argument(
        "--jobs",
        type=int,
        default=0,
        help=(
            "parallel embedding worker processes; 0 uses about half the "
            "CPU cores, 1 disables embedding multiprocessing"
        ),
    )
    parser.add_argument("--reads", type=int, default=500)
    parser.add_argument("--sweeps", type=int, default=5000)
    parser.add_argument(
        "--chain-strengths",
        default="0.5,1,2",
    )
    parser.add_argument(
        "--logical-sa",
        dest="logical_sa",
        action="store_true",
        default=False,
    )
    parser.add_argument(
        "--no-logical-sa",
        dest="logical_sa",
        action="store_false",
    )
    parser.add_argument(
        "--embedded-sa",
        dest="embedded_sa",
        action="store_true",
        default=False,
    )
    parser.add_argument(
        "--no-embedded-sa",
        dest="embedded_sa",
        action="store_false",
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
        "--out-dir",
        type=Path,
        default=Path(__file__).resolve().parents[2]
        / "data" / "classic" / "raw" / "new_runs"
        / "keccak_main",
    )
    parser.add_argument("--checkpoint-every", type=int, default=1)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument(
        "--stop-after-builds",
        type=int,
        default=0,
        help="test hook; zero means unlimited",
    )
    parser.add_argument(
        "--max-hardware-conditions",
        type=int,
        default=0,
        help="test hook; zero means unlimited",
    )
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    args.chain_strength_values = parse_float_values(args.chain_strengths)
    return args


def main() -> None:
    global EXPERIMENT_ID
    args = parse_args()
    EXPERIMENT_ID = (
        ROUND_AWARE_EXPERIMENT_ID
        if "RA" in args.formulations
        else BASE_EXPERIMENT_ID
    )
    validate_args(args)
    if args.self_test:
        self_test(args)
        return

    run_hash = config_hash(args)
    out_dir = args.out_dir.expanduser().resolve()
    paths = output_paths(out_dir)
    if args.overwrite and args.resume:
        raise ValueError("--overwrite and --resume are mutually exclusive")
    if args.overwrite and out_dir.exists():
        for path in paths.values():
            if path.exists():
                path.unlink()
    out_dir.mkdir(parents=True, exist_ok=True)

    existing_config: dict[str, Any] | None = None
    if paths["config"].exists():
        existing_config = json.loads(
            paths["config"].read_text(encoding="utf-8")
        )
    if args.resume:
        if existing_config is None:
            raise FileNotFoundError(
                f"No resumable config exists in {out_dir}"
            )
        if existing_config.get("run_config_hash") != run_hash:
            raise RuntimeError(
                "Resume configuration mismatch: "
                f"existing={existing_config.get('run_config_hash')} "
                f"current={run_hash}"
            )
    elif any(path.exists() for path in paths.values()) and not args.overwrite:
        raise FileExistsError(
            f"Output already exists in {out_dir}; use --resume or --overwrite"
        )

    config = {
        "run_config_hash": run_hash,
        "experiment_id": EXPERIMENT_ID,
        "state_bit_order": core.STATE_BIT_ORDER,
        "parameter_rule": {
            "state_width": "25*z",
            "rate_bits": "17*z",
            "capacity_bits": "8*z",
            "message_bits": "4*z",
            "hash_bits": "4*z",
        },
        "arguments": {
            key: (
                str(value)
                if isinstance(value, Path)
                else value
            )
            for key, value in vars(args).items()
            if key != "chain_strength_values"
        },
        "chain_strength_values": list(args.chain_strength_values),
    }
    core.atomic_write_json(paths["config"], config)

    logical_rows = read_csv(paths["logical"])
    embedding_rows = read_csv(paths["embedding"])
    sa_rows = read_csv(paths["sa"])

    if args.stage in {"build", "all"}:
        run_logical_sweep(
            run_hash=run_hash,
            logical_rows=logical_rows,
            embedding_rows=embedding_rows,
            sa_rows=sa_rows,
            paths=paths,
            args=args,
        )
        checkpoint(
            paths=paths,
            logical_rows=logical_rows,
            embedding_rows=embedding_rows,
            sa_rows=sa_rows,
        )

    if args.stage in {"hardware", "all"}:
        if not logical_rows:
            raise RuntimeError(
                "Hardware stage requires completed logical build rows"
            )
        run_hardware_sweep(
            run_hash=run_hash,
            logical_rows=logical_rows,
            embedding_rows=embedding_rows,
            sa_rows=sa_rows,
            paths=paths,
            args=args,
        )
        checkpoint(
            paths=paths,
            logical_rows=logical_rows,
            embedding_rows=embedding_rows,
            sa_rows=sa_rows,
        )

    print(f"Run complete/checkpointed in {out_dir}")


if __name__ == "__main__":
    main()
