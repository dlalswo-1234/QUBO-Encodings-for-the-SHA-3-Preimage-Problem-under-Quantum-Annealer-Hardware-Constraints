#!/usr/bin/env python3
"""Run the reduced-round Keccak experiment on a live D-Wave QPU.

The design is intentionally fixed to four single-block conditions:

    Q1: w=1, r=17, m=h=4, R=1
    Q2: w=1, r=17, m=h=4, R=2
    Q3: w=2, r=34, m=h=8, R=1
    Q4: w=2, r=34, m=h=8, R=2

Every condition is evaluated with all four controlled formulations from
``run_keccak_experiment.py``.  The workflow is split into explicit
stages so that no large QPU submission is accidental:

    embed          select embeddings on the live solver working graph
    anneal-pilot   tune one global annealing time on Q4, target seed 0
    chain-pilot    tune UTC chain-strength prefactors per condition/formulation
    main           evaluate held-out target seeds with frozen parameters
    status         summarize checkpointed progress without submitting work

The program checkpoints every physical QPU submission.  Re-running the same
stage skips successful submissions and is therefore safe after interruption.
Raw unembedded logical samples are stored as compressed JSON for reanalysis.

Ocean credentials are read by ``DWaveSampler`` from the normal D-Wave config;
this script never accepts or writes a token.
"""

from __future__ import annotations

import argparse
import csv
import gc
import gzip
import hashlib
import json
import math
import os
import statistics
import time
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Iterable

import run_keccak_experiment as experiment
import run_state_width_iota_preimage_sa as evaluator


EXPERIMENT_ID = experiment.PROTOCOL_IDS["qpu"]


@dataclass(frozen=True)
class Condition:
    key: str
    lane_width: int
    rounds: int

    @property
    def state_width(self) -> int:
        return 25 * self.lane_width

    @property
    def rate_bits(self) -> int:
        return 17 * self.lane_width

    @property
    def capacity_bits(self) -> int:
        return 8 * self.lane_width

    @property
    def message_bits(self) -> int:
        return 4 * self.lane_width

    @property
    def hash_bits(self) -> int:
        return 4 * self.lane_width


CONDITIONS = (
    Condition("Q1", lane_width=1, rounds=1),
    Condition("Q2", lane_width=1, rounds=2),
    Condition("Q3", lane_width=2, rounds=1),
    Condition("Q4", lane_width=2, rounds=2),
)
CONDITION_BY_KEY = {condition.key: condition for condition in CONDITIONS}

FORMULATION_LABELS = {
    "DB": "theta_conv_chi_conv",
    "DP": "theta_conv_chi_comp",
    "PB": "theta_comp_chi_conv",
    "PP": "theta_comp_chi_comp",
}

RUN_FIELDS = [
    "run_config_hash",
    "submission_id",
    "status",
    "error",
    "stage",
    "condition",
    "lane_width",
    "state_width",
    "rounds",
    "rate_bits",
    "capacity_bits",
    "message_bits",
    "hash_bits",
    "target_seed",
    "target_message",
    "target_hash",
    "formulation",
    "formulation_label",
    "theta_formulation",
    "chi_formulation",
    "solver_id",
    "chip_id",
    "working_graph_hash",
    "source_graph_hash",
    "logical_variables",
    "logical_couplers",
    "physical_qubits",
    "chain_length_mean",
    "chain_length_max",
    "annealing_time_us",
    "chain_strength_multiplier",
    "actual_chain_strength",
    "gauge_index",
    "gauge_seed",
    "reads",
    "auto_scale",
    "answer_mode",
    "submitted_at_utc",
    "wallclock_seconds",
    "problem_id",
    "qpu_access_time_us",
    "qpu_programming_time_us",
    "qpu_sampling_time_us",
    "total_occurrences",
    "hash_valid_probability",
    "qubo_feasible_probability",
    "feasible_preimage_probability",
    "minimum_hash_hamming_distance",
    "mean_hash_hamming_distance",
    "minimum_formulation_constraint_violations",
    "mean_formulation_constraint_violations",
    "formulation_constraint_total",
    "minimum_normalized_constraint_violation",
    "mean_normalized_constraint_violation",
    "best_normalized_qubo_energy",
    "median_normalized_qubo_energy",
    "best_unnormalized_qubo_energy",
    "median_unnormalized_qubo_energy",
    "chain_break_fraction_mean",
    "chain_break_fraction_max",
    "zero_chain_break_probability",
    "minimize_energy_minimum_normalized_constraint_violation",
    "minimize_energy_mean_normalized_constraint_violation",
    "minimize_energy_feasible_preimage_probability",
    "normalization_divisor",
    "raw_samples_path",
]

EMBEDDING_FIELDS = [
    "run_config_hash",
    "condition",
    "target_seed",
    "formulation",
    "formulation_label",
    "source_graph_hash",
    "logical_variables",
    "logical_couplers",
    "attempt",
    "minorminer_seed",
    "status",
    "embedding_seconds",
    "physical_qubits",
    "chain_length_mean",
    "chain_length_max",
    "error",
    "selected",
]


def bits_to_str(bits: Iterable[int]) -> str:
    return "".join(str(int(bit)) for bit in bits)


def parse_int_values(spec: str) -> tuple[int, ...]:
    values: list[int] = []
    for token in spec.split(","):
        token = token.strip()
        if not token:
            continue
        if ":" in token:
            parts = token.split(":")
            if len(parts) != 2:
                raise ValueError(f"Invalid inclusive range: {token}")
            start, stop = (int(part) for part in parts)
            step = 1 if stop >= start else -1
            values.extend(range(start, stop + step, step))
        else:
            values.append(int(token))
    if not values:
        raise ValueError("Expected at least one integer")
    return tuple(dict.fromkeys(values))


def parse_float_values(spec: str) -> tuple[float, ...]:
    values = tuple(float(token.strip()) for token in spec.split(",") if token.strip())
    if not values:
        raise ValueError("Expected at least one floating-point value")
    return values



# Immutable seed bytes preserve the archived pseudorandom sequences.
_PROTOCOL_SEED_BYTES = {'keccak_compact_last_only_v1': [84, 69, 84, 67, 95, 107, 101, 99, 99, 97, 107, 95, 99, 111, 109, 112, 97, 99, 116, 95, 108, 97, 115, 116, 95, 111, 110, 108, 121, 95, 118, 49], 'keccak_ideal_Z12_followup_v1': [68, 65, 84, 69, 50, 55, 95, 107, 101, 99, 99, 97, 107, 95, 105, 100, 101, 97, 108, 95, 90, 49, 50, 95, 102, 111, 108, 108, 111, 119, 117, 112, 95, 118, 49], 'keccak_layer_formulation_v1': [68, 65, 84, 69, 50, 55, 95, 107, 101, 99, 99, 97, 107, 95, 108, 97, 121, 101, 114, 95, 102, 111, 114, 109, 117, 108, 97, 116, 105, 111, 110, 95, 118, 49], 'keccak_layer_formulation_v2_round_aware': [68, 65, 84, 69, 50, 55, 95, 107, 101, 99, 99, 97, 107, 95, 108, 97, 121, 101, 114, 95, 102, 111, 114, 109, 117, 108, 97, 116, 105, 111, 110, 95, 118, 50, 95, 114, 111, 117, 110, 100, 95, 97, 119, 97, 114, 101], 'keccak_live_qpu_target_extension_v1': [68, 65, 84, 69, 50, 55, 95, 107, 101, 99, 99, 97, 107, 95, 108, 105, 118, 101, 95, 113, 112, 117, 95, 116, 97, 114, 103, 101, 116, 95, 101, 120, 116, 101, 110, 115, 105, 111, 110, 95, 118, 49], 'keccak_live_qpu_v1': [68, 65, 84, 69, 50, 55, 95, 107, 101, 99, 99, 97, 107, 95, 108, 105, 118, 101, 95, 113, 112, 117, 95, 118, 49], 'keccak_middle_lower_center_v1': [84, 69, 84, 67, 95, 107, 101, 99, 99, 97, 107, 95, 109, 105, 100, 100, 108, 101, 95, 108, 111, 119, 101, 114, 95, 99, 101, 110, 116, 101, 114, 95, 118, 49], 'keccak_qpu_fixed_dp_pp_v1': [68, 65, 84, 69, 50, 55, 95, 107, 101, 99, 99, 97, 107, 95, 113, 112, 117, 95, 102, 105, 120, 101, 100, 95, 100, 112, 95, 112, 112, 95, 118, 49]}

def derive_seed(*parts: Any) -> int:
    parts = tuple(bytes(_PROTOCOL_SEED_BYTES[str(part)]).decode("utf-8") if str(part) in _PROTOCOL_SEED_BYTES else part for part in parts)
    payload = "|".join(str(part) for part in parts).encode("utf-8")
    value = int.from_bytes(hashlib.sha256(payload).digest()[:4], "big")
    return max(1, value & 0x7FFFFFFF)


def canonical_edge(left: Any, right: Any) -> tuple[str, str]:
    first, second = str(left), str(right)
    return (first, second) if first <= second else (second, first)


def graph_hash(nodes: Iterable[Any], edges: Iterable[tuple[Any, Any]]) -> str:
    payload = {
        "nodes": sorted(str(node) for node in nodes),
        "edges": sorted(canonical_edge(left, right) for left, right in edges),
    }
    encoded = json.dumps(payload, separators=(",", ":"), sort_keys=True).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def jsonable(value: Any) -> Any:
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    if isinstance(value, dict):
        return {str(key): jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [jsonable(item) for item in value]
    if hasattr(value, "item"):
        try:
            return jsonable(value.item())
        except Exception:
            pass
    return str(value)


def atomic_write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(jsonable(payload), indent=2, sort_keys=True),
        encoding="utf-8",
    )
    os.replace(temporary, path)


def atomic_write_gzip_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with gzip.open(temporary, "wt", encoding="utf-8") as handle:
        json.dump(jsonable(payload), handle, separators=(",", ":"))
    os.replace(temporary, path)


def read_csv(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        return []
    with path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def atomic_write_csv(path: Path, rows: list[dict[str, Any]], fields: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow({field: row.get(field, "") for field in fields})
    os.replace(temporary, path)


def paths_for(out_dir: Path) -> dict[str, Path]:
    return {
        "config": out_dir / "qpu_config.json",
        "embeddings": out_dir / "selected_embeddings.json",
        "embedding_attempts": out_dir / "embedding_attempts.csv",
        "runs": out_dir / "qpu_runs.csv",
        "parameters": out_dir / "selected_parameters.json",
        "raw": out_dir / "raw_samples",
    }


def static_config(args: argparse.Namespace) -> dict[str, Any]:
    return {
        "experiment_id": EXPERIMENT_ID,
        "conditions": [asdict(condition) for condition in CONDITIONS],
        "formulations": FORMULATION_LABELS,
        "pilot_target_seed": 0,
        "main_target_seeds": list(args.main_target_seed_values),
        "embedding_seeds": args.embedding_seeds,
        "embedding_timeout": args.embedding_timeout,
        "annealing_times_us": list(args.annealing_time_values),
        "chain_strength_multipliers": list(args.chain_multiplier_values),
        "pilot_gauges": args.pilot_gauges,
        "main_gauges": args.main_gauges,
        "reads_per_gauge": args.reads,
        "global_seed": args.seed,
        "round_schedule": "last",
        "and_penalty_weight": args.and_penalty_weight,
        "chi_penalty_weight": args.chi_penalty_weight,
        "xor_penalty_weight": args.xor_penalty_weight,
        "normalize_coefficients": True,
        "auto_scale": True,
        "answer_mode": "raw",
        "primary_unembedding": "majority_vote",
        "sensitivity_unembedding": "minimize_energy",
    }


def config_hash(payload: dict[str, Any]) -> str:
    encoded = json.dumps(payload, separators=(",", ":"), sort_keys=True).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()[:16]


def sampler_solver_id(sampler: Any) -> str:
    solver = getattr(sampler, "solver", None)
    return str(getattr(solver, "id", None) or getattr(solver, "name", None) or "unknown")


def connect_sampler(args: argparse.Namespace, paths: dict[str, Path]) -> tuple[Any, dict[str, Any]]:
    try:
        from dwave.system import DWaveSampler
    except ModuleNotFoundError as exc:
        raise SystemExit(
            "Missing dwave-system. Install with: python -m pip install dwave-ocean-sdk"
        ) from exc

    existing: dict[str, Any] | None = None
    if paths["config"].exists():
        existing = json.loads(paths["config"].read_text(encoding="utf-8"))

    requested_solver = args.solver.strip()
    if not requested_solver and existing:
        requested_solver = str(existing.get("solver_id", ""))

    if requested_solver:
        sampler = DWaveSampler(solver=requested_solver)
    else:
        features: dict[str, Any] = {"qpu": True}
        if args.topology_type:
            features["topology__type"] = args.topology_type
        sampler = DWaveSampler(solver=features)

    solver_id = sampler_solver_id(sampler)
    working_hash = graph_hash(sampler.nodelist, sampler.edgelist)
    static = static_config(args)
    run_hash = config_hash(static)
    properties = getattr(sampler, "properties", {}) or {}
    snapshot = {
        **static,
        "run_config_hash": run_hash,
        "solver_id": solver_id,
        "chip_id": properties.get("chip_id", ""),
        "topology": properties.get("topology", {}),
        "working_graph_hash": working_hash,
        "working_nodes": len(sampler.nodelist),
        "working_edges": len(sampler.edgelist),
        "annealing_time_range": properties.get("annealing_time_range"),
        "default_annealing_time": properties.get("default_annealing_time"),
        "num_reads_range": properties.get("num_reads_range"),
        "created_unix_time": time.time(),
    }

    if existing:
        if existing.get("run_config_hash") != run_hash:
            raise RuntimeError(
                "QPU run configuration changed. Use a new --out-dir rather than mixing runs."
            )
        if str(existing.get("solver_id")) != solver_id:
            raise RuntimeError(
                f"Solver changed: existing={existing.get('solver_id')} current={solver_id}"
            )
        if str(existing.get("working_graph_hash")) != working_hash:
            raise RuntimeError(
                "The solver working graph changed after embedding selection. "
                "Use a new output directory and rerun the embed stage."
            )
        snapshot = existing
    else:
        atomic_write_json(paths["config"], snapshot)

    validate_sampler_parameters(sampler, args)
    return sampler, snapshot


def validate_sampler_parameters(sampler: Any, args: argparse.Namespace) -> None:
    supported = set((getattr(sampler, "parameters", {}) or {}).keys())
    required = {"num_reads", "annealing_time", "auto_scale", "answer_mode"}
    missing = sorted(required - supported)
    if missing:
        raise RuntimeError(f"Selected solver does not support required parameters: {missing}")

    properties = getattr(sampler, "properties", {}) or {}
    anneal_range = properties.get("annealing_time_range")
    if anneal_range and len(anneal_range) >= 2:
        low, high = float(anneal_range[0]), float(anneal_range[1])
        invalid = [value for value in args.annealing_time_values if not low <= value <= high]
        if invalid:
            raise ValueError(
                f"Annealing times {invalid} are outside solver range [{low}, {high}] us"
            )
    reads_range = properties.get("num_reads_range")
    if reads_range and len(reads_range) >= 2:
        low, high = int(reads_range[0]), int(reads_range[1])
        if not low <= args.reads <= high:
            raise ValueError(f"--reads {args.reads} is outside solver range [{low}, {high}]")


def model_args(args: argparse.Namespace) -> SimpleNamespace:
    return SimpleNamespace(
        seed=args.seed,
        round_schedule="last",
        and_penalty_weight=args.and_penalty_weight,
        chi_penalty_weight=args.chi_penalty_weight,
        xor_penalty_weight=args.xor_penalty_weight,
        normalize_coefficients=True,
    )


def build_instance(
    condition: Condition,
    formulation: str,
    target_seed: int,
    args: argparse.Namespace,
) -> tuple[dict[str, Any], list[int], list[int]]:
    build, message, target_hash, error = experiment.build_condition(
        lane_width=condition.lane_width,
        rounds=condition.rounds,
        target_seed=target_seed,
        formulation=formulation,
        args=model_args(args),
    )
    if build is None:
        raise RuntimeError(
            f"Build failed for {condition.key}/{formulation}/target {target_seed}: {error}"
        )
    return build, message, target_hash


def source_graph_hash(build: dict[str, Any]) -> str:
    return graph_hash(build["graph"]["nodes"], build["graph"]["edges"])


def embedding_sort_key(item: dict[str, Any]) -> tuple[float, float, float, int]:
    metrics = item["metrics"]
    return (
        float(metrics["physical_qubits"]),
        float(metrics["chain_length_max"]),
        float(metrics["chain_length_mean"]),
        int(item["attempt"]),
    )


def run_embedding_stage(
    args: argparse.Namespace,
    sampler: Any,
    config: dict[str, Any],
    paths: dict[str, Path],
) -> None:
    target_nodes = list(sampler.nodelist)
    target_edges = list(sampler.edgelist)
    target_adjacency = {node: set(neighbors) for node, neighbors in sampler.adjacency.items()}
    target_edge_set = {frozenset((left, right)) for left, right in target_edges}

    if paths["embeddings"].exists():
        payload = json.loads(paths["embeddings"].read_text(encoding="utf-8"))
    else:
        payload = {
            "run_config_hash": config["run_config_hash"],
            "solver_id": config["solver_id"],
            "working_graph_hash": config["working_graph_hash"],
            "bindings": {},
            "graphs": {},
        }
    attempt_rows = read_csv(paths["embedding_attempts"])
    target_seeds = (0,) + tuple(args.main_target_seed_values)

    for condition in CONDITIONS:
        for formulation in experiment.FORMULATIONS:
            for target_seed in target_seeds:
                binding_key = f"{condition.key}|{formulation}|{target_seed}"
                existing_signature = payload["bindings"].get(binding_key)
                if existing_signature in payload["graphs"]:
                    continue
                print(f"[embed] build {binding_key}", flush=True)
                build, _, _ = build_instance(condition, formulation, target_seed, args)
                signature = source_graph_hash(build)
                payload["bindings"][binding_key] = signature

                if signature not in payload["graphs"]:
                    if len(build["graph"]["nodes"]) > len(target_nodes):
                        raise RuntimeError(
                            f"{binding_key} has {len(build['graph']['nodes'])} logical variables "
                            f"but solver has only {len(target_nodes)} working qubits"
                        )
                    candidates: list[dict[str, Any]] = []
                    for attempt in range(args.embedding_seeds):
                        seed = derive_seed(
                            EXPERIMENT_ID,
                            "embedding",
                            args.seed,
                            condition.key,
                            formulation,
                            signature,
                            attempt,
                        )
                        print(
                            f"[embed] {binding_key} attempt {attempt + 1}/{args.embedding_seeds}",
                            flush=True,
                        )
                        embedding, metrics, elapsed, error = experiment.core.embed.find_best_embedding(
                            build["graph"]["nodes"],
                            build["graph"]["edges"],
                            target_nodes,
                            target_edges,
                            target_adjacency,
                            target_edge_set,
                            repeats=1,
                            timeout=args.embedding_timeout,
                            seed=seed,
                        )
                        status = "found" if embedding is not None and metrics is not None else "not_found"
                        row = {
                            "run_config_hash": config["run_config_hash"],
                            "condition": condition.key,
                            "target_seed": target_seed,
                            "formulation": formulation,
                            "formulation_label": FORMULATION_LABELS[formulation],
                            "source_graph_hash": signature,
                            "logical_variables": len(build["graph"]["nodes"]),
                            "logical_couplers": len(build["graph"]["edges"]),
                            "attempt": attempt,
                            "minorminer_seed": seed,
                            "status": status,
                            "embedding_seconds": elapsed,
                            "physical_qubits": metrics["physical_qubits"] if metrics else "",
                            "chain_length_mean": metrics["chain_length_mean"] if metrics else "",
                            "chain_length_max": metrics["chain_length_max"] if metrics else "",
                            "error": error,
                            "selected": False,
                        }
                        attempt_rows.append(row)
                        atomic_write_csv(paths["embedding_attempts"], attempt_rows, EMBEDDING_FIELDS)
                        if embedding is not None and metrics is not None:
                            candidates.append(
                                {
                                    "attempt": attempt,
                                    "minorminer_seed": seed,
                                    "embedding": embedding,
                                    "metrics": metrics,
                                }
                            )
                    if not candidates:
                        raise RuntimeError(f"No embedding found for {binding_key}")
                    selected = min(candidates, key=embedding_sort_key)
                    payload["graphs"][signature] = {
                        "source_graph_hash": signature,
                        "logical_variables": len(build["graph"]["nodes"]),
                        "logical_couplers": len(build["graph"]["edges"]),
                        "selected_attempt": selected["attempt"],
                        "minorminer_seed": selected["minorminer_seed"],
                        "embedding": selected["embedding"],
                        "metrics": selected["metrics"],
                    }
                    for row in attempt_rows:
                        if (
                            row.get("source_graph_hash") == signature
                            and str(row.get("attempt")) == str(selected["attempt"])
                        ):
                            row["selected"] = True
                    atomic_write_csv(paths["embedding_attempts"], attempt_rows, EMBEDDING_FIELDS)
                    print(
                        f"[embed] selected {binding_key}: "
                        f"physical={selected['metrics']['physical_qubits']} "
                        f"max_chain={selected['metrics']['chain_length_max']}",
                        flush=True,
                    )
                atomic_write_json(paths["embeddings"], payload)
                del build
                gc.collect()

    assert_complete_embeddings(payload, target_seeds)
    atomic_write_json(paths["embeddings"], payload)
    print(f"Embedding stage complete: {len(payload['graphs'])} unique logical graphs")


def assert_complete_embeddings(payload: dict[str, Any], target_seeds: Iterable[int]) -> None:
    missing: list[str] = []
    for condition in CONDITIONS:
        for formulation in experiment.FORMULATIONS:
            for target_seed in target_seeds:
                key = f"{condition.key}|{formulation}|{target_seed}"
                signature = payload.get("bindings", {}).get(key)
                if not signature or signature not in payload.get("graphs", {}):
                    missing.append(key)
    if missing:
        raise RuntimeError(f"Missing selected embeddings for: {missing[:8]}")


def load_embeddings(paths: dict[str, Path], config: dict[str, Any], args: argparse.Namespace) -> dict[str, Any]:
    if not paths["embeddings"].exists():
        raise FileNotFoundError("Run --stage embed before QPU sampling")
    payload = json.loads(paths["embeddings"].read_text(encoding="utf-8"))
    if payload.get("run_config_hash") != config.get("run_config_hash"):
        raise RuntimeError("Embedding file configuration does not match the QPU run")
    assert_complete_embeddings(payload, (0,) + tuple(args.main_target_seed_values))
    return payload


def selected_embedding(
    payload: dict[str, Any], condition: Condition, formulation: str, target_seed: int
) -> tuple[str, dict[str, Any]]:
    key = f"{condition.key}|{formulation}|{target_seed}"
    signature = payload["bindings"][key]
    return signature, payload["graphs"][signature]


def gauge_flips(variables: Iterable[Any], gauge_seed: int) -> set[str]:
    flips: set[str] = set()
    for variable in variables:
        name = str(variable)
        digest = hashlib.sha256(f"{gauge_seed}|{name}".encode("utf-8")).digest()
        if digest[0] & 1:
            flips.add(name)
    return flips


def ungauged_binary_rows(sampleset: Any, flips: set[str]) -> list[tuple[dict[str, int], int, float | None]]:
    rows: list[tuple[dict[str, int], int, float | None]] = []
    for datum in sampleset.data():
        sample: dict[str, int] = {}
        for variable, value in dict(datum.sample).items():
            name = str(variable)
            spin = int(value)
            if name in flips:
                spin = -spin
            sample[name] = (spin + 1) // 2
        rows.append(
            (
                sample,
                int(getattr(datum, "num_occurrences", 1)),
                getattr(datum, "chain_break_fraction", None),
            )
        )
    return rows


def raw_records(rows: list[tuple[dict[str, int], int, float | None]]) -> dict[str, Any]:
    variables = sorted({variable for sample, _, _ in rows for variable in sample})
    return {
        "variables": variables,
        "records": [
            {
                "sample": [int(sample[variable]) for variable in variables],
                "num_occurrences": int(occurrence),
                "chain_break_fraction": (
                    None if chain_fraction is None else float(chain_fraction)
                ),
            }
            for sample, occurrence, chain_fraction in rows
        ],
    }


def evaluation_metrics(
    rows: list[tuple[dict[str, int], int, float | None]],
    *,
    build: dict[str, Any],
    condition: Condition,
    target_hash: list[int],
    elapsed: float,
) -> dict[str, Any]:
    metrics = evaluator.evaluate_samples(
        sample_rows=rows,
        build=build,
        lane_width=condition.lane_width,
        rounds=condition.rounds,
        round_schedule="last",
        first_round_index=None,
        iota_enabled=True,
        rate_bits=condition.rate_bits,
        message_bits=condition.message_bits,
        hash_bits=condition.hash_bits,
        target_hash=target_hash,
        elapsed=elapsed,
    )
    total_constraints = int(metrics["formulation_constraint_total"])
    divisor = float(build["normalization_divisor"])
    metrics["minimum_normalized_constraint_violation"] = (
        float(metrics["minimum_formulation_constraint_violations"]) / total_constraints
        if total_constraints else math.nan
    )
    metrics["mean_normalized_constraint_violation"] = (
        float(metrics["mean_formulation_constraint_violations"]) / total_constraints
        if total_constraints else math.nan
    )
    metrics["best_unnormalized_qubo_energy"] = float(metrics["best_energy"]) * divisor
    metrics["median_unnormalized_qubo_energy"] = float(metrics["median_energy"]) * divisor
    return metrics


def timing_value(info: dict[str, Any], key: str) -> Any:
    timing = info.get("timing", {}) if isinstance(info, dict) else {}
    return timing.get(key, "") if isinstance(timing, dict) else ""


def submission_id(
    *,
    stage: str,
    condition: Condition,
    formulation: str,
    target_seed: int,
    annealing_time: float,
    chain_multiplier: float,
    gauge_index: int,
) -> str:
    raw = (
        f"{stage}|{condition.key}|{formulation}|{target_seed}|"
        f"{annealing_time:g}|{chain_multiplier:g}|{gauge_index}"
    )
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:20]


def make_base_row(
    *,
    config: dict[str, Any],
    stage: str,
    condition: Condition,
    formulation: str,
    target_seed: int,
    message: list[int],
    target_hash: list[int],
    source_signature: str,
    graph_item: dict[str, Any],
    annealing_time: float,
    chain_multiplier: float,
    actual_chain_strength: float,
    gauge_index: int,
    gauge_seed: int,
    reads: int,
) -> dict[str, Any]:
    theta_formulation, chi_formulation = experiment.FORMULATIONS[formulation]
    metrics = graph_item["metrics"]
    return {
        "run_config_hash": config["run_config_hash"],
        "submission_id": submission_id(
            stage=stage,
            condition=condition,
            formulation=formulation,
            target_seed=target_seed,
            annealing_time=annealing_time,
            chain_multiplier=chain_multiplier,
            gauge_index=gauge_index,
        ),
        "stage": stage,
        "condition": condition.key,
        "lane_width": condition.lane_width,
        "state_width": condition.state_width,
        "rounds": condition.rounds,
        "rate_bits": condition.rate_bits,
        "capacity_bits": condition.capacity_bits,
        "message_bits": condition.message_bits,
        "hash_bits": condition.hash_bits,
        "target_seed": target_seed,
        "target_message": bits_to_str(message),
        "target_hash": bits_to_str(target_hash),
        "formulation": formulation,
        "formulation_label": FORMULATION_LABELS[formulation],
        "theta_formulation": theta_formulation,
        "chi_formulation": chi_formulation,
        "solver_id": config["solver_id"],
        "chip_id": config.get("chip_id", ""),
        "working_graph_hash": config["working_graph_hash"],
        "source_graph_hash": source_signature,
        "logical_variables": graph_item["logical_variables"],
        "logical_couplers": graph_item["logical_couplers"],
        "physical_qubits": metrics["physical_qubits"],
        "chain_length_mean": metrics["chain_length_mean"],
        "chain_length_max": metrics["chain_length_max"],
        "annealing_time_us": annealing_time,
        "chain_strength_multiplier": chain_multiplier,
        "actual_chain_strength": actual_chain_strength,
        "gauge_index": gauge_index,
        "gauge_seed": gauge_seed,
        "reads": reads,
        "auto_scale": True,
        "answer_mode": "raw",
        "submitted_at_utc": datetime.now(timezone.utc).isoformat(),
    }


def raw_output_path(
    paths: dict[str, Path],
    *,
    stage: str,
    condition: Condition,
    formulation: str,
    target_seed: int,
    annealing_time: float,
    chain_multiplier: float,
    gauge_index: int,
) -> Path:
    filename = (
        f"target_{target_seed}_ta_{annealing_time:g}_gamma_{chain_multiplier:g}_"
        f"gauge_{gauge_index}.json.gz"
    )
    return paths["raw"] / stage / condition.key / formulation / filename


def run_one_submission(
    *,
    args: argparse.Namespace,
    sampler: Any,
    config: dict[str, Any],
    paths: dict[str, Path],
    build: dict[str, Any],
    message: list[int],
    target_hash: list[int],
    condition: Condition,
    formulation: str,
    target_seed: int,
    source_signature: str,
    graph_item: dict[str, Any],
    stage: str,
    annealing_time: float,
    chain_multiplier: float,
    gauge_index: int,
) -> dict[str, Any]:
    import dimod
    from dwave.embedding import chain_breaks, embed_bqm, unembed_sampleset
    from dwave.embedding.chain_strength import uniform_torque_compensation

    source_binary = dimod.BinaryQuadraticModel.from_qubo(
        build["qubo"], offset=build["offset"]
    )
    source_spin = source_binary.change_vartype(dimod.SPIN, inplace=False)
    embedding = {
        str(variable): list(chain)
        for variable, chain in graph_item["embedding"].items()
    }
    actual_chain_strength = float(
        uniform_torque_compensation(
            source_spin,
            embedding=embedding,
            prefactor=chain_multiplier,
        )
    )
    gauge_seed = derive_seed(EXPERIMENT_ID, "gauge", args.seed, gauge_index)
    flips = gauge_flips(source_spin.variables, gauge_seed)
    gauged_spin = source_spin.copy()
    for variable in flips:
        gauged_spin.flip_variable(variable)

    base = make_base_row(
        config=config,
        stage=stage,
        condition=condition,
        formulation=formulation,
        target_seed=target_seed,
        message=message,
        target_hash=target_hash,
        source_signature=source_signature,
        graph_item=graph_item,
        annealing_time=annealing_time,
        chain_multiplier=chain_multiplier,
        actual_chain_strength=actual_chain_strength,
        gauge_index=gauge_index,
        gauge_seed=gauge_seed,
        reads=args.reads,
    )
    raw_path = raw_output_path(
        paths,
        stage=stage,
        condition=condition,
        formulation=formulation,
        target_seed=target_seed,
        annealing_time=annealing_time,
        chain_multiplier=chain_multiplier,
        gauge_index=gauge_index,
    )

    try:
        physical_bqm = embed_bqm(
            gauged_spin,
            embedding,
            sampler.adjacency,
            chain_strength=actual_chain_strength,
        )
        kwargs: dict[str, Any] = {
            "num_reads": args.reads,
            "annealing_time": annealing_time,
            "answer_mode": "raw",
            "auto_scale": True,
        }
        if "reduce_intersample_correlation" in sampler.parameters:
            kwargs["reduce_intersample_correlation"] = False
        if "label" in sampler.parameters:
            kwargs["label"] = (
                f"{stage} {condition.key} {FORMULATION_LABELS[formulation]} "
                f"t{target_seed} g{gauge_index}"
            )[:100]

        start = time.perf_counter()
        physical_sampleset = sampler.sample(physical_bqm, **kwargs)
        # DWaveSampler can return a future-backed SampleSet.  Resolve it before
        # stopping the wall-clock timer and before writing the checkpoint.
        resolve = getattr(physical_sampleset, "resolve", None)
        if callable(resolve):
            resolve()
        wallclock = time.perf_counter() - start
        majority_sampleset = unembed_sampleset(
            physical_sampleset,
            embedding,
            gauged_spin,
            chain_break_method=chain_breaks.majority_vote,
            chain_break_fraction=True,
        )
        minimize_sampleset = unembed_sampleset(
            physical_sampleset,
            embedding,
            gauged_spin,
            chain_break_method=chain_breaks.MinimizeEnergy(gauged_spin, embedding),
            chain_break_fraction=True,
        )
        majority_rows = ungauged_binary_rows(majority_sampleset, flips)
        minimize_rows = ungauged_binary_rows(minimize_sampleset, flips)
        majority_metrics = evaluation_metrics(
            majority_rows,
            build=build,
            condition=condition,
            target_hash=target_hash,
            elapsed=wallclock,
        )
        minimize_metrics = evaluation_metrics(
            minimize_rows,
            build=build,
            condition=condition,
            target_hash=target_hash,
            elapsed=wallclock,
        )
        info = jsonable(getattr(physical_sampleset, "info", {}) or {})
        raw_payload = {
            "metadata": base,
            "physical_sampleset_info": info,
            "gauge_flipped_variables": sorted(flips),
            "majority_vote": raw_records(majority_rows),
            "minimize_energy": raw_records(minimize_rows),
        }
        atomic_write_gzip_json(raw_path, raw_payload)

        base.update(
            {
                "status": "ok",
                "error": "",
                "wallclock_seconds": wallclock,
                "problem_id": info.get("problem_id", "") if isinstance(info, dict) else "",
                "qpu_access_time_us": timing_value(info, "qpu_access_time"),
                "qpu_programming_time_us": timing_value(info, "qpu_programming_time"),
                "qpu_sampling_time_us": timing_value(info, "qpu_sampling_time"),
                "total_occurrences": majority_metrics["total_occurrences"],
                "hash_valid_probability": majority_metrics["hash_valid_probability"],
                "qubo_feasible_probability": majority_metrics["qubo_feasible_probability"],
                "feasible_preimage_probability": majority_metrics["feasible_preimage_probability"],
                "minimum_hash_hamming_distance": majority_metrics["minimum_hash_hamming_distance"],
                "mean_hash_hamming_distance": majority_metrics["mean_hash_hamming_distance"],
                "minimum_formulation_constraint_violations": majority_metrics[
                    "minimum_formulation_constraint_violations"
                ],
                "mean_formulation_constraint_violations": majority_metrics[
                    "mean_formulation_constraint_violations"
                ],
                "formulation_constraint_total": majority_metrics["formulation_constraint_total"],
                "minimum_normalized_constraint_violation": majority_metrics[
                    "minimum_normalized_constraint_violation"
                ],
                "mean_normalized_constraint_violation": majority_metrics[
                    "mean_normalized_constraint_violation"
                ],
                "best_normalized_qubo_energy": majority_metrics["best_energy"],
                "median_normalized_qubo_energy": majority_metrics["median_energy"],
                "best_unnormalized_qubo_energy": majority_metrics[
                    "best_unnormalized_qubo_energy"
                ],
                "median_unnormalized_qubo_energy": majority_metrics[
                    "median_unnormalized_qubo_energy"
                ],
                "chain_break_fraction_mean": majority_metrics["chain_break_fraction_mean"],
                "chain_break_fraction_max": majority_metrics["chain_break_fraction_max"],
                "zero_chain_break_probability": majority_metrics["zero_chain_break_probability"],
                "minimize_energy_minimum_normalized_constraint_violation": minimize_metrics[
                    "minimum_normalized_constraint_violation"
                ],
                "minimize_energy_mean_normalized_constraint_violation": minimize_metrics[
                    "mean_normalized_constraint_violation"
                ],
                "minimize_energy_feasible_preimage_probability": minimize_metrics[
                    "feasible_preimage_probability"
                ],
                "normalization_divisor": build["normalization_divisor"],
                "raw_samples_path": str(raw_path.resolve()),
            }
        )
        return base
    except Exception as exc:
        base.update(
            {
                "status": "failed",
                "error": f"{type(exc).__name__}: {exc}",
                "raw_samples_path": str(raw_path.resolve()),
            }
        )
        return base


def successful_ids(rows: list[dict[str, Any]]) -> set[str]:
    return {
        str(row.get("submission_id"))
        for row in rows
        if str(row.get("status")) == "ok"
    }


def failed_ids(rows: list[dict[str, Any]]) -> set[str]:
    return {
        str(row.get("submission_id"))
        for row in rows
        if str(row.get("status")) == "failed"
    }


def checkpoint_run_row(paths: dict[str, Path], rows: list[dict[str, Any]], row: dict[str, Any]) -> None:
    rows.append(row)
    latest: dict[str, dict[str, Any]] = {}
    for item in rows:
        latest[str(item.get("submission_id"))] = item
    rows[:] = list(latest.values())
    atomic_write_csv(paths["runs"], rows, RUN_FIELDS)


def should_run(
    sub_id: str,
    rows: list[dict[str, Any]],
    *,
    retry_failed: bool,
) -> bool:
    if sub_id in successful_ids(rows):
        return False
    if sub_id in failed_ids(rows) and not retry_failed:
        return False
    return True


def run_submission_grid(
    *,
    args: argparse.Namespace,
    sampler: Any,
    config: dict[str, Any],
    paths: dict[str, Path],
    embeddings: dict[str, Any],
    stage: str,
    condition: Condition,
    formulation: str,
    target_seed: int,
    annealing_times: Iterable[float],
    chain_multipliers: Iterable[float],
    gauge_count: int,
) -> None:
    rows = read_csv(paths["runs"])
    build, message, target_hash = build_instance(condition, formulation, target_seed, args)
    signature, graph_item = selected_embedding(
        embeddings, condition, formulation, target_seed
    )
    observed_signature = source_graph_hash(build)
    if observed_signature != signature:
        raise RuntimeError(
            f"Logical graph changed for {condition.key}/{formulation}/target {target_seed}"
        )

    for annealing_time in annealing_times:
        for chain_multiplier in chain_multipliers:
            for gauge_index in range(gauge_count):
                sub_id = submission_id(
                    stage=stage,
                    condition=condition,
                    formulation=formulation,
                    target_seed=target_seed,
                    annealing_time=annealing_time,
                    chain_multiplier=chain_multiplier,
                    gauge_index=gauge_index,
                )
                if not should_run(sub_id, rows, retry_failed=args.retry_failed):
                    print(f"[{stage}] skip checkpointed {sub_id}", flush=True)
                    continue
                print(
                    f"[{stage}] {condition.key} {FORMULATION_LABELS[formulation]} "
                    f"target={target_seed} ta={annealing_time:g} "
                    f"gamma={chain_multiplier:g} gauge={gauge_index}",
                    flush=True,
                )
                row = run_one_submission(
                    args=args,
                    sampler=sampler,
                    config=config,
                    paths=paths,
                    build=build,
                    message=message,
                    target_hash=target_hash,
                    condition=condition,
                    formulation=formulation,
                    target_seed=target_seed,
                    source_signature=signature,
                    graph_item=graph_item,
                    stage=stage,
                    annealing_time=annealing_time,
                    chain_multiplier=chain_multiplier,
                    gauge_index=gauge_index,
                )
                checkpoint_run_row(paths, rows, row)
                if row["status"] != "ok":
                    print(f"[{stage}] FAILED: {row['error']}", flush=True)
    del build
    gc.collect()


def complete_rows_for_group(
    rows: list[dict[str, str]],
    *,
    stage: str,
    condition: str,
    formulation: str | None,
    field: str,
    value: float,
    expected: int,
) -> list[dict[str, str]]:
    selected = [
        row
        for row in rows
        if row.get("stage") == stage
        and row.get("status") == "ok"
        and row.get("condition") == condition
        and (formulation is None or row.get("formulation") == formulation)
        and math.isclose(float(row[field]), value)
    ]
    if len(selected) != expected:
        raise RuntimeError(
            f"Incomplete {stage} results for {condition}/{formulation or 'all'} "
            f"{field}={value}: expected {expected}, found {len(selected)}"
        )
    return selected


def choose_annealing_time(
    args: argparse.Namespace, paths: dict[str, Path], config: dict[str, Any]
) -> float:
    rows = read_csv(paths["runs"])
    scored: list[tuple[float, float, float]] = []
    for annealing_time in args.annealing_time_values:
        group = complete_rows_for_group(
            rows,
            stage="anneal_pilot",
            condition="Q4",
            formulation=None,
            field="annealing_time_us",
            value=annealing_time,
            expected=len(experiment.FORMULATIONS) * args.pilot_gauges,
        )
        violations = [float(row["mean_normalized_constraint_violation"]) for row in group]
        score = statistics.median(violations)
        scored.append((score, abs(math.log2(annealing_time / 20.0)), annealing_time))
    _, _, selected = min(scored)

    payload = read_parameters(paths, config)
    payload["annealing_time_us"] = selected
    payload["annealing_time_selection"] = [
        {"median_mean_normalized_constraint_violation": score, "annealing_time_us": value}
        for score, _, value in scored
    ]
    atomic_write_json(paths["parameters"], payload)
    print(f"Selected global annealing time: {selected:g} us")
    return selected


def read_parameters(paths: dict[str, Path], config: dict[str, Any]) -> dict[str, Any]:
    if paths["parameters"].exists():
        payload = json.loads(paths["parameters"].read_text(encoding="utf-8"))
        if payload.get("run_config_hash") != config.get("run_config_hash"):
            raise RuntimeError("Selected-parameter file belongs to another run")
        return payload
    return {"run_config_hash": config["run_config_hash"], "chain_strength_multipliers": {}}


def choose_chain_strengths(
    args: argparse.Namespace, paths: dict[str, Path], config: dict[str, Any]
) -> dict[str, float]:
    rows = read_csv(paths["runs"])
    selections: dict[str, float] = {}
    diagnostics: dict[str, list[dict[str, float]]] = {}
    for condition in CONDITIONS:
        for formulation in experiment.FORMULATIONS:
            key = f"{condition.key}|{formulation}"
            scored: list[tuple[float, float, float, float]] = []
            diagnostics[key] = []
            for multiplier in args.chain_multiplier_values:
                group = complete_rows_for_group(
                    rows,
                    stage="chain_pilot",
                    condition=condition.key,
                    formulation=formulation,
                    field="chain_strength_multiplier",
                    value=multiplier,
                    expected=args.pilot_gauges,
                )
                violation = statistics.median(
                    float(row["mean_normalized_constraint_violation"]) for row in group
                )
                chain_break = statistics.median(
                    float(row["chain_break_fraction_mean"]) for row in group
                )
                preference = abs(math.log2(multiplier))
                scored.append((violation, chain_break, preference, multiplier))
                diagnostics[key].append(
                    {
                        "multiplier": multiplier,
                        "median_mean_normalized_constraint_violation": violation,
                        "median_chain_break_fraction": chain_break,
                    }
                )
            selections[key] = min(scored)[3]

    payload = read_parameters(paths, config)
    payload["chain_strength_multipliers"] = selections
    payload["chain_strength_selection"] = diagnostics
    atomic_write_json(paths["parameters"], payload)
    print("Selected chain-strength multipliers:")
    for key, value in sorted(selections.items()):
        print(f"  {key}: {value:g}")
    return selections


def require_qpu_confirmation(args: argparse.Namespace) -> None:
    if not args.confirm_qpu:
        raise SystemExit(
            "This stage submits paid QPU jobs. Re-run with --confirm-qpu after checking "
            "the solver, output directory, and experiment parameters."
        )


def run_anneal_pilot(
    args: argparse.Namespace,
    sampler: Any,
    config: dict[str, Any],
    paths: dict[str, Path],
    embeddings: dict[str, Any],
) -> None:
    require_qpu_confirmation(args)
    condition = CONDITION_BY_KEY["Q4"]
    for formulation in experiment.FORMULATIONS:
        run_submission_grid(
            args=args,
            sampler=sampler,
            config=config,
            paths=paths,
            embeddings=embeddings,
            stage="anneal_pilot",
            condition=condition,
            formulation=formulation,
            target_seed=0,
            annealing_times=args.annealing_time_values,
            chain_multipliers=(1.0,),
            gauge_count=args.pilot_gauges,
        )
    choose_annealing_time(args, paths, config)


def selected_global_annealing_time(
    paths: dict[str, Path], config: dict[str, Any]
) -> float:
    payload = read_parameters(paths, config)
    if "annealing_time_us" not in payload:
        raise RuntimeError("Run the anneal-pilot stage first")
    return float(payload["annealing_time_us"])


def run_chain_pilot(
    args: argparse.Namespace,
    sampler: Any,
    config: dict[str, Any],
    paths: dict[str, Path],
    embeddings: dict[str, Any],
) -> None:
    require_qpu_confirmation(args)
    annealing_time = selected_global_annealing_time(paths, config)
    for condition in CONDITIONS:
        for formulation in experiment.FORMULATIONS:
            run_submission_grid(
                args=args,
                sampler=sampler,
                config=config,
                paths=paths,
                embeddings=embeddings,
                stage="chain_pilot",
                condition=condition,
                formulation=formulation,
                target_seed=0,
                annealing_times=(annealing_time,),
                chain_multipliers=args.chain_multiplier_values,
                gauge_count=args.pilot_gauges,
            )
    choose_chain_strengths(args, paths, config)


def selected_chain_strengths(paths: dict[str, Path], config: dict[str, Any]) -> dict[str, float]:
    payload = read_parameters(paths, config)
    values = payload.get("chain_strength_multipliers", {})
    expected = {
        f"{condition.key}|{formulation}"
        for condition in CONDITIONS
        for formulation in experiment.FORMULATIONS
    }
    if set(values) != expected:
        raise RuntimeError("Run the complete chain-pilot stage before main")
    return {str(key): float(value) for key, value in values.items()}


def run_main(
    args: argparse.Namespace,
    sampler: Any,
    config: dict[str, Any],
    paths: dict[str, Path],
    embeddings: dict[str, Any],
) -> None:
    require_qpu_confirmation(args)
    annealing_time = selected_global_annealing_time(paths, config)
    chain_strengths = selected_chain_strengths(paths, config)
    for condition in CONDITIONS:
        for target_seed in args.main_target_seed_values:
            # Interleave formulation order deterministically to reduce order bias.
            formulations = list(experiment.FORMULATIONS)
            shift = derive_seed(EXPERIMENT_ID, "order", args.seed, condition.key, target_seed) % len(formulations)
            formulations = formulations[shift:] + formulations[:shift]
            for formulation in formulations:
                run_submission_grid(
                    args=args,
                    sampler=sampler,
                    config=config,
                    paths=paths,
                    embeddings=embeddings,
                    stage="main",
                    condition=condition,
                    formulation=formulation,
                    target_seed=target_seed,
                    annealing_times=(annealing_time,),
                    chain_multipliers=(chain_strengths[f"{condition.key}|{formulation}"],),
                    gauge_count=args.main_gauges,
                )


def print_status(args: argparse.Namespace, paths: dict[str, Path]) -> None:
    rows = read_csv(paths["runs"])
    print(f"Output: {args.out_dir.resolve()}")
    print(f"Config: {'present' if paths['config'].exists() else 'missing'}")
    print(f"Embeddings: {'present' if paths['embeddings'].exists() else 'missing'}")
    print(f"Selected parameters: {'present' if paths['parameters'].exists() else 'missing'}")
    for stage, expected in (
        ("anneal_pilot", 4 * len(args.annealing_time_values) * args.pilot_gauges),
        (
            "chain_pilot",
            len(CONDITIONS)
            * len(experiment.FORMULATIONS)
            * len(args.chain_multiplier_values)
            * args.pilot_gauges,
        ),
        (
            "main",
            len(CONDITIONS)
            * len(experiment.FORMULATIONS)
            * len(args.main_target_seed_values)
            * args.main_gauges,
        ),
    ):
        stage_rows = [row for row in rows if row.get("stage") == stage]
        ok = sum(row.get("status") == "ok" for row in stage_rows)
        failed = sum(row.get("status") == "failed" for row in stage_rows)
        print(f"{stage}: {ok}/{expected} successful, {failed} failed")
    qpu_access = sum(
        float(row["qpu_access_time_us"])
        for row in rows
        if row.get("status") == "ok" and row.get("qpu_access_time_us")
    )
    if qpu_access:
        print(f"Recorded QPU access time: {qpu_access / 1_000_000:.3f} s")


def self_test(args: argparse.Namespace) -> None:
    expected = {
        "Q1": (1, 1, 17, 4, 4),
        "Q2": (1, 2, 17, 4, 4),
        "Q3": (2, 1, 34, 8, 8),
        "Q4": (2, 2, 34, 8, 8),
    }
    for condition in CONDITIONS:
        observed = (
            condition.lane_width,
            condition.rounds,
            condition.rate_bits,
            condition.message_bits,
            condition.hash_bits,
        )
        if observed != expected[condition.key]:
            raise AssertionError(f"Condition mismatch: {condition.key} {observed}")
    for formulation in experiment.FORMULATIONS:
        build, message, target_hash = build_instance(CONDITION_BY_KEY["Q1"], formulation, 0, args)
        if len(message) != 4 or len(target_hash) != 4 or not build["qubo"]:
            raise AssertionError(f"Q1 build failed semantic checks for {formulation}")

    try:
        import dimod
    except ModuleNotFoundError as exc:
        raise SystemExit("Self-test requires Ocean: python -m pip install dwave-ocean-sdk") from exc
    bqm = dimod.BinaryQuadraticModel.from_qubo({("x", "x"): 1.0, ("x", "y"): -2.0})
    spin = bqm.change_vartype(dimod.SPIN, inplace=False)
    flips = gauge_flips(spin.variables, 12345)
    transformed = spin.copy()
    for variable in flips:
        transformed.flip_variable(variable)
    for x in (-1, 1):
        for y in (-1, 1):
            original = {"x": x, "y": y}
            gauged = {
                name: (-value if name in flips else value)
                for name, value in original.items()
            }
            if not math.isclose(spin.energy(original), transformed.energy(gauged)):
                raise AssertionError("Gauge transform does not preserve energy")
    print("Self-test passed: Q1-Q4, four formulations, and deterministic gauges.")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--stage",
        choices=["self-test", "embed", "anneal-pilot", "chain-pilot", "main", "status"],
        required=True,
    )
    parser.add_argument("--solver", default="", help="Exact D-Wave solver ID; saved and locked after embed")
    parser.add_argument(
        "--topology-type",
        choices=["pegasus", "zephyr"],
        default=None,
        help="Feature selection used only when --solver is omitted on the first run",
    )
    parser.add_argument("--main-target-seeds", default="1:5")
    parser.add_argument("--embedding-seeds", type=int, default=20)
    parser.add_argument("--embedding-timeout", type=int, default=60)
    parser.add_argument("--annealing-times", default="5,20,100")
    parser.add_argument("--chain-strength-multipliers", default="0.5,1,2")
    parser.add_argument("--pilot-gauges", type=int, default=2)
    parser.add_argument("--main-gauges", type=int, default=4)
    parser.add_argument("--reads", type=int, default=250)
    parser.add_argument("--seed", type=int, default=20260719)
    parser.add_argument("--and-penalty-weight", type=float, default=6.0)
    parser.add_argument("--chi-penalty-weight", type=float, default=1.0)
    parser.add_argument("--xor-penalty-weight", type=float, default=1.0)
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path(__file__).resolve().parents[2] / "data" / "qpu" / "raw" / "new_runs" / "keccak_QPU",
    )
    parser.add_argument("--confirm-qpu", action="store_true")
    parser.add_argument("--retry-failed", action="store_true")
    args = parser.parse_args()
    args.main_target_seed_values = parse_int_values(args.main_target_seeds)
    args.annealing_time_values = parse_float_values(args.annealing_times)
    args.chain_multiplier_values = parse_float_values(args.chain_strength_multipliers)
    if 0 in args.main_target_seed_values:
        raise ValueError("Target seed 0 is reserved for pilot tuning; use held-out main seeds")
    if args.embedding_seeds < 1 or args.embedding_timeout < 1:
        raise ValueError("Embedding seeds and timeout must be positive")
    if args.pilot_gauges < 1 or args.main_gauges < 1 or args.reads < 1:
        raise ValueError("Gauge counts and reads must be positive")
    if any(value <= 0 for value in args.annealing_time_values):
        raise ValueError("Annealing times must be positive")
    if any(value <= 0 for value in args.chain_multiplier_values):
        raise ValueError("Chain-strength multipliers must be positive")
    return args


def main() -> None:
    args = parse_args()
    args.out_dir = args.out_dir.expanduser().resolve()
    paths = paths_for(args.out_dir)
    if args.stage == "self-test":
        self_test(args)
        return
    if args.stage == "status":
        print_status(args, paths)
        return

    args.out_dir.mkdir(parents=True, exist_ok=True)
    sampler, config = connect_sampler(args, paths)
    print(
        f"Solver: {config['solver_id']} | working qubits={config['working_nodes']} "
        f"edges={config['working_edges']}",
        flush=True,
    )
    if args.stage == "embed":
        run_embedding_stage(args, sampler, config, paths)
        return

    embeddings = load_embeddings(paths, config, args)
    if args.stage == "anneal-pilot":
        run_anneal_pilot(args, sampler, config, paths, embeddings)
    elif args.stage == "chain-pilot":
        run_chain_pilot(args, sampler, config, paths, embeddings)
    elif args.stage == "main":
        run_main(args, sampler, config, paths, embeddings)


if __name__ == "__main__":
    main()
