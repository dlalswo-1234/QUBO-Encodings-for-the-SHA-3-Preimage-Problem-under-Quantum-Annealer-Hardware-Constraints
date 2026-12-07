#!/usr/bin/env python3
"""Run logical and embedded SA for successful state-width embeddings.

This is a second-stage benchmark. It reads the selected-embedding summaries
created by run_state_width_iota_embedding.py, deterministically reproduces each
successful selected embedding, samples the logical and physical BQMs with
Neal SA, and verifies candidate messages with the same iota-enabled forward
function used to construct the target.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import csv
import hashlib
import json
import math
import os
import statistics
import sys
import time
from concurrent.futures.process import BrokenProcessPool
from pathlib import Path
from typing import Any, Iterable

import run_state_width_iota_embedding as state_bench


EXPERIMENT_ID = "R3_state_width_iota_preimage_sa"
DEFAULT_INPUT_DIR = (
    Path(__file__).resolve().parents[2] / "data" / "classic" / "raw" / "new_runs" / "R3_state_width_iota_full"
)

SA_FIELDS = [
    "sa_run_config_hash",
    "source_run_config_hash",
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
    "stage",
    "topology",
    "selected_embedding_seed",
    "embedding_reproduced",
    "embedding_reproduction_match",
    "unembedding_method",
    "chain_strength_multiplier",
    "problem_reference_scale",
    "actual_chain_strength",
    "reads",
    "sweeps",
    "sampler_seed",
    "sampling_succeeded",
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
    "solve_seconds",
    "error",
]

FAILURE_FIELDS = [
    "sa_run_config_hash",
    "source_run_config_hash",
    "experiment_id",
    "state_width",
    "lane_width",
    "rounds",
    "target_seed",
    "formulation",
    "stage",
    "topology",
    "selected_embedding_seed",
    "chain_strength_multiplier",
    "error_type",
    "error_message",
]

SA_KEY_FIELDS = (
    "sa_run_config_hash",
    "state_width",
    "rounds",
    "target_seed",
    "formulation",
    "stage",
    "topology",
    "selected_embedding_seed",
    "chain_strength_multiplier",
    "unembedding_method",
)


def parse_float_values(spec: str) -> tuple[float, ...]:
    values = tuple(
        sorted({float(token.strip()) for token in spec.split(",") if token.strip()})
    )
    if not values or any(value <= 0 for value in values):
        raise ValueError("Chain strengths must contain positive values")
    return values


def boolish(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    return str(value).strip().lower() in {"1", "true", "yes"}


def bits_from_str(value: str) -> list[int]:
    bits = [int(char) for char in str(value).strip()]
    if any(bit not in (0, 1) for bit in bits):
        raise ValueError(f"Invalid bit string: {value!r}")
    return bits


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def atomic_write_csv(
    path: Path,
    rows: list[dict[str, Any]],
    fields: list[str],
) -> None:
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


def dedupe(
    rows: list[dict[str, Any]],
    key_fields: tuple[str, ...],
) -> list[dict[str, Any]]:
    output: dict[tuple[str, ...], dict[str, Any]] = {}
    for row in rows:
        key = tuple(str(row.get(field, "")) for field in key_fields)
        output[key] = row
    return list(output.values())


def weighted_mean(values: list[tuple[float, int]]) -> float | None:
    total = sum(weight for _, weight in values)
    if total == 0:
        return None
    return sum(value * weight for value, weight in values) / total


def weighted_median(values: list[tuple[float, int]]) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    total = sum(weight for _, weight in ordered)
    threshold = total / 2
    cumulative = 0
    for value, weight in ordered:
        cumulative += weight
        if cumulative >= threshold:
            return value
    return ordered[-1][0]


def tts99(probability: float, elapsed: float, reads: int) -> float | None:
    if probability <= 0 or reads <= 0:
        return None
    if probability >= 1:
        repeats = 1.0
    else:
        repeats = math.log(1 - 0.99) / math.log(1 - probability)
    return elapsed / reads * repeats


def qubo_energy(
    qubo: dict[tuple[str, str], float],
    sample: dict[str, int],
    offset: float,
) -> float:
    energy = float(offset)
    for (left, right), coefficient in qubo.items():
        energy += (
            float(coefficient)
            * int(sample.get(left, 0))
            * int(sample.get(right, 0))
        )
    return energy


def formulation_constraint_violations(
    constraints: list[dict[str, Any]],
    assignment: dict[str, int],
) -> tuple[int, int]:
    violations = 0
    missing_relations = 0

    def values(names: Iterable[str]) -> list[int] | None:
        names_list = list(names)
        if any(name not in assignment for name in names_list):
            return None
        return [int(assignment[name]) & 1 for name in names_list]

    for constraint in constraints:
        kind = constraint["type"]
        if kind == "xor":
            observed = values(constraint["variables"])
            if observed is None:
                missing_relations += 1
                violations += 1
                continue
            parity = int(constraint["constant"]) & 1
            for value in observed:
                parity ^= value
            violations += int(parity != 0)
        elif kind == "and":
            observed = values(
                [
                    constraint["left"],
                    constraint["right"],
                    constraint["product"],
                ]
            )
            if observed is None:
                missing_relations += 1
                violations += 1
                continue
            left, right, product = observed
            violations += int(product != (left & right))
        elif kind == "chi_truth":
            observed = values(
                [
                    constraint["a"],
                    constraint["b"],
                    constraint["c"],
                    constraint["y"],
                ]
            )
            if observed is None:
                missing_relations += 1
                violations += 1
                continue
            a, b, c, output = observed
            expected = a ^ ((b ^ 1) & c)
            violations += int(output != expected)
        else:
            raise ValueError(f"Unknown formulation constraint type: {kind}")
    return violations, missing_relations


def evaluate_samples(
    *,
    sample_rows: Iterable[tuple[dict[str, int], int, float | None]],
    build: dict[str, Any],
    lane_width: int,
    rounds: int,
    round_schedule: str,
    first_round_index: int | None,
    iota_enabled: bool,
    rate_bits: int,
    message_bits: int,
    hash_bits: int,
    target_hash: list[int],
    elapsed: float,
) -> dict[str, Any]:
    builder_class = state_bench.builder_for_lane_width(lane_width)
    total = 0
    hash_valid = 0
    qubo_feasible = 0
    feasible_preimage = 0
    hash_valid_messages: set[str] = set()
    feasible_messages: set[str] = set()
    hamming_values: list[tuple[float, int]] = []
    violation_values: list[tuple[float, int]] = []
    energies: list[tuple[float, int]] = []
    chain_values: list[tuple[float, int]] = []
    chain_max: float | None = None
    zero_chain = 0
    minimum_hamming: int | None = None
    minimum_violations: int | None = None
    best_energy: float | None = None

    for sample, occurrence, chain_break_fraction in sample_rows:
        occurrence = int(occurrence)
        total += occurrence
        assignment = {str(key): int(value) for key, value in sample.items()}
        assignment.update(
            {str(key): int(value) for key, value in build["fixed_values"].items()}
        )
        required = [f"m_{index}" for index in range(message_bits)]
        missing_message = [name for name in required if name not in assignment]
        if missing_message:
            digest = []
            distance = hash_bits
            message = []
            is_hash_valid = False
        else:
            message = [assignment[name] & 1 for name in required]
            digest = state_bench.forward_hash_bits_iota(
                message,
                builder_class=builder_class,
                hash_bits=hash_bits,
                rounds=rounds,
                rate_bits=rate_bits,
                iota_enabled=iota_enabled,
                round_schedule=round_schedule,
                first_round_index=first_round_index,
            )
            distance = sum(
                int(left != right) for left, right in zip(digest, target_hash)
            )
            is_hash_valid = distance == 0

        violations, missing_relations = formulation_constraint_violations(
            build["builder"].constraints,
            assignment,
        )
        is_qubo_feasible = violations == 0 and missing_relations == 0
        is_feasible_preimage = is_hash_valid and is_qubo_feasible
        message_string = state_bench.bits_to_str(message) if message else ""
        if is_hash_valid:
            hash_valid += occurrence
            hash_valid_messages.add(message_string)
        if is_qubo_feasible:
            qubo_feasible += occurrence
        if is_feasible_preimage:
            feasible_preimage += occurrence
            feasible_messages.add(message_string)

        energy = qubo_energy(build["qubo"], assignment, build["offset"])
        energies.append((energy, occurrence))
        hamming_values.append((float(distance), occurrence))
        violation_values.append((float(violations), occurrence))
        best_energy = energy if best_energy is None else min(best_energy, energy)
        minimum_hamming = (
            distance if minimum_hamming is None else min(minimum_hamming, distance)
        )
        minimum_violations = (
            violations
            if minimum_violations is None
            else min(minimum_violations, violations)
        )
        if chain_break_fraction is not None:
            fraction = float(chain_break_fraction)
            chain_values.append((fraction, occurrence))
            chain_max = fraction if chain_max is None else max(chain_max, fraction)
            if fraction == 0:
                zero_chain += occurrence

    hash_probability = hash_valid / total if total else 0.0
    qubo_probability = qubo_feasible / total if total else 0.0
    feasible_probability = feasible_preimage / total if total else 0.0
    random_probability = 2.0 ** (-hash_bits)
    return {
        "sampling_succeeded": total > 0,
        "total_occurrences": total,
        "hash_valid_probability": hash_probability,
        "qubo_feasible_probability": qubo_probability,
        "feasible_preimage_probability": feasible_probability,
        "hash_valid_success_any": hash_valid > 0,
        "qubo_feasible_success_any": qubo_feasible > 0,
        "feasible_preimage_success_any": feasible_preimage > 0,
        "distinct_hash_valid_messages": len(hash_valid_messages),
        "distinct_feasible_preimages": len(feasible_messages),
        "minimum_hash_hamming_distance": minimum_hamming,
        "mean_hash_hamming_distance": weighted_mean(hamming_values),
        "minimum_formulation_constraint_violations": minimum_violations,
        "mean_formulation_constraint_violations": weighted_mean(violation_values),
        "formulation_constraint_total": len(build["builder"].constraints),
        "best_energy": best_energy,
        "median_energy": weighted_median(energies),
        "chain_break_fraction_mean": weighted_mean(chain_values),
        "chain_break_fraction_max": chain_max,
        "zero_chain_break_probability": (
            zero_chain / total if chain_values and total else None
        ),
        "random_hash_valid_probability": random_probability,
        "hash_valid_enrichment": hash_probability / random_probability,
        "sa_wallclock_tts99_feasible_preimage_seconds": tts99(
            feasible_probability,
            elapsed,
            total,
        ),
    }


def common_row(
    *,
    context: dict[str, Any],
    stage: str,
    topology: str,
    embedding_seed: int | str,
    reproduction_match: bool | str,
    chain_multiplier: float | str,
    reference_scale: float | str,
    actual_chain_strength: float | str,
    sampler_seed: int,
    metrics: dict[str, Any],
    elapsed: float,
    error: str,
) -> dict[str, Any]:
    source = context["source"]
    row = {
        "sa_run_config_hash": context["sa_run_config_hash"],
        "source_run_config_hash": source["run_config_hash"],
        "experiment_id": EXPERIMENT_ID,
        "state_width": source["state_width"],
        "lane_width": source["lane_width"],
        "model_label": source["model_label"],
        "rounds": source["rounds"],
        "round_schedule": source["round_schedule"],
        "first_round_index": source["first_round_index"],
        "iota_enabled": source["iota_enabled"],
        "rate_bits": source["rate_bits"],
        "message_bits": source["message_bits"],
        "hash_bits": source["hash_bits"],
        "target_seed": source["target_seed"],
        "target_message": source["target_message"],
        "target_hash": source["target_hash"],
        "formulation": source["formulation"],
        "stage": stage,
        "topology": topology,
        "selected_embedding_seed": embedding_seed,
        "embedding_reproduced": stage == "embedded_sa",
        "embedding_reproduction_match": reproduction_match,
        "unembedding_method": (
            "ocean_minimize_energy" if stage == "embedded_sa" else ""
        ),
        "chain_strength_multiplier": chain_multiplier,
        "problem_reference_scale": reference_scale,
        "actual_chain_strength": actual_chain_strength,
        "reads": context["reads"],
        "sweeps": context["sweeps"],
        "sampler_seed": sampler_seed,
        "solve_seconds": elapsed,
        "error": error,
    }
    row.update(metrics)
    return row


def build_from_source(
    source: dict[str, str],
    source_config: dict[str, Any],
) -> dict[str, Any]:
    arguments = source_config["arguments"]
    lane_width = int(source["lane_width"])
    return state_bench.build_fixed_hash_qubo(
        builder_class=state_bench.builder_for_lane_width(lane_width),
        formulation=source["formulation"],
        target_hash=bits_from_str(source["target_hash"]),
        message_bits=int(source["message_bits"]),
        hash_bits=int(source["hash_bits"]),
        rounds=int(source["rounds"]),
        rate_bits=int(source["rate_bits"]),
        iota_enabled=boolish(source["iota_enabled"]),
        round_schedule=source["round_schedule"],
        first_round_index=arguments.get("first_round_index"),
        and_penalty_weight=float(arguments["and_penalty_weight"]),
        chi_penalty_weight=float(arguments["chi_penalty_weight"]),
        xor_penalty_weight=float(arguments["xor_penalty_weight"]),
        normalize_coefficients=bool(arguments["normalize_coefficients"]),
        prune_final_nonhash=bool(arguments["prune_final_nonhash"]),
    )


def sample_rows_from_sampleset(
    sampleset: Any,
) -> Iterable[tuple[dict[str, int], int, float | None]]:
    for datum in sampleset.data():
        yield (
            dict(datum.sample),
            int(getattr(datum, "num_occurrences", 1)),
            getattr(datum, "chain_break_fraction", None),
        )


_WORKER_CONTEXT: dict[str, Any] = {}


def initialize_worker(context: dict[str, Any]) -> None:
    global _WORKER_CONTEXT
    _WORKER_CONTEXT = context


def condition_key(source: dict[str, str]) -> tuple[int, int, int, str]:
    return (
        int(source["state_width"]),
        int(source["rounds"]),
        int(source["target_seed"]),
        source["formulation"],
    )


def run_condition(payload: dict[str, Any]) -> dict[str, Any]:
    import dimod
    import neal
    from dwave.embedding import chain_breaks, embed_bqm, unembed_sampleset

    source = payload["source"]
    summaries = payload["summaries"]
    completed_keys = {tuple(item) for item in payload["completed_keys"]}
    source_config = _WORKER_CONTEXT["source_config"]
    topologies = _WORKER_CONTEXT["topologies"]
    chain_strengths = tuple(_WORKER_CONTEXT["chain_strengths"])
    reads = int(_WORKER_CONTEXT["reads"])
    sweeps = int(_WORKER_CONTEXT["sweeps"])
    global_seed = int(_WORKER_CONTEXT["seed"])
    sa_run_hash = _WORKER_CONTEXT["sa_run_config_hash"]
    run_logical = bool(_WORKER_CONTEXT["run_logical_sa"])
    rows: list[dict[str, Any]] = []
    failures: list[dict[str, Any]] = []

    context = {
        "source": source,
        "sa_run_config_hash": sa_run_hash,
        "reads": reads,
        "sweeps": sweeps,
    }
    try:
        build = build_from_source(source, source_config)
    except Exception as exc:
        failures.append(
            {
                "sa_run_config_hash": sa_run_hash,
                "source_run_config_hash": source["run_config_hash"],
                "experiment_id": EXPERIMENT_ID,
                "state_width": source["state_width"],
                "lane_width": source["lane_width"],
                "rounds": source["rounds"],
                "target_seed": source["target_seed"],
                "formulation": source["formulation"],
                "stage": "build",
                "topology": "",
                "selected_embedding_seed": "",
                "chain_strength_multiplier": "",
                "error_type": type(exc).__name__,
                "error_message": str(exc),
            }
        )
        return {"rows": rows, "failures": failures}

    common_eval = {
        "build": build,
        "lane_width": int(source["lane_width"]),
        "rounds": int(source["rounds"]),
        "round_schedule": source["round_schedule"],
        "first_round_index": source_config["arguments"].get("first_round_index"),
        "iota_enabled": boolish(source["iota_enabled"]),
        "rate_bits": int(source["rate_bits"]),
        "message_bits": int(source["message_bits"]),
        "hash_bits": int(source["hash_bits"]),
        "target_hash": bits_from_str(source["target_hash"]),
    }

    logical_key = (
        sa_run_hash,
        str(source["state_width"]),
        str(source["rounds"]),
        str(source["target_seed"]),
        source["formulation"],
        "logical_sa",
        "logical",
        "",
        "",
        "",
    )
    if run_logical and logical_key not in completed_keys:
        sampler_seed = (
            global_seed
            + 2_000_003 * int(source["target_seed"])
            + 1_009 * int(source["rounds"])
        )
        try:
            start = time.perf_counter()
            sampleset = neal.SimulatedAnnealingSampler().sample_qubo(
                build["qubo"],
                num_reads=reads,
                num_sweeps=sweeps,
                seed=sampler_seed,
            )
            elapsed = time.perf_counter() - start
            metrics = evaluate_samples(
                sample_rows=sample_rows_from_sampleset(sampleset),
                elapsed=elapsed,
                **common_eval,
            )
            rows.append(
                common_row(
                    context=context,
                    stage="logical_sa",
                    topology="logical",
                    embedding_seed="",
                    reproduction_match="",
                    chain_multiplier="",
                    reference_scale="",
                    actual_chain_strength="",
                    sampler_seed=sampler_seed,
                    metrics=metrics,
                    elapsed=elapsed,
                    error="",
                )
            )
        except Exception as exc:
            failures.append(
                {
                    "sa_run_config_hash": sa_run_hash,
                    "source_run_config_hash": source["run_config_hash"],
                    "experiment_id": EXPERIMENT_ID,
                    "state_width": source["state_width"],
                    "lane_width": source["lane_width"],
                    "rounds": source["rounds"],
                    "target_seed": source["target_seed"],
                    "formulation": source["formulation"],
                    "stage": "logical_sa",
                    "topology": "logical",
                    "selected_embedding_seed": "",
                    "chain_strength_multiplier": "",
                    "error_type": type(exc).__name__,
                    "error_message": str(exc),
                }
            )

    source_bqm = dimod.BinaryQuadraticModel.from_qubo(
        build["qubo"],
        offset=build["offset"],
    )
    reference_scale = max(
        (abs(float(value)) for value in build["qubo"].values()),
        default=0.0,
    )
    source_arguments = source_config["arguments"]
    topology_order = list(source_arguments["topologies"])

    for summary in summaries:
        topology = summary["topology"]
        selected_seed = int(summary["selected_embedding_seed"])
        topology_base = topology.split("_m", 1)[0]
        topology_index = topology_order.index(topology_base)
        actual_embedding_seed = (
            int(source_arguments["seed"])
            + 4_000_037 * int(source["target_seed"])
            + 17_171 * int(source["state_width"])
            + 100_003 * topology_index
            + selected_seed
        )
        (
            target_nodes,
            target_edges,
            target_adjacency,
            target_edge_set,
        ) = topologies[topology]
        try:
            embedding, metrics, _, error = state_bench.embed.find_best_embedding(
                build["graph"]["nodes"],
                build["graph"]["edges"],
                target_nodes,
                target_edges,
                target_adjacency,
                target_edge_set,
                repeats=1,
                timeout=int(source_arguments["embedding_timeout"]),
                seed=actual_embedding_seed,
            )
            if embedding is None or metrics is None:
                raise RuntimeError(error or "Selected embedding was not reproduced")
            expected_physical = int(float(summary["selected_physical_qubits"]))
            reproduction_match = (
                int(metrics["physical_qubits"]) == expected_physical
            )
        except Exception as exc:
            failures.append(
                {
                    "sa_run_config_hash": sa_run_hash,
                    "source_run_config_hash": source["run_config_hash"],
                    "experiment_id": EXPERIMENT_ID,
                    "state_width": source["state_width"],
                    "lane_width": source["lane_width"],
                    "rounds": source["rounds"],
                    "target_seed": source["target_seed"],
                    "formulation": source["formulation"],
                    "stage": "embedding_reproduction",
                    "topology": topology,
                    "selected_embedding_seed": selected_seed,
                    "chain_strength_multiplier": "",
                    "error_type": type(exc).__name__,
                    "error_message": str(exc),
                }
            )
            continue

        for multiplier in chain_strengths:
            embedded_key = (
                sa_run_hash,
                str(source["state_width"]),
                str(source["rounds"]),
                str(source["target_seed"]),
                source["formulation"],
                "embedded_sa",
                topology,
                str(selected_seed),
                str(multiplier),
                "ocean_minimize_energy",
            )
            if embedded_key in completed_keys:
                continue
            actual_chain_strength = multiplier * reference_scale
            sampler_seed = (
                global_seed
                + 3_000_017 * int(source["target_seed"])
                + 1_009 * int(source["rounds"])
                + 31 * selected_seed
                + int(multiplier * 1000)
                + 101 * topology_index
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
                    num_reads=reads,
                    num_sweeps=sweeps,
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
                evaluated = evaluate_samples(
                    sample_rows=sample_rows_from_sampleset(logical_sampleset),
                    elapsed=elapsed,
                    **common_eval,
                )
                rows.append(
                    common_row(
                        context=context,
                        stage="embedded_sa",
                        topology=topology,
                        embedding_seed=selected_seed,
                        reproduction_match=reproduction_match,
                        chain_multiplier=multiplier,
                        reference_scale=reference_scale,
                        actual_chain_strength=actual_chain_strength,
                        sampler_seed=sampler_seed,
                        metrics=evaluated,
                        elapsed=elapsed,
                        error="",
                    )
                )
            except Exception as exc:
                failures.append(
                    {
                        "sa_run_config_hash": sa_run_hash,
                        "source_run_config_hash": source["run_config_hash"],
                        "experiment_id": EXPERIMENT_ID,
                        "state_width": source["state_width"],
                        "lane_width": source["lane_width"],
                        "rounds": source["rounds"],
                        "target_seed": source["target_seed"],
                        "formulation": source["formulation"],
                        "stage": "embedded_sa",
                        "topology": topology,
                        "selected_embedding_seed": selected_seed,
                        "chain_strength_multiplier": multiplier,
                        "error_type": type(exc).__name__,
                        "error_message": str(exc),
                    }
                )
    return {"rows": rows, "failures": failures}


def resolve_jobs(requested: int, task_count: int) -> int:
    if task_count <= 1:
        return 1
    if requested == 0:
        return min(max(1, (os.cpu_count() or 1) // 2), task_count)
    return min(max(1, requested), task_count)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Run logical and embedded SA only for successful selected "
            "state-width embeddings."
        )
    )
    parser.add_argument("--input-dir", default=str(DEFAULT_INPUT_DIR))
    parser.add_argument("--output-dir", default="")
    parser.add_argument("--lane-widths", default="2,4,8")
    parser.add_argument("--rounds", default="1:4")
    parser.add_argument("--target-seeds", default="0:9")
    parser.add_argument(
        "--topologies",
        nargs="+",
        choices=["pegasus", "zephyr"],
        default=["pegasus", "zephyr"],
    )
    parser.add_argument("--chain-strengths", default="0.5,1,2")
    parser.add_argument("--reads", type=int, default=500)
    parser.add_argument("--sweeps", type=int, default=5000)
    parser.add_argument("--seed", type=int, default=20260719)
    parser.add_argument("--jobs", type=int, default=1)
    parser.add_argument("--skip-logical-sa", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--max-conditions", type=int, default=0)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.reads < 1 or args.sweeps < 1:
        raise ValueError("--reads and --sweeps must be positive")
    if args.jobs < 0:
        raise ValueError("--jobs must be nonnegative")
    if args.max_conditions < 0:
        raise ValueError("--max-conditions must be nonnegative")

    input_dir = Path(args.input_dir).expanduser().resolve()
    output_dir = (
        Path(args.output_dir).expanduser().resolve()
        if args.output_dir
        else input_dir
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    source_config_path = input_dir / "state_width_iota_config.json"
    summary_path = input_dir / "state_width_iota_embedding_target_summary.csv"
    if not source_config_path.exists() or not summary_path.exists():
        raise FileNotFoundError(
            "Input directory must contain state_width_iota_config.json and "
            "state_width_iota_embedding_target_summary.csv"
        )
    source_config = json.loads(source_config_path.read_text(encoding="utf-8"))
    source_bit_order = source_config.get("controlled_variables", {}).get(
        "state_bit_order"
    )
    if source_bit_order != state_bench.STATE_BIT_ORDER:
        raise RuntimeError(
            "The source embedding run predates standard Keccak bit ordering "
            "or uses a different ordering. Rerun the structural experiment "
            f"with state_bit_order={state_bench.STATE_BIT_ORDER} before SA."
        )
    source_run_hash = source_config["run_config_hash"]
    lane_widths = set(state_bench.parse_int_values(args.lane_widths))
    rounds_values = set(state_bench.parse_int_values(args.rounds))
    target_seeds = set(state_bench.parse_int_values(args.target_seeds))
    chain_strengths = parse_float_values(args.chain_strengths)

    selected = [
        row
        for row in read_csv(summary_path)
        if boolish(row["target_has_any_embedding"])
        and row["selected_embedding_seed"] != ""
        and int(row["lane_width"]) in lane_widths
        and int(row["rounds"]) in rounds_values
        and int(row["target_seed"]) in target_seeds
        and row["topology"].split("_m", 1)[0] in set(args.topologies)
    ]
    if not selected:
        raise RuntimeError("No successful selected embeddings match the filters")

    groups: dict[tuple[int, int, int, str], list[dict[str, str]]] = {}
    for row in selected:
        groups.setdefault(condition_key(row), []).append(row)
    tasks = [
        {
            "source": sorted(rows, key=lambda row: row["topology"])[0],
            "summaries": sorted(rows, key=lambda row: row["topology"]),
        }
        for _, rows in sorted(groups.items())
    ]
    if args.max_conditions:
        tasks = tasks[: args.max_conditions]

    sa_config_core = {
        "experiment_id": EXPERIMENT_ID,
        "source_run_config_hash": source_run_hash,
        "lane_widths": sorted(lane_widths),
        "rounds": sorted(rounds_values),
        "target_seeds": sorted(target_seeds),
        "topologies": list(args.topologies),
        "chain_strengths": list(chain_strengths),
        "reads": args.reads,
        "sweeps": args.sweeps,
        "seed": args.seed,
        "run_logical_sa": not args.skip_logical_sa,
        "max_conditions": args.max_conditions,
    }
    encoded = json.dumps(sa_config_core, sort_keys=True).encode("utf-8")
    sa_run_hash = hashlib.sha256(encoded).hexdigest()[:16]
    paths = {
        "metrics": output_dir / "state_width_iota_sa_metrics.csv",
        "failures": output_dir / "state_width_iota_sa_failures.csv",
        "config": output_dir / "state_width_iota_sa_config.json",
        "report": output_dir / "state_width_iota_sa_report.json",
    }
    if args.overwrite and not args.resume:
        existing_rows: list[dict[str, Any]] = []
        failure_rows: list[dict[str, Any]] = []
    else:
        existing_rows = (
            read_csv(paths["metrics"]) if paths["metrics"].exists() else []
        )
        failure_rows = (
            read_csv(paths["failures"]) if paths["failures"].exists() else []
        )
    if paths["config"].exists() and args.resume:
        existing_config = json.loads(paths["config"].read_text(encoding="utf-8"))
        if existing_config["sa_run_config_hash"] != sa_run_hash:
            raise RuntimeError("SA resume configuration hash mismatch")
    elif (
        any(path.exists() for path in paths.values())
        and not args.overwrite
        and not args.resume
    ):
        raise FileExistsError("SA output exists; use --resume or --overwrite")

    completed_keys = {
        tuple(str(row.get(field, "")) for field in SA_KEY_FIELDS)
        for row in existing_rows
    }

    def task_is_complete(task: dict[str, Any]) -> bool:
        source = task["source"]
        expected_keys: list[tuple[str, ...]] = []
        if not args.skip_logical_sa:
            expected_keys.append(
                (
                    sa_run_hash,
                    str(source["state_width"]),
                    str(source["rounds"]),
                    str(source["target_seed"]),
                    source["formulation"],
                    "logical_sa",
                    "logical",
                    "",
                    "",
                    "",
                )
            )
        for summary in task["summaries"]:
            topology = summary["topology"]
            selected_seed = str(int(summary["selected_embedding_seed"]))
            for multiplier in chain_strengths:
                expected_keys.append(
                    (
                        sa_run_hash,
                        str(source["state_width"]),
                        str(source["rounds"]),
                        str(source["target_seed"]),
                        source["formulation"],
                        "embedded_sa",
                        topology,
                        selected_seed,
                        str(multiplier),
                        "ocean_minimize_energy",
                    )
                )
        return bool(expected_keys) and all(
            key in completed_keys for key in expected_keys
        )

    tasks = [task for task in tasks if not task_is_complete(task)]
    topologies = (
        state_bench.topology_graphs(
            tuple(source_config["arguments"]["topologies"]),
            pegasus_size=int(source_config["arguments"]["pegasus_size"]),
            zephyr_size=int(source_config["arguments"]["zephyr_size"]),
        )
        if tasks
        else {}
    )
    worker_context = {
        "source_config": source_config,
        "topologies": topologies,
        "chain_strengths": chain_strengths,
        "reads": args.reads,
        "sweeps": args.sweeps,
        "seed": args.seed,
        "sa_run_config_hash": sa_run_hash,
        "run_logical_sa": not args.skip_logical_sa,
    }
    for task in tasks:
        task["completed_keys"] = [list(key) for key in completed_keys]

    config_payload = {
        **sa_config_core,
        "sa_run_config_hash": sa_run_hash,
        "source_config_path": str(source_config_path),
        "python_executable": sys.executable,
        "requested_jobs": args.jobs,
    }
    atomic_write_json(paths["config"], config_payload)

    start = time.perf_counter()
    worker_count = resolve_jobs(args.jobs, len(tasks))
    completed_conditions = 0
    parallel_fallback = False

    def merge_result(result: dict[str, Any]) -> None:
        nonlocal completed_conditions, existing_rows, failure_rows
        existing_rows.extend(result["rows"])
        failure_rows.extend(result["failures"])
        existing_rows = dedupe(existing_rows, SA_KEY_FIELDS)
        failure_rows = dedupe(
            failure_rows,
            (
                "sa_run_config_hash",
                "state_width",
                "rounds",
                "target_seed",
                "formulation",
                "stage",
                "topology",
                "selected_embedding_seed",
                "chain_strength_multiplier",
                "error_type",
            ),
        )
        atomic_write_csv(paths["metrics"], existing_rows, SA_FIELDS)
        atomic_write_csv(paths["failures"], failure_rows, FAILURE_FIELDS)
        completed_conditions += 1
        print(
            f"[{completed_conditions:03d}/{len(tasks):03d}] "
            f"SA condition complete"
        )

    if worker_count == 1:
        initialize_worker(worker_context)
        for task in tasks:
            merge_result(run_condition(task))
    else:
        try:
            with concurrent.futures.ProcessPoolExecutor(
                max_workers=worker_count,
                initializer=initialize_worker,
                initargs=(worker_context,),
            ) as executor:
                futures = [executor.submit(run_condition, task) for task in tasks]
                for future in concurrent.futures.as_completed(futures):
                    merge_result(future.result())
        except (PermissionError, OSError, RuntimeError, BrokenProcessPool) as exc:
            parallel_fallback = True
            print(
                "WARNING: parallel SA failed; falling back to serial "
                f"execution ({type(exc).__name__}: {exc})",
                file=sys.stderr,
            )
            initialize_worker(worker_context)
            # Futures complete out of submission order, so a positional slice can
            # skip unfinished tasks. Re-running the task list is safe because
            # merge_result de-duplicates rows by the full SA condition key.
            for task in tasks:
                merge_result(run_condition(task))

    report = {
        "sa_run_config_hash": sa_run_hash,
        "source_run_config_hash": source_run_hash,
        "elapsed_seconds": time.perf_counter() - start,
        "condition_count": len(tasks),
        "metrics_rows": len(existing_rows),
        "logical_sa_rows": sum(
            row["stage"] == "logical_sa" for row in existing_rows
        ),
        "embedded_sa_rows": sum(
            row["stage"] == "embedded_sa" for row in existing_rows
        ),
        "feasible_preimage_success_rows": sum(
            boolish(row["feasible_preimage_success_any"])
            for row in existing_rows
        ),
        "failure_rows": len(failure_rows),
        "requested_jobs": args.jobs,
        "effective_workers": 1 if parallel_fallback else worker_count,
        "parallel_fallback": parallel_fallback,
    }
    atomic_write_json(paths["report"], report)
    print("\nState-width iota preimage SA complete")
    for key, value in report.items():
        print(f"  {key:32s}: {value}")


if __name__ == "__main__":
    main()
