#!/usr/bin/env python3
"""Run the controlled DP-versus-PP QPU experiment.

This runner evaluates the two formulations used by the paper's central
theta-encoding comparison:

    DP: theta_conv + chi_comp
    PP: theta_comp + chi_comp

The six fixed conditions are (w, R) in

    {(1, 1), (1, 2), (1, 4), (2, 1), (2, 2), (2, 3)}.

All QPU submissions use one common parameter policy:

    annealing time              100 us
    UTC chain-strength prefactor  1.0
    spin-reversal transforms       4
    reads per transform           250

The numerical chain coupling returned by uniform torque compensation can
differ between QUBOs; the controlled quantity is the common UTC prefactor.

Stages
------
self-test
    Enumerate target spaces and build representative QUBOs. No QPU access.
embed
    Select embeddings on the live solver working graph. This stage does not
    submit annealing jobs.
preflight
    Load the fixed paper target manifest and validate every QUBO against the
    selected embeddings. No QPU access.
run
    Submit checkpointed QPU jobs. Requires --confirm-qpu.
status
    Report progress and write target_summary.csv and paper_summary.csv.

The default target-manifest template is the final manifest in the sibling
``data`` directory. A different path can be supplied explicitly when the code
and data directories are distributed separately.
"""

from __future__ import annotations

import argparse
import gc
import itertools
import json
import random
import statistics
import sys
from pathlib import Path
from typing import Any, Iterable

import run_keccak_experiment as experiment
import run_keccak_qpu as qpu


EXPERIMENT_ID = experiment.PROTOCOL_IDS["qpu_fixed"]
SAMPLE_STAGE = "fixed_main"

CONDITIONS = (
    qpu.Condition("W1R1", lane_width=1, rounds=1),
    qpu.Condition("W1R2", lane_width=1, rounds=2),
    qpu.Condition("W1R4", lane_width=1, rounds=4),
    qpu.Condition("W2R1", lane_width=2, rounds=1),
    qpu.Condition("W2R2", lane_width=2, rounds=2),
    qpu.Condition("W2R3", lane_width=2, rounds=3),
)
CONDITION_BY_KEY = {condition.key: condition for condition in CONDITIONS}

FORMULATIONS = {
    "DP": ("decomposed", "chi_opt"),
    "PP": ("pattern_flat_delta", "chi_opt"),
}
FORMULATION_LABELS = {
    "DP": "theta_conv_chi_comp",
    "PP": "theta_comp_chi_comp",
}

REFERENCE_CONDITIONS = {
    "W1R1": "Q1",
    "W1R2": "Q2",
    "W2R1": "Q3",
    "W2R2": "Q4",
}

TARGET_SUMMARY_FIELDS = [
    "condition",
    "lane_width",
    "rounds",
    "formulation",
    "formulation_label",
    "target_id",
    "target_hash",
    "canonical_preimage",
    "submissions",
    "total_reads",
    "hash_recovered",
    "hash_valid_probability_percent",
    "chain_break_fraction_percent",
    "zero_chain_break_probability_percent",
    "mean_normalized_constraint_violation",
    "best_normalized_qubo_energy",
]

PAPER_SUMMARY_FIELDS = [
    "condition",
    "lane_width",
    "rounds",
    "formulation",
    "formulation_label",
    "completed_targets",
    "expected_targets",
    "submissions",
    "total_reads",
    "logical_variables",
    "logical_couplers",
    "physical_qubits",
    "chain_length_mean",
    "chain_length_max",
    "annealing_time_us",
    "chain_strength_prefactor",
    "mean_actual_chain_strength",
    "mean_chain_break_fraction_percent",
    "median_target_chain_break_fraction_percent",
    "mean_zero_chain_break_probability_percent",
    "recovered_targets",
    "recovered_target_rate_percent",
    "mean_hash_valid_probability_percent",
    "mean_normalized_constraint_violation",
]


def configure_imported_runner() -> None:
    """Restrict the imported reusable runner to this controlled campaign."""
    experiment.FORMULATIONS = dict(FORMULATIONS)
    qpu.EXPERIMENT_ID = EXPERIMENT_ID
    qpu.CONDITIONS = CONDITIONS
    qpu.CONDITION_BY_KEY = CONDITION_BY_KEY
    qpu.FORMULATION_LABELS = dict(FORMULATION_LABELS)


configure_imported_runner()


def read_json(path: Path) -> dict[str, Any]:
    if not path.exists():
        raise FileNotFoundError(path)
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise TypeError(f"Expected a JSON object in {path}")
    return payload


def extra_paths(out_dir: Path) -> dict[str, Path]:
    return {
        "manifest": out_dir / "target_manifest.json",
        "target_summary": out_dir / "target_summary.csv",
        "paper_summary": out_dir / "paper_summary.csv",
    }


def bits_to_str(bits: Iterable[int]) -> str:
    return "".join(str(int(bit) & 1) for bit in bits)


def str_to_bits(value: str, expected: int) -> list[int]:
    if len(value) != expected or any(bit not in "01" for bit in value):
        raise ValueError(f"Expected a {expected}-bit binary string, found {value!r}")
    return [int(bit) for bit in value]


def forward_hash(condition: qpu.Condition, message: list[int]) -> list[int]:
    return experiment.core.forward_hash_bits_iota(
        message,
        builder_class=experiment.core.builder_for_lane_width(condition.lane_width),
        hash_bits=condition.hash_bits,
        rounds=condition.rounds,
        rate_bits=condition.rate_bits,
        iota_enabled=True,
        round_schedule="last",
        first_round_index=None,
    )


def reachable_hash_map(condition: qpu.Condition) -> dict[str, str]:
    """Map every reachable target hash to its first lexicographic preimage."""
    mapping: dict[str, str] = {}
    for message_tuple in itertools.product((0, 1), repeat=condition.message_bits):
        message = list(message_tuple)
        target_hash = bits_to_str(forward_hash(condition, message))
        mapping.setdefault(target_hash, bits_to_str(message))
    return dict(sorted(mapping.items()))


def reference_target_hashes(args: argparse.Namespace) -> dict[str, list[str]]:
    """Recover the exact published-campaign targets from prior run outputs."""
    collected = {key: set() for key in REFERENCE_CONDITIONS}
    reverse = {old: new for new, old in REFERENCE_CONDITIONS.items()}
    for run_dir in args.reference_run_dirs:
        runs_path = run_dir / "qpu_runs.csv"
        if not runs_path.exists():
            continue
        for row in qpu.read_csv(runs_path):
            old_key = str(row.get("condition", ""))
            new_key = reverse.get(old_key)
            if not new_key or row.get("status") != "ok":
                continue
            if row.get("stage") not in {"main", "target_extension"}:
                continue
            target_hash = str(row.get("target_hash", ""))
            if target_hash:
                collected[new_key].add(target_hash)
    return {key: sorted(values) for key, values in collected.items()}


def select_target_hashes(
    args: argparse.Namespace,
    condition: qpu.Condition,
    reachable: dict[str, str],
    references: dict[str, list[str]],
) -> tuple[list[str], str]:
    reference = references.get(condition.key, [])
    if reference:
        missing = sorted(set(reference) - set(reachable))
        if missing:
            raise ValueError(
                f"Reference targets are unreachable for {condition.key}: {missing}"
            )
        return reference, "reused_from_prior_codex_qpu_outputs"

    targets = sorted(reachable)
    rng = random.Random(
        qpu.derive_seed(
            EXPERIMENT_ID,
            "target-selection",
            args.selection_seed,
            condition.key,
        )
    )
    if condition.lane_width == 1:
        rng.shuffle(targets)
        return targets, "all_distinct_reachable_hashes"

    count = min(args.targets_w2, len(targets))
    return rng.sample(targets, count), "uniform_without_replacement"


def make_manifest(args: argparse.Namespace) -> dict[str, Any]:
    if args.target_manifest_template is not None:
        return make_manifest_from_template(args, args.target_manifest_template)
    references = reference_target_hashes(args)
    conditions: list[dict[str, Any]] = []
    for condition in CONDITIONS:
        reachable = reachable_hash_map(condition)
        selected, selection_kind = select_target_hashes(
            args, condition, reachable, references
        )
        targets = [
            {
                "target_id": int(target_hash, 2),
                "target_hash": target_hash,
                "canonical_preimage": reachable[target_hash],
                "source_graph_hashes": {},
            }
            for target_hash in selected
        ]
        conditions.append(
            {
                "condition": condition.key,
                "lane_width": condition.lane_width,
                "rounds": condition.rounds,
                "message_bits": condition.message_bits,
                "hash_bits": condition.hash_bits,
                "reachable_hash_count": len(reachable),
                "selected_target_count": len(targets),
                "selection_kind": selection_kind,
                "targets": targets,
            }
        )
    return {
        "experiment_id": EXPERIMENT_ID,
        "selection_seed": args.selection_seed,
        "targets_w2": args.targets_w2,
        "formulations": FORMULATION_LABELS,
        "fixed_parameters": {
            "annealing_time_us": args.annealing_time_us,
            "chain_strength_policy": "uniform_torque_compensation",
            "chain_strength_prefactor": args.chain_strength_prefactor,
            "gauges": args.gauges,
            "reads_per_gauge": args.reads,
            "auto_scale": True,
            "unembedding": "majority_vote",
        },
        "conditions": conditions,
    }


def fixed_parameters(args: argparse.Namespace) -> dict[str, Any]:
    return {
        "annealing_time_us": args.annealing_time_us,
        "chain_strength_policy": "uniform_torque_compensation",
        "chain_strength_prefactor": args.chain_strength_prefactor,
        "gauges": args.gauges,
        "reads_per_gauge": args.reads,
        "auto_scale": True,
        "unembedding": "majority_vote",
    }


def make_manifest_from_template(
    args: argparse.Namespace,
    template_path: Path,
) -> dict[str, Any]:
    """Load the exact target set used by the paper without prior campaigns."""
    if not template_path.is_file():
        raise FileNotFoundError(f"Target-manifest template not found: {template_path}")
    template = read_json(template_path)
    by_condition = {
        str(item["condition"]): item for item in template.get("conditions", [])
    }
    if set(by_condition) != set(CONDITION_BY_KEY):
        raise ValueError(
            "Target-manifest template must contain exactly "
            f"{sorted(CONDITION_BY_KEY)}"
        )

    conditions: list[dict[str, Any]] = []
    for condition in CONDITIONS:
        source = by_condition[condition.key]
        reachable = reachable_hash_map(condition)
        targets: list[dict[str, Any]] = []
        seen: set[str] = set()
        for source_target in source.get("targets", []):
            target_hash = str(source_target["target_hash"])
            if target_hash in seen:
                raise ValueError(
                    f"Duplicate target hash {target_hash} for {condition.key}"
                )
            if target_hash not in reachable:
                raise ValueError(
                    f"Unreachable target hash {target_hash} for {condition.key}"
                )
            canonical_preimage = str(source_target["canonical_preimage"])
            if canonical_preimage != reachable[target_hash]:
                raise ValueError(
                    f"Canonical preimage mismatch for {condition.key}/{target_hash}"
                )
            seen.add(target_hash)
            targets.append(
                {
                    "target_id": int(target_hash, 2),
                    "target_hash": target_hash,
                    "canonical_preimage": canonical_preimage,
                    "source_graph_hashes": {},
                }
            )
        if not targets:
            raise ValueError(f"No targets in template for {condition.key}")
        conditions.append(
            {
                "condition": condition.key,
                "lane_width": condition.lane_width,
                "rounds": condition.rounds,
                "message_bits": condition.message_bits,
                "hash_bits": condition.hash_bits,
                "reachable_hash_count": len(reachable),
                "selected_target_count": len(targets),
                "selection_kind": str(source.get("selection_kind", "fixed_manifest")),
                "targets": targets,
            }
        )

    return {
        "experiment_id": EXPERIMENT_ID,
        "selection_seed": args.selection_seed,
        "targets_w2": args.targets_w2,
        "formulations": FORMULATION_LABELS,
        "fixed_parameters": fixed_parameters(args),
        "conditions": conditions,
    }


def direct_build(
    condition: qpu.Condition,
    formulation: str,
    *,
    message: list[int],
    target_hash: list[int],
    config: dict[str, Any],
) -> dict[str, Any]:
    if forward_hash(condition, message) != target_hash:
        raise ValueError(
            f"Canonical preimage does not produce {bits_to_str(target_hash)} "
            f"for {condition.key}"
        )
    theta_formulation, chi_formulation = FORMULATIONS[formulation]
    builder_class = experiment.theta.builder_for_formulation(
        condition.lane_width, theta_formulation
    )
    return experiment.core.build_fixed_hash_qubo(
        builder_class=builder_class,
        formulation=chi_formulation,
        target_hash=target_hash,
        message_bits=condition.message_bits,
        hash_bits=condition.hash_bits,
        rounds=condition.rounds,
        rate_bits=condition.rate_bits,
        iota_enabled=True,
        round_schedule="last",
        first_round_index=None,
        and_penalty_weight=float(config["and_penalty_weight"]),
        chi_penalty_weight=float(config["chi_penalty_weight"]),
        xor_penalty_weight=float(config["xor_penalty_weight"]),
        normalize_coefficients=True,
        prune_final_nonhash=True,
    )


def load_selected_embeddings(
    paths: dict[str, Path], config: dict[str, Any]
) -> dict[str, Any]:
    payload = read_json(paths["embeddings"])
    if payload.get("run_config_hash") != config.get("run_config_hash"):
        raise RuntimeError("Selected embeddings do not match qpu_config.json")
    qpu.assert_complete_embeddings(payload, (0,))
    return payload


def seed_reusable_embeddings(
    args: argparse.Namespace,
    *,
    paths: dict[str, Path],
    config: dict[str, Any],
) -> int:
    """Seed the new checkpoint with matching graphs from the earlier run."""
    if args.no_reuse_embeddings or not args.reuse_embeddings_from.exists():
        return 0
    old_config_path = args.reuse_embeddings_from / "qpu_config.json"
    old_embeddings_path = args.reuse_embeddings_from / "selected_embeddings.json"
    if not old_config_path.exists() or not old_embeddings_path.exists():
        return 0
    old_config = read_json(old_config_path)
    old_embeddings = read_json(old_embeddings_path)
    if (
        str(old_config.get("solver_id")) != str(config.get("solver_id"))
        or str(old_config.get("working_graph_hash"))
        != str(config.get("working_graph_hash"))
    ):
        print("Prior working graph differs; no embeddings will be reused.")
        return 0

    if paths["embeddings"].exists():
        payload = read_json(paths["embeddings"])
        if payload.get("run_config_hash") != config.get("run_config_hash"):
            raise RuntimeError("Existing embedding checkpoint has a different configuration")
    else:
        payload = {
            "run_config_hash": config["run_config_hash"],
            "solver_id": config["solver_id"],
            "working_graph_hash": config["working_graph_hash"],
            "bindings": {},
            "graphs": {},
        }

    old_graphs = old_embeddings.get("graphs", {})
    reused = 0
    for condition in CONDITIONS:
        for formulation in FORMULATIONS:
            binding_key = f"{condition.key}|{formulation}|0"
            if payload["bindings"].get(binding_key) in payload["graphs"]:
                continue
            build, _, _ = qpu.build_instance(condition, formulation, 0, args)
            signature = qpu.source_graph_hash(build)
            if signature in old_graphs:
                payload["bindings"][binding_key] = signature
                payload["graphs"][signature] = old_graphs[signature]
                reused += 1
            del build
            gc.collect()
    qpu.atomic_write_json(paths["embeddings"], payload)
    return reused


def validate_manifest(
    manifest: dict[str, Any],
    *,
    embeddings: dict[str, Any],
    config: dict[str, Any],
) -> int:
    graphs = embeddings["graphs"]
    checked = 0
    for condition_payload in manifest["conditions"]:
        condition = CONDITION_BY_KEY[condition_payload["condition"]]
        for target in condition_payload["targets"]:
            message = str_to_bits(
                target["canonical_preimage"], condition.message_bits
            )
            target_hash = str_to_bits(target["target_hash"], condition.hash_bits)
            signatures: dict[str, str] = {}
            for formulation in FORMULATIONS:
                build = direct_build(
                    condition,
                    formulation,
                    message=message,
                    target_hash=target_hash,
                    config=config,
                )
                signature = qpu.source_graph_hash(build)
                if signature not in graphs:
                    raise RuntimeError(
                        f"No selected embedding for {condition.key}/{formulation}/"
                        f"hash={target['target_hash']} (graph {signature})"
                    )
                signatures[formulation] = signature
                checked += 1
                del build
                gc.collect()
            target["source_graph_hashes"] = signatures
    manifest["validated_formulation_builds"] = checked
    manifest["validation_mode"] = "complete"
    return checked


def write_or_validate_manifest(path: Path, manifest: dict[str, Any]) -> None:
    if path.exists():
        existing = read_json(path)
        if existing != manifest:
            raise RuntimeError(
                "Target manifest or fixed parameters changed. Use a new --out-dir."
            )
    else:
        qpu.atomic_write_json(path, manifest)


def print_plan(manifest: dict[str, Any], args: argparse.Namespace) -> None:
    print("Controlled DP/PP target plan:")
    total_targets = 0
    for item in manifest["conditions"]:
        count = len(item["targets"])
        total_targets += count
        print(
            f"  {item['condition']}: reachable={item['reachable_hash_count']} "
            f"selected={count} policy={item['selection_kind']}"
        )
    submissions = total_targets * len(FORMULATIONS) * args.gauges
    print(
        f"  targets={total_targets}, submissions={submissions}, "
        f"reads={submissions * args.reads}"
    )
    print(
        f"  annealing_time={args.annealing_time_us:g} us, "
        f"UTC_prefactor={args.chain_strength_prefactor:g}, "
        f"gauges={args.gauges}, reads_per_gauge={args.reads}"
    )


def completed_access_seconds(rows: list[dict[str, Any]]) -> float:
    return sum(
        float(row["qpu_access_time_us"])
        for row in rows
        if row.get("status") == "ok" and row.get("qpu_access_time_us")
    ) / 1_000_000.0


def round_robin_targets(
    manifest: dict[str, Any]
) -> Iterable[tuple[qpu.Condition, dict[str, Any]]]:
    groups = [
        (CONDITION_BY_KEY[item["condition"]], item["targets"])
        for item in manifest["conditions"]
    ]
    maximum = max((len(targets) for _, targets in groups), default=0)
    for index in range(maximum):
        for condition, targets in groups:
            if index < len(targets):
                yield condition, targets[index]


def weighted_mean(rows: list[dict[str, Any]], field: str) -> float:
    numerator = 0.0
    denominator = 0
    for row in rows:
        value = row.get(field)
        if value in (None, ""):
            continue
        weight = int(float(row.get("total_occurrences") or row.get("reads") or 1))
        numerator += float(value) * weight
        denominator += weight
    return numerator / denominator if denominator else float("nan")


def write_summaries(args: argparse.Namespace, manifest: dict[str, Any]) -> None:
    paths = qpu.paths_for(args.out_dir)
    extras = extra_paths(args.out_dir)
    rows = [
        row
        for row in qpu.read_csv(paths["runs"])
        if row.get("stage") == SAMPLE_STAGE and row.get("status") == "ok"
    ]
    expected_targets = {
        item["condition"]: len(item["targets"]) for item in manifest["conditions"]
    }

    grouped_targets: dict[tuple[str, str, str], list[dict[str, Any]]] = {}
    for row in rows:
        key = (row["condition"], row["formulation"], row["target_seed"])
        grouped_targets.setdefault(key, []).append(row)

    target_rows: list[dict[str, Any]] = []
    for (condition_key, formulation, target_id), group in sorted(grouped_targets.items()):
        gauges = {int(row["gauge_index"]) for row in group}
        if len(gauges) != args.gauges:
            continue
        first = group[0]
        valid_probability = weighted_mean(group, "hash_valid_probability")
        chain_break = weighted_mean(group, "chain_break_fraction_mean")
        zero_chain = weighted_mean(group, "zero_chain_break_probability")
        violation = weighted_mean(group, "mean_normalized_constraint_violation")
        energies = [
            float(row["best_normalized_qubo_energy"])
            for row in group
            if row.get("best_normalized_qubo_energy") not in (None, "")
        ]
        target_rows.append(
            {
                "condition": condition_key,
                "lane_width": first["lane_width"],
                "rounds": first["rounds"],
                "formulation": formulation,
                "formulation_label": FORMULATION_LABELS[formulation],
                "target_id": target_id,
                "target_hash": first["target_hash"],
                "canonical_preimage": first["target_message"],
                "submissions": len(group),
                "total_reads": sum(int(float(row["total_occurrences"])) for row in group),
                "hash_recovered": int(valid_probability > 0),
                "hash_valid_probability_percent": 100.0 * valid_probability,
                "chain_break_fraction_percent": 100.0 * chain_break,
                "zero_chain_break_probability_percent": 100.0 * zero_chain,
                "mean_normalized_constraint_violation": violation,
                "best_normalized_qubo_energy": min(energies) if energies else "",
            }
        )

    qpu.atomic_write_csv(extras["target_summary"], target_rows, TARGET_SUMMARY_FIELDS)

    grouped_formulations: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for row in target_rows:
        grouped_formulations.setdefault(
            (str(row["condition"]), str(row["formulation"])), []
        ).append(row)

    paper_rows: list[dict[str, Any]] = []
    for condition in CONDITIONS:
        for formulation in FORMULATIONS:
            targets = grouped_formulations.get((condition.key, formulation), [])
            raw_group = [
                row
                for row in rows
                if row["condition"] == condition.key
                and row["formulation"] == formulation
            ]
            if raw_group:
                first = raw_group[0]
                actual_strengths = [float(row["actual_chain_strength"]) for row in raw_group]
                logical_variables: Any = first["logical_variables"]
                logical_couplers: Any = first["logical_couplers"]
                physical_qubits: Any = first["physical_qubits"]
                chain_length_mean: Any = first["chain_length_mean"]
                chain_length_max: Any = first["chain_length_max"]
            else:
                actual_strengths = []
                logical_variables = logical_couplers = physical_qubits = ""
                chain_length_mean = chain_length_max = ""
            cb_values = [float(row["chain_break_fraction_percent"]) for row in targets]
            zero_values = [
                float(row["zero_chain_break_probability_percent"]) for row in targets
            ]
            valid_values = [float(row["hash_valid_probability_percent"]) for row in targets]
            violation_values = [
                float(row["mean_normalized_constraint_violation"]) for row in targets
            ]
            recovered = sum(int(row["hash_recovered"]) for row in targets)
            paper_rows.append(
                {
                    "condition": condition.key,
                    "lane_width": condition.lane_width,
                    "rounds": condition.rounds,
                    "formulation": formulation,
                    "formulation_label": FORMULATION_LABELS[formulation],
                    "completed_targets": len(targets),
                    "expected_targets": expected_targets.get(condition.key, 0),
                    "submissions": sum(int(row["submissions"]) for row in targets),
                    "total_reads": sum(int(row["total_reads"]) for row in targets),
                    "logical_variables": logical_variables,
                    "logical_couplers": logical_couplers,
                    "physical_qubits": physical_qubits,
                    "chain_length_mean": chain_length_mean,
                    "chain_length_max": chain_length_max,
                    "annealing_time_us": args.annealing_time_us,
                    "chain_strength_prefactor": args.chain_strength_prefactor,
                    "mean_actual_chain_strength": (
                        statistics.mean(actual_strengths) if actual_strengths else ""
                    ),
                    "mean_chain_break_fraction_percent": (
                        statistics.mean(cb_values) if cb_values else ""
                    ),
                    "median_target_chain_break_fraction_percent": (
                        statistics.median(cb_values) if cb_values else ""
                    ),
                    "mean_zero_chain_break_probability_percent": (
                        statistics.mean(zero_values) if zero_values else ""
                    ),
                    "recovered_targets": recovered,
                    "recovered_target_rate_percent": (
                        100.0 * recovered / len(targets) if targets else ""
                    ),
                    "mean_hash_valid_probability_percent": (
                        statistics.mean(valid_values) if valid_values else ""
                    ),
                    "mean_normalized_constraint_violation": (
                        statistics.mean(violation_values) if violation_values else ""
                    ),
                }
            )
    qpu.atomic_write_csv(extras["paper_summary"], paper_rows, PAPER_SUMMARY_FIELDS)


def run_self_test(args: argparse.Namespace) -> None:
    manifest = make_manifest(args)
    manifest_conditions = {
        str(item["condition"]): item for item in manifest["conditions"]
    }
    config = {
        "and_penalty_weight": args.and_penalty_weight,
        "chi_penalty_weight": args.chi_penalty_weight,
        "xor_penalty_weight": args.xor_penalty_weight,
    }
    print("Reachable/selected target counts:")
    for condition in CONDITIONS:
        reachable = reachable_hash_map(condition)
        item = manifest_conditions[condition.key]
        selected = [str(target["target_hash"]) for target in item["targets"]]
        policy = str(item["selection_kind"])
        if not selected:
            raise AssertionError(f"No targets selected for {condition.key}")
        target_hash = selected[0]
        message = str_to_bits(reachable[target_hash], condition.message_bits)
        for formulation in FORMULATIONS:
            build = direct_build(
                condition,
                formulation,
                message=message,
                target_hash=str_to_bits(target_hash, condition.hash_bits),
                config=config,
            )
            if not build.get("qubo") or not build.get("graph", {}).get("nodes"):
                raise AssertionError(f"Empty QUBO for {condition.key}/{formulation}")
            del build
            gc.collect()
        print(
            f"  {condition.key}: reachable={len(reachable)} selected={len(selected)} "
            f"policy={policy}"
        )
    print("Self-test passed: six conditions, DP/PP, target selection, and QUBO builds.")


def run_embed(args: argparse.Namespace) -> None:
    args.out_dir.mkdir(parents=True, exist_ok=True)
    paths = qpu.paths_for(args.out_dir)
    sampler, config = qpu.connect_sampler(args, paths)
    print(
        f"Solver: {config['solver_id']} | working qubits={config['working_nodes']} "
        f"edges={config['working_edges']}"
    )
    reused = seed_reusable_embeddings(args, paths=paths, config=config)
    if reused:
        print(f"Reused {reused} matching embeddings from {args.reuse_embeddings_from}")
    qpu.run_embedding_stage(args, sampler, config, paths)


def run_preflight(args: argparse.Namespace) -> None:
    paths = qpu.paths_for(args.out_dir)
    extras = extra_paths(args.out_dir)
    config = read_json(paths["config"])
    embeddings = load_selected_embeddings(paths, config)
    manifest = make_manifest(args)
    print("Validating every target/formulation against selected embeddings...", flush=True)
    checked = validate_manifest(manifest, embeddings=embeddings, config=config)
    write_or_validate_manifest(extras["manifest"], manifest)
    print_plan(manifest, args)
    print(f"Preflight complete: validated {checked} QUBO builds")
    print(f"Output: {args.out_dir}")


def validate_manifest_parameters(args: argparse.Namespace, manifest: dict[str, Any]) -> None:
    fixed = manifest.get("fixed_parameters", {})
    expected = {
        "annealing_time_us": args.annealing_time_us,
        "chain_strength_policy": "uniform_torque_compensation",
        "chain_strength_prefactor": args.chain_strength_prefactor,
        "gauges": args.gauges,
        "reads_per_gauge": args.reads,
        "auto_scale": True,
        "unembedding": "majority_vote",
    }
    if fixed != expected:
        raise RuntimeError("Command-line sampling parameters differ from target_manifest.json")
    if manifest.get("validation_mode") != "complete":
        raise RuntimeError("Run --stage preflight before QPU sampling")


def run_qpu(args: argparse.Namespace) -> None:
    if not args.confirm_qpu:
        raise SystemExit(
            "This stage submits paid QPU jobs. Re-run with --confirm-qpu after "
            "checking the preflight plan and access balance."
        )
    paths = qpu.paths_for(args.out_dir)
    extras = extra_paths(args.out_dir)
    if not extras["manifest"].exists():
        raise SystemExit(
            "Missing target_manifest.json. Run the non-QPU preflight first:\n"
            "  python3 run_keccak_qpu_fixed_dp_pp.py --stage preflight"
        )
    manifest = read_json(extras["manifest"])
    validate_manifest_parameters(args, manifest)
    sampler, config = qpu.connect_sampler(args, paths)
    embeddings = load_selected_embeddings(paths, config)
    rows: list[dict[str, Any]] = qpu.read_csv(paths["runs"])
    graphs = embeddings["graphs"]

    print(
        f"Solver: {config['solver_id']} | fixed ta={args.annealing_time_us:g} us "
        f"UTC_prefactor={args.chain_strength_prefactor:g} reads={args.reads} "
        f"gauges={args.gauges}"
    )
    print(
        f"Access soft cap={args.qpu_budget_seconds:.3f} s | "
        f"already recorded={completed_access_seconds(rows):.3f} s"
    )

    for condition, target in round_robin_targets(manifest):
        message = str_to_bits(target["canonical_preimage"], condition.message_bits)
        target_hash = str_to_bits(target["target_hash"], condition.hash_bits)
        target_id = int(target["target_id"])
        formulations = list(FORMULATIONS)
        shift = qpu.derive_seed(
            EXPERIMENT_ID,
            "formulation-order",
            args.seed,
            condition.key,
            target["target_hash"],
        ) % len(formulations)
        formulations = formulations[shift:] + formulations[:shift]

        for formulation in formulations:
            build = direct_build(
                condition,
                formulation,
                message=message,
                target_hash=target_hash,
                config=config,
            )
            signature = qpu.source_graph_hash(build)
            expected_signature = target["source_graph_hashes"][formulation]
            if signature != expected_signature or signature not in graphs:
                raise RuntimeError(
                    f"Logical graph changed after preflight for "
                    f"{condition.key}/{formulation}/{target['target_hash']}"
                )
            graph_item = graphs[signature]

            for gauge_index in range(args.gauges):
                access = completed_access_seconds(rows)
                if access >= args.qpu_budget_seconds:
                    write_summaries(args, manifest)
                    print(
                        f"Soft cap reached at {access:.3f} s. Checkpoints and "
                        "partial summaries are complete; resume with the same command."
                    )
                    return
                sub_id = qpu.submission_id(
                    stage=SAMPLE_STAGE,
                    condition=condition,
                    formulation=formulation,
                    target_seed=target_id,
                    annealing_time=args.annealing_time_us,
                    chain_multiplier=args.chain_strength_prefactor,
                    gauge_index=gauge_index,
                )
                if not qpu.should_run(sub_id, rows, retry_failed=args.retry_failed):
                    print(f"[{SAMPLE_STAGE}] skip checkpointed {sub_id}", flush=True)
                    continue
                print(
                    f"[{SAMPLE_STAGE}] {condition.key} "
                    f"{FORMULATION_LABELS[formulation]} hash={target['target_hash']} "
                    f"ta={args.annealing_time_us:g} "
                    f"gamma={args.chain_strength_prefactor:g} gauge={gauge_index} "
                    f"access={access:.3f}s",
                    flush=True,
                )
                row = qpu.run_one_submission(
                    args=args,
                    sampler=sampler,
                    config=config,
                    paths=paths,
                    build=build,
                    message=message,
                    target_hash=target_hash,
                    condition=condition,
                    formulation=formulation,
                    target_seed=target_id,
                    source_signature=signature,
                    graph_item=graph_item,
                    stage=SAMPLE_STAGE,
                    annealing_time=args.annealing_time_us,
                    chain_multiplier=args.chain_strength_prefactor,
                    gauge_index=gauge_index,
                )
                qpu.checkpoint_run_row(paths, rows, row)
                if row.get("status") != "ok":
                    print(f"[{SAMPLE_STAGE}] FAILED: {row.get('error')}", flush=True)
            del build
            gc.collect()

    write_summaries(args, manifest)
    print(
        f"Controlled campaign complete: access={completed_access_seconds(rows):.3f} s"
    )
    print(f"Output: {args.out_dir}")


def print_status(args: argparse.Namespace) -> None:
    paths = qpu.paths_for(args.out_dir)
    extras = extra_paths(args.out_dir)
    print(f"Output: {args.out_dir}")
    print(f"Config: {'present' if paths['config'].exists() else 'missing'}")
    print(f"Embeddings: {'present' if paths['embeddings'].exists() else 'missing'}")
    print(f"Manifest: {'present' if extras['manifest'].exists() else 'missing'}")
    rows = qpu.read_csv(paths["runs"])
    ok_rows = [
        row
        for row in rows
        if row.get("stage") == SAMPLE_STAGE and row.get("status") == "ok"
    ]
    failed_rows = [
        row
        for row in rows
        if row.get("stage") == SAMPLE_STAGE and row.get("status") == "failed"
    ]
    if not extras["manifest"].exists():
        print(f"QPU rows: {len(ok_rows)} successful, {len(failed_rows)} failed")
        return
    manifest = read_json(extras["manifest"])
    validate_manifest_parameters(args, manifest)
    expected = sum(len(item["targets"]) for item in manifest["conditions"])
    expected *= len(FORMULATIONS) * args.gauges
    print(f"QPU submissions: {len(ok_rows)}/{expected} successful, {len(failed_rows)} failed")
    print(f"Recorded QPU access: {completed_access_seconds(rows):.3f} s")
    for item in manifest["conditions"]:
        condition_expected = len(item["targets"]) * len(FORMULATIONS) * args.gauges
        condition_ok = sum(row.get("condition") == item["condition"] for row in ok_rows)
        print(
            f"  {item['condition']}: {condition_ok}/{condition_expected}; "
            f"targets={len(item['targets'])}"
        )
    write_summaries(args, manifest)
    print(f"Summaries: {extras['target_summary']}, {extras['paper_summary']}")


def parse_args() -> argparse.Namespace:
    script_dir = Path(__file__).resolve().parent
    default_manifest = (
        script_dir.parent.parent
        / "data"
        / "qpu"
        / "raw"
        / "main"
        / "target_manifest.json"
    )
    prior_main = script_dir.parents[1] / "data" / "qpu" / "raw" / "initial_and_pilot"
    prior_extension = script_dir.parents[1] / "data" / "qpu" / "raw" / "new_runs" / "keccak_QPU_target_extension"
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--stage",
        required=True,
        choices=("self-test", "embed", "preflight", "run", "status"),
    )
    parser.add_argument("--solver", default="")
    parser.add_argument("--topology-type", choices=("pegasus", "zephyr"), default=None)
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=script_dir.parents[1] / "data" / "qpu" / "raw" / "new_runs" / "keccak_QPU_fixed_DP_PP",
    )
    parser.add_argument(
        "--target-manifest-template",
        type=Path,
        default=default_manifest if default_manifest.exists() else None,
        help="Fixed target manifest used by the paper",
    )
    parser.add_argument(
        "--reuse-embeddings-from",
        type=Path,
        default=prior_main,
        help="Read-only prior run used to reuse matching embeddings",
    )
    parser.add_argument("--no-reuse-embeddings", action="store_true")
    parser.add_argument(
        "--reference-run-dirs",
        type=Path,
        nargs="*",
        default=(prior_main, prior_extension),
        help="Read-only prior runs used to recover the original target sets",
    )
    parser.add_argument("--targets-w2", type=int, default=54)
    parser.add_argument("--selection-seed", type=int, default=20260908)
    parser.add_argument("--embedding-seeds", type=int, default=20)
    parser.add_argument("--embedding-timeout", type=int, default=60)
    parser.add_argument("--annealing-time-us", type=float, default=100.0)
    parser.add_argument("--chain-strength-prefactor", type=float, default=1.0)
    parser.add_argument("--gauges", type=int, default=4)
    parser.add_argument("--reads", type=int, default=250)
    parser.add_argument("--qpu-budget-seconds", type=float, default=240.0)
    parser.add_argument("--seed", type=int, default=20260719)
    parser.add_argument("--and-penalty-weight", type=float, default=6.0)
    parser.add_argument("--chi-penalty-weight", type=float, default=1.0)
    parser.add_argument("--xor-penalty-weight", type=float, default=1.0)
    parser.add_argument("--confirm-qpu", action="store_true")
    parser.add_argument("--retry-failed", action="store_true")
    args = parser.parse_args()

    args.out_dir = args.out_dir.expanduser().resolve()
    if args.target_manifest_template is not None:
        args.target_manifest_template = (
            args.target_manifest_template.expanduser().resolve()
        )
    args.reuse_embeddings_from = args.reuse_embeddings_from.expanduser().resolve()
    args.reference_run_dirs = tuple(
        path.expanduser().resolve() for path in args.reference_run_dirs
    )
    if args.targets_w2 < 1:
        raise ValueError("--targets-w2 must be positive")
    if args.embedding_seeds < 1 or args.embedding_timeout < 1:
        raise ValueError("Embedding seeds and timeout must be positive")
    if args.annealing_time_us <= 0 or args.chain_strength_prefactor <= 0:
        raise ValueError("Annealing time and chain-strength prefactor must be positive")
    if args.gauges < 1 or args.reads < 1 or args.qpu_budget_seconds <= 0:
        raise ValueError("Gauges, reads, and QPU budget must be positive")

    # Compatibility fields expected by the imported checkpointed QPU runner.
    args.main_target_seed_values = ()
    args.annealing_time_values = (args.annealing_time_us,)
    args.chain_multiplier_values = (args.chain_strength_prefactor,)
    args.pilot_gauges = args.gauges
    args.main_gauges = args.gauges
    return args


def main() -> None:
    args = parse_args()
    if args.stage == "self-test":
        run_self_test(args)
    elif args.stage == "embed":
        run_embed(args)
    elif args.stage == "preflight":
        run_preflight(args)
    elif args.stage == "run":
        run_qpu(args)
    elif args.stage == "status":
        print_status(args)
    else:
        raise AssertionError(args.stage)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("Interrupted; completed submissions remain checkpointed.", file=sys.stderr)
        raise SystemExit(130)
