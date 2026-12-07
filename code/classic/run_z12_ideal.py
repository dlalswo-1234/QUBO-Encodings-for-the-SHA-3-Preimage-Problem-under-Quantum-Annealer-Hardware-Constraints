#!/usr/bin/env python3
"""Ideal-Z12 follow-up experiment for the Keccak study.

This runner reuses the completed logical-reference CSV from the main
campaign.  A target-specific QUBO is rebuilt only when its reference logical
variable count is smaller than the 4,800 nodes of an ideal Zephyr Z12 graph.
The script never connects to or submits a problem to a D-Wave QPU.

Default campaign:

    lane widths       z = 4, 8, 16, 32, 64
    rate              r = 17z
    message/digest    m = h = 4z
    rounds            1 through full Keccak-p rounds
    target seeds      0 through 4
    embedding seeds   10 per target and formulation
    topology          ideal dwave_networkx.zephyr_graph(12)

Stages are intentionally separated.  ``embedding`` performs the complete
ideal-Z12 embedding sweep without SA.  ``frontier-sa`` runs logical and
embedded SA only for selected paired-frontier conditions after embeddings
exist.  ``all`` performs both in that order.  CSV files are checkpointed after
every condition and can be resumed safely.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

import run_keccak_experiment as experiment
import run_state_width_iota_embedding as core


EXPERIMENT_ID = experiment.PROTOCOL_IDS["z12"]
TOPOLOGY_LABEL = "zephyr_m12"
IDEAL_Z12_NODES = 4_800
IDEAL_Z12_EDGES = 45_864
DEFAULT_FRONTIER = "4:7,8:4,16:2,32:1,64:1"

# The imported shared runner supplies all formulation, embedding, and SA logic.
# Give those shared functions a campaign-specific identifier and seed domain.
experiment.EXPERIMENT_ID = EXPERIMENT_ID


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def parse_frontier_conditions(spec: str) -> tuple[tuple[int, int], ...]:
    conditions: list[tuple[int, int]] = []
    for part in spec.split(","):
        token = part.strip()
        if not token:
            continue
        fields = token.split(":")
        if len(fields) != 2:
            raise ValueError(
                "Frontier conditions must be comma-separated z:R pairs"
            )
        lane_width, rounds = (int(value.strip()) for value in fields)
        pair = (lane_width, rounds)
        if pair not in conditions:
            conditions.append(pair)
    if not conditions:
        raise ValueError("At least one frontier condition is required")
    return tuple(conditions)


def output_paths(out_dir: Path) -> dict[str, Path]:
    return {
        "config": out_dir / "keccak_z12_config.json",
        "logical": out_dir / "keccak_z12_logical_reference.csv",
        "embedding": out_dir / "keccak_z12_embedding.csv",
        "sa": out_dir / "keccak_z12_sa.csv",
    }


def load_source_config(logical_csv: Path) -> dict[str, Any] | None:
    config_path = logical_csv.parent / "keccak_config.json"
    if not config_path.exists():
        return None
    return json.loads(config_path.read_text(encoding="utf-8"))


def validate_source_config(
    source_config: dict[str, Any] | None,
    args: argparse.Namespace,
) -> None:
    if source_config is None:
        print(
            "WARNING: source config was not found next to the logical CSV; "
            "validating provenance from CSV rows only."
        )
        return

    source_args = source_config.get("arguments", {})
    expected = {
        "seed": args.seed,
        "reference_target_seed": args.reference_target_seed,
        "round_schedule": args.round_schedule,
        "and_penalty_weight": args.and_penalty_weight,
        "chi_penalty_weight": args.chi_penalty_weight,
        "xor_penalty_weight": args.xor_penalty_weight,
        "normalize_coefficients": args.normalize_coefficients,
    }
    mismatches = []
    for key, expected_value in expected.items():
        if key in source_args and source_args[key] != expected_value:
            mismatches.append(
                f"{key}: source={source_args[key]!r}, "
                f"requested={expected_value!r}"
            )
    if mismatches:
        raise RuntimeError(
            "The source logical campaign does not match this Z12 campaign:\n"
            + "\n".join(f"  - {item}" for item in mismatches)
        )


def validate_reference_row(
    row: dict[str, Any],
    *,
    lane_width: int,
    rounds: int,
    formulation: str,
    args: argparse.Namespace,
) -> None:
    parameters = experiment.scaled_parameters(lane_width)
    expected = {
        "state_width": parameters["state_width"],
        "rounds": rounds,
        "rate_bits": parameters["rate_bits"],
        "capacity_bits": parameters["capacity_bits"],
        "message_bits": parameters["message_bits"],
        "hash_bits": parameters["hash_bits"],
        "target_seed": args.reference_target_seed,
    }
    for field, expected_value in expected.items():
        if int(row[field]) != expected_value:
            raise RuntimeError(
                f"Source row {lane_width=}, {rounds=}, {formulation=} has "
                f"{field}={row[field]!r}; expected {expected_value}"
            )
    if str(row["round_schedule"]) != args.round_schedule:
        raise RuntimeError(
            f"Source row uses round_schedule={row['round_schedule']!r}; "
            f"expected {args.round_schedule!r}"
        )
    if str(row["build_status"]) != "built":
        raise RuntimeError(
            f"Source row was not built: {lane_width=}, {rounds=}, "
            f"{formulation=}, status={row['build_status']!r}"
        )
    if not str(row.get("logical_variables", "")):
        raise RuntimeError("Source row has no logical-variable count")


def prepare_reference_rows(
    source_rows: list[dict[str, Any]],
    *,
    run_hash: str,
    args: argparse.Namespace,
) -> tuple[list[dict[str, Any]], str]:
    source_hashes = {
        str(row.get("run_config_hash", ""))
        for row in source_rows
        if str(row.get("run_config_hash", ""))
    }
    if len(source_hashes) != 1:
        raise RuntimeError(
            "The logical CSV must contain exactly one source run_config_hash; "
            f"found {sorted(source_hashes)!r}"
        )
    source_run_hash = next(iter(source_hashes))

    lookup: dict[tuple[int, int, int, str], dict[str, Any]] = {}
    for row in source_rows:
        try:
            key = (
                int(row["lane_width"]),
                int(row["rounds"]),
                int(row["target_seed"]),
                str(row["formulation"]),
            )
        except (KeyError, TypeError, ValueError) as exc:
            raise RuntimeError(f"Malformed source logical row: {exc}") from exc
        if key in lookup:
            raise RuntimeError(f"Duplicate logical-reference condition: {key}")
        lookup[key] = row

    selected: list[dict[str, Any]] = []
    missing: list[tuple[int, int, str]] = []
    for lane_width in core.parse_int_values(args.lane_widths):
        for rounds in experiment.parse_round_spec(args.rounds, lane_width):
            for formulation in args.formulations:
                key = (
                    lane_width,
                    rounds,
                    args.reference_target_seed,
                    formulation,
                )
                row = lookup.get(key)
                if row is None:
                    missing.append((lane_width, rounds, formulation))
                    continue
                validate_reference_row(
                    row,
                    lane_width=lane_width,
                    rounds=rounds,
                    formulation=formulation,
                    args=args,
                )
                copied = dict(row)
                copied["run_config_hash"] = run_hash
                copied["experiment_id"] = EXPERIMENT_ID
                selected.append(copied)
    if missing:
        preview = ", ".join(
            f"z={z}/R={rounds}/{formulation}"
            for z, rounds, formulation in missing[:12]
        )
        suffix = " ..." if len(missing) > 12 else ""
        raise RuntimeError(
            f"Source logical CSV is missing {len(missing)} requested rows: "
            f"{preview}{suffix}"
        )
    return selected, source_run_hash


def campaign_hash(
    args: argparse.Namespace,
    *,
    source_csv_sha256: str,
    source_run_hash: str,
) -> str:
    payload = {
        "experiment_id": EXPERIMENT_ID,
        "source_csv_sha256": source_csv_sha256,
        "source_run_config_hash": source_run_hash,
        "state_bit_order": core.STATE_BIT_ORDER,
        "lane_widths": args.lane_widths,
        "rounds": args.rounds,
        "round_schedule": args.round_schedule,
        "formulations": list(args.formulations),
        "reference_target_seed": args.reference_target_seed,
        "target_seeds": args.target_seeds,
        "topology": TOPOLOGY_LABEL,
        "embedding_seeds": args.embedding_seeds,
        "embedding_timeout": args.embedding_timeout,
        "frontier_conditions": [list(pair) for pair in args.frontier_pairs],
        "reads": args.reads,
        "sweeps": args.sweeps,
        "chain_strengths": list(args.chain_strength_values),
        "logical_sa": args.logical_sa,
        "embedded_sa": args.embedded_sa,
        "seed": args.seed,
        "and_penalty_weight": args.and_penalty_weight,
        "chi_penalty_weight": args.chi_penalty_weight,
        "xor_penalty_weight": args.xor_penalty_weight,
        "normalize_coefficients": args.normalize_coefficients,
        "parameter_rule": {
            "state_width": "25*z",
            "rate_bits": "17*z",
            "capacity_bits": "8*z",
            "message_bits": "4*z",
            "hash_bits": "4*z",
        },
    }
    encoded = json.dumps(payload, sort_keys=True).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()[:16]


def validate_frontier(args: argparse.Namespace) -> None:
    requested_widths = set(core.parse_int_values(args.lane_widths))
    for lane_width, rounds in args.frontier_pairs:
        if lane_width not in requested_widths:
            raise ValueError(
                f"Frontier z={lane_width} is absent from --lane-widths"
            )
        requested_rounds = set(experiment.parse_round_spec(args.rounds, lane_width))
        if rounds not in requested_rounds:
            raise ValueError(
                f"Frontier z={lane_width},R={rounds} is absent from --rounds"
            )


def self_test(args: argparse.Namespace) -> None:
    experiment.self_test(args)
    topologies = core.topology_graphs(
        ("zephyr",),
        pegasus_size=16,
        zephyr_size=12,
    )
    nodes, edges, _, _ = topologies[TOPOLOGY_LABEL]
    observed = (len(nodes), len(edges))
    expected = (IDEAL_Z12_NODES, IDEAL_Z12_EDGES)
    if observed != expected:
        raise AssertionError(f"Ideal Z12 size {observed} != {expected}")
    print(
        "Z12 self-test passed: 4 formulations and ideal topology "
        f"({len(nodes)} nodes, {len(edges)} edges)."
    )


def run_embedding_stage(
    *,
    run_hash: str,
    logical_rows: list[dict[str, Any]],
    embedding_rows: list[dict[str, Any]],
    sa_rows: list[dict[str, Any]],
    paths: dict[str, Path],
    args: argparse.Namespace,
) -> None:
    stage_args = argparse.Namespace(**vars(args))
    stage_args.logical_sa = False
    stage_args.embedded_sa = False
    experiment.run_hardware_sweep(
        run_hash=run_hash,
        logical_rows=logical_rows,
        embedding_rows=embedding_rows,
        sa_rows=sa_rows,
        paths=paths,
        args=stage_args,
    )


def run_frontier_sa_stage(
    *,
    run_hash: str,
    logical_rows: list[dict[str, Any]],
    embedding_rows: list[dict[str, Any]],
    sa_rows: list[dict[str, Any]],
    paths: dict[str, Path],
    args: argparse.Namespace,
) -> None:
    for lane_width, rounds in args.frontier_pairs:
        stage_args = argparse.Namespace(**vars(args))
        stage_args.lane_widths = str(lane_width)
        stage_args.rounds = str(rounds)
        print(f"[frontier SA] z={lane_width} R={rounds}")
        experiment.run_hardware_sweep(
            run_hash=run_hash,
            logical_rows=logical_rows,
            embedding_rows=embedding_rows,
            sa_rows=sa_rows,
            paths=paths,
            args=stage_args,
        )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "ideal-Z12 embedding sweep using an existing logical CSV"
        )
    )
    parser.add_argument(
        "--stage",
        choices=["embedding", "frontier-sa", "all"],
        default="embedding",
    )
    parser.add_argument(
        "--logical-csv",
        type=Path,
        help="keccak_logical.csv from the completed main build",
    )
    parser.add_argument("--lane-widths", default="4,8,16,32,64")
    parser.add_argument(
        "--rounds",
        default="full",
        help="'full', a comma list, or an inclusive range such as 1:4",
    )
    parser.add_argument("--round-schedule", choices=["last"], default="last")
    parser.add_argument(
        "--formulations",
        nargs="+",
        choices=list(experiment.FORMULATIONS),
        default=list(experiment.FORMULATIONS),
    )
    parser.add_argument("--reference-target-seed", type=int, default=0)
    parser.add_argument("--target-seeds", default="0:4")
    parser.add_argument("--embedding-seeds", type=int, default=10)
    parser.add_argument("--embedding-timeout", type=int, default=60)
    parser.add_argument(
        "--jobs",
        type=int,
        default=2,
        help="parallel embedding processes; use 1 or 2 on a 16-GB machine",
    )
    parser.add_argument(
        "--frontier-conditions",
        default=DEFAULT_FRONTIER,
        help="comma-separated z:R pairs used by the frontier-sa stage",
    )
    parser.add_argument("--reads", type=int, default=500)
    parser.add_argument("--sweeps", type=int, default=5000)
    parser.add_argument("--chain-strengths", default="0.5,1,2")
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
        / "keccak_Z12",
    )
    parser.add_argument("--checkpoint-every", type=int, default=1)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument(
        "--max-hardware-conditions",
        type=int,
        default=0,
        help="test hook; zero means unlimited",
    )
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()

    # Compatibility fields required by the shared runner.
    args.topologies = ["zephyr"]
    args.pegasus_size = 16
    args.zephyr_size = 12
    args.build_jobs = 1
    args.stop_after_builds = 0
    args.chain_strength_values = experiment.parse_float_values(
        args.chain_strengths
    )
    args.frontier_pairs = parse_frontier_conditions(
        args.frontier_conditions
    )
    return args


def main() -> None:
    args = parse_args()
    experiment.validate_args(args)
    validate_frontier(args)
    if args.self_test:
        self_test(args)
        return
    if args.logical_csv is None:
        raise ValueError("--logical-csv is required unless --self-test is used")

    logical_csv = args.logical_csv.expanduser().resolve()
    if not logical_csv.is_file():
        raise FileNotFoundError(f"Logical CSV not found: {logical_csv}")
    source_config = load_source_config(logical_csv)
    validate_source_config(source_config, args)
    source_rows = experiment.read_csv(logical_csv)
    if not source_rows:
        raise RuntimeError(f"Logical CSV is empty: {logical_csv}")

    source_sha256 = sha256_file(logical_csv)
    source_hashes = {
        str(row.get("run_config_hash", ""))
        for row in source_rows
        if str(row.get("run_config_hash", ""))
    }
    if len(source_hashes) != 1:
        raise RuntimeError(
            "Logical CSV must contain one source run_config_hash before "
            "the Z12 campaign hash can be computed"
        )
    source_run_hash = next(iter(source_hashes))
    run_hash = campaign_hash(
        args,
        source_csv_sha256=source_sha256,
        source_run_hash=source_run_hash,
    )
    logical_rows, confirmed_source_hash = prepare_reference_rows(
        source_rows,
        run_hash=run_hash,
        args=args,
    )
    if confirmed_source_hash != source_run_hash:
        raise AssertionError("Source hash changed during validation")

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
            raise FileNotFoundError(f"No resumable Z12 run exists in {out_dir}")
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
        "topology": {
            "kind": "ideal",
            "family": "zephyr",
            "size": 12,
            "label": TOPOLOGY_LABEL,
            "nodes": IDEAL_Z12_NODES,
            "edges": IDEAL_Z12_EDGES,
            "qpu_submission": False,
        },
        "source": {
            "logical_csv": str(logical_csv),
            "logical_csv_sha256": source_sha256,
            "run_config_hash": source_run_hash,
            "config_found": source_config is not None,
        },
        "parameter_rule": {
            "state_width": "25*z",
            "rate_bits": "17*z",
            "capacity_bits": "8*z",
            "message_bits": "4*z",
            "hash_bits": "4*z",
        },
        "arguments": {
            key: str(value) if isinstance(value, Path) else value
            for key, value in vars(args).items()
            if key not in {"chain_strength_values", "frontier_pairs"}
        },
        "chain_strength_values": list(args.chain_strength_values),
        "frontier_pairs": [list(pair) for pair in args.frontier_pairs],
    }
    core.atomic_write_json(paths["config"], config)

    embedding_rows = experiment.read_csv(paths["embedding"])
    sa_rows = experiment.read_csv(paths["sa"])
    experiment.checkpoint(
        paths=paths,
        logical_rows=logical_rows,
        embedding_rows=embedding_rows,
        sa_rows=sa_rows,
    )

    print(
        f"Ideal Z12: {IDEAL_Z12_NODES} nodes, {IDEAL_Z12_EDGES} edges; "
        f"{len(logical_rows)} logical-reference rows"
    )
    eligible_rows = sum(
        int(row["logical_variables"]) < IDEAL_Z12_NODES
        for row in logical_rows
    )
    target_count = len(core.parse_int_values(args.target_seeds))
    print(
        f"Node-bound eligible: {eligible_rows} reference rows; "
        f"up to {eligible_rows * target_count * args.embedding_seeds} "
        "embedding attempts"
    )
    if args.stage in {"embedding", "all"}:
        run_embedding_stage(
            run_hash=run_hash,
            logical_rows=logical_rows,
            embedding_rows=embedding_rows,
            sa_rows=sa_rows,
            paths=paths,
            args=args,
        )
    if args.stage in {"frontier-sa", "all"}:
        run_frontier_sa_stage(
            run_hash=run_hash,
            logical_rows=logical_rows,
            embedding_rows=embedding_rows,
            sa_rows=sa_rows,
            paths=paths,
            args=args,
        )
    experiment.checkpoint(
        paths=paths,
        logical_rows=logical_rows,
        embedding_rows=embedding_rows,
        sa_rows=sa_rows,
    )
    print(f"Z12 run complete/checkpointed in {out_dir}")


if __name__ == "__main__":
    main()
