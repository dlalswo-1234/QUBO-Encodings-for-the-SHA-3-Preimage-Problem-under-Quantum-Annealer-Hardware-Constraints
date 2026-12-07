#!/usr/bin/env python3
"""Recompute the paper tables, Figure 2 point set, and validation claims."""

from __future__ import annotations

import argparse
import csv
import json
import os
import statistics
from collections import defaultdict
from pathlib import Path
from typing import Any, Iterable


FORMULATIONS = ("DB", "DP", "PB", "PP")
ENCODING_PAIRS = {
    "chi_comp": (("DP", "DB"), ("PP", "PB")),
    "theta_comp": (("PB", "DB"), ("PP", "DP")),
}


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def percentage(compact: str | float, conventional: str | float) -> float:
    compact_value = float(compact)
    conventional_value = float(conventional)
    return 100.0 * (compact_value - conventional_value) / conventional_value


def selected_embeddings(data_dir: Path) -> dict[tuple[Any, ...], dict[str, str]]:
    paths = (
        data_dir / "classic" / "raw" / "uniform" / "Z16_P16" / "keccak_embedding.csv",
        data_dir / "classic" / "raw" / "uniform" / "Z12" / "keccak_z12_embedding.csv",
        data_dir / "classic" / "raw" / "uniform" / "Z12_w1_w2" / "keccak_z12_embedding.csv",
    )
    selected: dict[tuple[Any, ...], dict[str, str]] = {}
    for path in paths:
        for row in read_csv(path):
            if int(row["target_seed"]) >= 5:
                continue
            if row["embedding_status"] != "embedded":
                continue
            if row["selected_embedding"] != "True":
                continue
            key = (
                int(row["lane_width"]),
                int(row["rounds"]),
                row["topology"],
                int(row["target_seed"]),
                row["formulation"],
            )
            if key in selected:
                raise ValueError(f"Duplicate selected embedding: {key}")
            selected[key] = row
    return selected


def logical_rows(data_dir: Path) -> dict[tuple[int, int, str], dict[str, str]]:
    path = data_dir / "classic" / "raw" / "uniform" / "Z16_P16" / "keccak_logical.csv"
    return {
        (int(row["lane_width"]), int(row["rounds"]), row["formulation"]): row
        for row in read_csv(path)
        if row["build_status"] == "built"
    }


def table_i(logical: dict[tuple[int, int, str], dict[str, str]]) -> dict[str, Any]:
    return {
        formulation: {
            "logical_variables": int(logical[(64, 24, formulation)]["logical_variables"]),
            "logical_couplers": int(logical[(64, 24, formulation)]["logical_couplers"]),
        }
        for formulation in FORMULATIONS
    }


def table_ii(
    logical: dict[tuple[int, int, str], dict[str, str]],
    embeddings: dict[tuple[Any, ...], dict[str, str]],
) -> dict[str, Any]:
    output: dict[str, Any] = {}
    for encoding, pairs in ENCODING_PAIRS.items():
        output[encoding] = {}
        for round_class, predicate in (
            ("R=1", lambda rounds: rounds == 1),
            ("R>=2", lambda rounds: rounds >= 2),
        ):
            logical_variables: list[float] = []
            logical_couplers: list[float] = []
            physical_qubits: list[float] = []
            maximum_chain: list[float] = []
            for compact, conventional in pairs:
                for (lane_width, rounds, formulation), compact_row in logical.items():
                    if formulation != compact or not predicate(rounds):
                        continue
                    conventional_row = logical[(lane_width, rounds, conventional)]
                    logical_variables.append(
                        percentage(
                            compact_row["logical_variables"],
                            conventional_row["logical_variables"],
                        )
                    )
                    logical_couplers.append(
                        percentage(
                            compact_row["logical_couplers"],
                            conventional_row["logical_couplers"],
                        )
                    )

                common = {
                    (w, rounds, topology, target)
                    for w, rounds, topology, target, formulation in embeddings
                    if formulation == compact
                } & {
                    (w, rounds, topology, target)
                    for w, rounds, topology, target, formulation in embeddings
                    if formulation == conventional
                }
                condition_values: dict[tuple[Any, ...], tuple[list[float], list[float]]]
                condition_values = defaultdict(lambda: ([], []))
                for w, rounds, topology, target in common:
                    if not predicate(rounds):
                        continue
                    compact_row = embeddings[(w, rounds, topology, target, compact)]
                    conventional_row = embeddings[
                        (w, rounds, topology, target, conventional)
                    ]
                    values = condition_values[(w, rounds, topology)]
                    values[0].append(
                        percentage(
                            compact_row["physical_qubits"],
                            conventional_row["physical_qubits"],
                        )
                    )
                    values[1].append(
                        percentage(
                            compact_row["chain_length_max"],
                            conventional_row["chain_length_max"],
                        )
                    )
                physical_qubits.extend(
                    statistics.median(values[0]) for values in condition_values.values()
                )
                maximum_chain.extend(
                    statistics.median(values[1]) for values in condition_values.values()
                )

            output[encoding][round_class] = {
                "delta_logical_variables_percent": round(
                    statistics.median(logical_variables), 1
                ),
                "delta_logical_couplers_percent": round(
                    statistics.median(logical_couplers), 1
                ),
                "delta_physical_qubits_percent": round(
                    statistics.median(physical_qubits), 1
                ),
                "delta_maximum_chain_percent": round(
                    statistics.median(maximum_chain), 1
                ),
            }
    return output


def table_iii(embeddings: dict[tuple[Any, ...], dict[str, str]]) -> dict[str, Any]:
    output: dict[str, Any] = {}
    for topology in ("pegasus_m16", "zephyr_m12", "zephyr_m16"):
        output[topology] = {}
        for lane_width in (1, 2, 4):
            frontiers: dict[str, int] = {}
            for formulation in FORMULATIONS:
                successful_rounds = [
                    rounds
                    for rounds in range(1, 25)
                    if all(
                        (lane_width, rounds, topology, target, formulation)
                        in embeddings
                        for target in range(5)
                    )
                ]
                frontiers[formulation] = max(successful_rounds, default=0)
            output[topology][str(lane_width)] = frontiers
    return output


def figure_ii(
    logical: dict[tuple[int, int, str], dict[str, str]],
    embeddings: dict[tuple[Any, ...], dict[str, str]],
) -> dict[str, Any]:
    points: list[dict[str, Any]] = []
    conditions = sorted({(w, rounds) for w, rounds, _ in logical})
    for topology in ("pegasus_m16", "zephyr_m12", "zephyr_m16"):
        for lane_width, rounds in conditions:
            physical_changes = []
            for target in range(5):
                conventional_key = (lane_width, rounds, topology, target, "DP")
                compact_key = (lane_width, rounds, topology, target, "PP")
                if conventional_key not in embeddings or compact_key not in embeddings:
                    continue
                physical_changes.append(
                    percentage(
                        embeddings[compact_key]["physical_qubits"],
                        embeddings[conventional_key]["physical_qubits"],
                    )
                )
            if len(physical_changes) != 5:
                continue
            points.append(
                {
                    "topology": topology,
                    "lane_width": lane_width,
                    "rounds": rounds,
                    "delta_logical_couplers_percent": round(
                        percentage(
                            logical[(lane_width, rounds, "PP")]["logical_couplers"],
                            logical[(lane_width, rounds, "DP")]["logical_couplers"],
                        ),
                        3,
                    ),
                    "delta_physical_qubits_percent": round(
                        statistics.median(physical_changes), 3
                    ),
                }
            )
    return {
        "one_round_count": sum(point["rounds"] == 1 for point in points),
        "multi_round_count": sum(point["rounds"] >= 2 for point in points),
        "one_round_signs_match": all(
            point["delta_logical_couplers_percent"] < 0
            and point["delta_physical_qubits_percent"] < 0
            for point in points
            if point["rounds"] == 1
        ),
        "multi_round_signs_match": all(
            point["delta_logical_couplers_percent"] > 0
            and point["delta_physical_qubits_percent"] > 0
            for point in points
            if point["rounds"] >= 2
        ),
        "points": points,
    }


def analytical_check(
    logical: dict[tuple[int, int, str], dict[str, str]]
) -> dict[str, Any]:
    mismatches = []
    for (lane_width, rounds, formulation), compact in logical.items():
        if formulation != "PP":
            continue
        conventional = logical[(lane_width, rounds, "DP")]
        delta_variables = int(compact["logical_variables"]) - int(
            conventional["logical_variables"]
        )
        delta_couplers = int(compact["logical_couplers"]) - int(
            conventional["logical_couplers"]
        )
        expected_variables = -(5 * rounds + 2) * lane_width
        expected_couplers = (235 * rounds - 249) * lane_width
        if (delta_variables, delta_couplers) != (
            expected_variables,
            expected_couplers,
        ):
            mismatches.append((lane_width, rounds))
    return {"conditions_checked": 126, "mismatches": mismatches}


def round_aware(data_dir: Path) -> dict[str, Any]:
    root = data_dir / "classic" / "raw" / "first_only" / "initial_10"
    output: dict[str, Any] = {}
    for directory in sorted(path for path in root.iterdir() if path.is_dir()):
        rows = read_csv(directory / "keccak_embedding.csv")
        embedded_targets = {
            int(row["target_seed"])
            for row in rows
            if row["embedding_status"] == "embedded"
            and row["embedding_found"] == "True"
        }
        output[directory.name] = {
            "embedded_targets": len(embedded_targets),
            "strict_five_target_success": len(embedded_targets) == 5,
        }
    return output


def qpu_table(data_dir: Path) -> dict[str, Any]:
    root = data_dir / "qpu" / "raw" / "main"
    rows = read_csv(root / "qpu_runs.csv")
    grouped: dict[tuple[str, str], list[float]] = defaultdict(list)
    for row in rows:
        if row["status"] != "ok":
            continue
        grouped[(row["condition"], row["formulation"])].append(
            100.0 * float(row["chain_break_fraction_mean"])
        )
    values = {
        f"{condition}|{formulation}": round(statistics.mean(samples), 3)
        for (condition, formulation), samples in sorted(grouped.items())
    }
    raw_count = sum(
        name.endswith(".json.gz")
        for _, _, files in os.walk(root / "raw_samples")
        for name in files
    )
    return {
        "qpu_submission_rows": len(rows),
        "raw_sample_files": raw_count,
        "mean_chain_break_fraction_percent": values,
    }


def expected_results() -> dict[str, Any]:
    return {
        "table_i": {
            "DB": {"logical_variables": 261526, "logical_couplers": 1104870},
            "DP": {"logical_variables": 187414, "logical_couplers": 808738},
            "PB": {"logical_variables": 253718, "logical_couplers": 1449894},
            "PP": {"logical_variables": 179606, "logical_couplers": 1153762},
        },
        "table_ii": {
            "chi_comp": {
                "R=1": {
                    "delta_logical_variables_percent": -14.1,
                    "delta_logical_couplers_percent": -22.5,
                    "delta_physical_qubits_percent": -18.0,
                    "delta_maximum_chain_percent": -10.1,
                },
                "R>=2": {
                    "delta_logical_variables_percent": -28.2,
                    "delta_logical_couplers_percent": -23.4,
                    "delta_physical_qubits_percent": -25.4,
                    "delta_maximum_chain_percent": -17.9,
                },
            },
            "theta_comp": {
                "R=1": {
                    "delta_logical_variables_percent": -12.4,
                    "delta_logical_couplers_percent": -12.2,
                    "delta_physical_qubits_percent": -14.7,
                    "delta_maximum_chain_percent": 0.0,
                },
                "R>=2": {
                    "delta_logical_variables_percent": -4.2,
                    "delta_logical_couplers_percent": 32.6,
                    "delta_physical_qubits_percent": 14.0,
                    "delta_maximum_chain_percent": 20.0,
                },
            },
        },
        "qpu": {
            "W1R1|DP": 1.347,
            "W1R1|PP": 2.021,
            "W1R2|DP": 2.887,
            "W1R2|PP": 13.536,
            "W1R4|DP": 2.414,
            "W1R4|PP": 8.669,
            "W2R1|DP": 0.591,
            "W2R1|PP": 1.492,
            "W2R2|DP": 3.022,
            "W2R2|PP": 6.453,
            "W2R3|DP": 2.032,
            "W2R3|PP": 8.060,
        },
    }


def verify(results: dict[str, Any]) -> None:
    expected = expected_results()
    if results["table_i"] != expected["table_i"]:
        raise AssertionError("Table I differs from the paper")
    if results["table_ii"] != expected["table_ii"]:
        raise AssertionError("Table II differs from the paper")
    if (
        results["figure_ii"]["one_round_count"],
        results["figure_ii"]["multi_round_count"],
    ) != (17, 28):
        raise AssertionError("Figure 2 point counts differ from the paper")
    if not results["figure_ii"]["one_round_signs_match"]:
        raise AssertionError("Figure 2 one-round sign check failed")
    if not results["figure_ii"]["multi_round_signs_match"]:
        raise AssertionError("Figure 2 multi-round sign check failed")
    if results["analytical_check"]["mismatches"]:
        raise AssertionError("Analytical formulas do not match all QUBOs")
    ra_successes = [
        name
        for name, item in results["round_aware"].items()
        if item["strict_five_target_success"]
    ]
    if ra_successes != ["Z16_w1_R12", "Z16_w2_R5"]:
        raise AssertionError("Round-aware successes differ from the paper")
    if results["qpu"]["qpu_submission_rows"] != 1576:
        raise AssertionError("Unexpected QPU submission count")
    if results["qpu"]["raw_sample_files"] != 1576:
        raise AssertionError("Unexpected QPU raw-sample count")
    if results["qpu"]["mean_chain_break_fraction_percent"] != expected["qpu"]:
        raise AssertionError("QPU chain-break table differs from the paper")


def parse_args() -> argparse.Namespace:
    script_dir = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=script_dir.parent / "data",
    )
    parser.add_argument("--output", type=Path)
    parser.add_argument("--check-paper", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    data_dir = args.data_dir.expanduser().resolve()
    logical = logical_rows(data_dir)
    embeddings = selected_embeddings(data_dir)
    results = {
        "table_i": table_i(logical),
        "table_ii": table_ii(logical, embeddings),
        "table_iii": table_iii(embeddings),
        "figure_ii": figure_ii(logical, embeddings),
        "analytical_check": analytical_check(logical),
        "round_aware": round_aware(data_dir),
        "qpu": qpu_table(data_dir),
    }
    if args.check_paper:
        verify(results)
        print("All reported paper values match the curated data.")
    rendered = json.dumps(results, indent=2, sort_keys=True)
    if args.output:
        args.output.expanduser().resolve().write_text(rendered + "\n", encoding="utf-8")
    else:
        print(rendered)


if __name__ == "__main__":
    main()
