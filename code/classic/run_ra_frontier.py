#!/usr/bin/env python3
"""Run the nine round-aware frontier probes reported in the paper."""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path


PROBES = (
    ("P16_w1_R9", 1, 9, "pegasus", 16),
    ("P16_w2_R4", 2, 4, "pegasus", 16),
    ("P16_w4_R3", 4, 3, "pegasus", 16),
    ("Z12_w1_R10", 1, 10, "zephyr", 12),
    ("Z12_w2_R5", 2, 5, "zephyr", 12),
    ("Z12_w4_R3", 4, 3, "zephyr", 12),
    ("Z16_w1_R12", 1, 12, "zephyr", 16),
    ("Z16_w2_R5", 2, 5, "zephyr", 16),
    ("Z16_w4_R3", 4, 3, "zephyr", 16),
)


def parse_args() -> argparse.Namespace:
    script_dir = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=script_dir.parents[1] / "data" / "classic" / "raw" / "new_runs" / "RA_frontier",
    )
    parser.add_argument("--build-jobs", type=int, default=1)
    parser.add_argument("--jobs", type=int, default=1)
    parser.add_argument(
        "--only",
        nargs="*",
        choices=[probe[0] for probe in PROBES],
        help="Run only the named probes; omission runs all nine.",
    )
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--self-test", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    script_dir = Path(__file__).resolve().parent
    runner = script_dir / "run_keccak_experiment.py"
    if args.self_test:
        subprocess.run(
            [
                sys.executable,
                str(runner),
                "--self-test",
                "--formulations",
                "RA",
                "--no-logical-sa",
                "--no-embedded-sa",
            ],
            check=True,
        )
        return

    selected = set(args.only or [probe[0] for probe in PROBES])
    out_root = args.out_dir.expanduser().resolve()
    for name, lane_width, rounds, topology, topology_size in PROBES:
        if name not in selected:
            continue
        probe_dir = out_root / name
        command = [
            sys.executable,
            str(runner),
            "--stage",
            "all",
            "--lane-widths",
            str(lane_width),
            "--rounds",
            str(rounds),
            "--formulations",
            "RA",
            "--target-seeds",
            "0:4",
            "--topologies",
            topology,
            "--embedding-seeds",
            "10",
            "--embedding-timeout",
            "60",
            "--build-jobs",
            str(args.build_jobs),
            "--jobs",
            str(args.jobs),
            "--no-logical-sa",
            "--no-embedded-sa",
            "--out-dir",
            str(probe_dir),
        ]
        if topology == "pegasus":
            command.extend(("--pegasus-size", str(topology_size)))
        else:
            command.extend(("--zephyr-size", str(topology_size)))
        if args.overwrite:
            command.append("--overwrite")
        elif (probe_dir / "keccak_config.json").exists():
            command.append("--resume")
        print(f"[{name}] {' '.join(command)}", flush=True)
        subprocess.run(command, check=True)


if __name__ == "__main__":
    main()
