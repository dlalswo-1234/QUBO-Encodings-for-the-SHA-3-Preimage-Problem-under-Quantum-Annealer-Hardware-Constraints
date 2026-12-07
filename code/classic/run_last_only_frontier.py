"""Run the last-only theta controls from the Keccak_to_QUBO repository root."""
import argparse
import csv
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "code" / "classic"))
import run_keccak_experiment as experiment


PROBES = {"Z16_w1_R12": (1, 12), "Z16_w2_R5": (2, 5)}


def last_only_builder(width, name):
    if name != "compact_last_only":
        return original_builder(width, name)
    compact = experiment.theta.pattern_flat_delta_builder(width)
    conventional = experiment.theta.runner.builder_for_lane_width(width)

    class LastOnlyTheta(compact):
        def add_theta(self, source_state, round_index):
            if round_index == self.rounds - 1:
                return super().add_theta(source_state, round_index)
            return conventional.add_theta(self, source_state, round_index)

    return LastOnlyTheta


original_builder = experiment.theta.builder_for_formulation
experiment.theta.builder_for_formulation = last_only_builder
experiment.FORMULATIONS["RL"] = ("compact_last_only", "chi_opt")
experiment.BASE_EXPERIMENT_ID = experiment.PROTOCOL_IDS["last_only"]


def records(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def run_probe(name):
    width, rounds = PROBES[name]
    filename = "keccak_embedding.csv"
    baseline = records(ROOT / "data" / "classic" / "raw" / "first_only" / "initial_10" / name / filename)
    reference = {(int(r["target_seed"]), int(r["embedding_seed"])): r for r in baseline
                 if r["formulation"] == "RA" and r["topology"] == "zephyr_m16"}
    keys = {(target, attempt) for target in range(5) for attempt in range(10)}
    if set(reference) != keys:
        raise ValueError(f"{name}: expected 50 archived first-only attempts")

    def reference_seed(*, target_seed, seed_index, **kwargs):
        return int(reference[target_seed, seed_index]["minorminer_seed"])

    experiment.embedding_seed_value = reference_seed
    dest = ROOT / "data" / "classic" / "raw" / "new_runs" / "placement" / "last_only" / name
    sys.argv = [sys.argv[0], "--stage", "all", "--formulations", "RL",
                "--lane-widths", str(width), "--rounds", str(rounds),
                "--seed", "20260719", "--round-schedule", "last",
                "--target-seeds", "0:4", "--topologies", "zephyr", "--zephyr-size", "16",
                "--embedding-seeds", "10", "--embedding-timeout", "60",
                "--build-jobs", "1", "--jobs", "2", "--no-logical-sa", "--no-embedded-sa",
                "--out-dir", str(dest)]
    if (dest / "keccak_config.json").exists():
        sys.argv.append("--resume")
    experiment.main()
    rows = records(dest / filename)
    seen = set()
    for row in rows:
        key = int(row["target_seed"]), int(row["embedding_seed"])
        if row["formulation"] != "RL" or row["embedding_status"] not in {"embedded", "embedding_failed"}:
            raise RuntimeError(f"{name}: invalid attempt {key}: {row['embedding_status']}")
        if any(row[col] != reference[key][col] for col in ("target_hash", "target_message", "minorminer_seed")):
            raise RuntimeError(f"{name}: unmatched target or minorminer seed {key}")
        seen.add(key)
    if seen != keys or len(rows) != len(keys):
        raise RuntimeError(f"{name}: incomplete or duplicate attempt records")
    successes = {r["target_seed"] for r in rows if r["embedding_found"].lower() == "true"}
    print(f"{name}: last-only {len(successes)}/5 target instances embedded; 50 paired attempts. {dest}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--only", choices=list(PROBES), nargs="+", default=list(PROBES))
    for probe in parser.parse_args().only:
        run_probe(probe)
