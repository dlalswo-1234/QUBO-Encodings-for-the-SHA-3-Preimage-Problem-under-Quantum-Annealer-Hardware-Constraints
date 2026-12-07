"""Run or check the middle-only theta placement controls on ideal Zephyr Z16."""
import argparse
import csv
from pathlib import Path
import sys


CLASSIC = Path(__file__).resolve().parent
ROOT = CLASSIC.parent.parent
sys.path.insert(0, str(CLASSIC))
import run_keccak_experiment as experiment


PROBES = {"Z16_w1_R12": (1, 12), "Z16_w2_R5": (2, 5)}
SCHEDULE = "compact_middle_lower_center"
original_builder = experiment.theta.builder_for_formulation


def middle_slot(rounds):
    """Zero-based center slot, choosing the earlier one for an even round count."""
    return (rounds - 1) // 2


def placement_builder(width, schedule):
    if schedule != SCHEDULE:
        return original_builder(width, schedule)
    compact = experiment.theta.pattern_flat_delta_builder(width)
    conventional = experiment.theta.runner.builder_for_lane_width(width)

    class MiddleOnlyTheta(compact):
        def add_theta(self, source_state, round_index):
            if round_index == middle_slot(self.rounds):
                return super().add_theta(source_state, round_index)
            return conventional.add_theta(self, source_state, round_index)

    return MiddleOnlyTheta


experiment.theta.builder_for_formulation = placement_builder
experiment.FORMULATIONS["RM"] = (SCHEDULE, "chi_opt")
experiment.BASE_EXPERIMENT_ID = experiment.PROTOCOL_IDS["middle_only"]


def indexed_attempts(path, formulation):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        result = {}
        for row in csv.DictReader(stream):
            if row["formulation"] != formulation or row["topology"] != "zephyr_m16":
                raise ValueError(f"Unexpected formulation or topology in {path}")
            key = int(row["target_seed"]), int(row["embedding_seed"])
            if key in result:
                raise ValueError(f"Duplicate attempt {key} in {path}")
            result[key] = row
    if set(result) != {(t, a) for t in range(5) for a in range(10)}:
        raise ValueError(f"Expected five instances and ten attempts per instance: {path}")
    return result


def check_pairing(records, reference):
    for key, row in records.items():
        for field in ("target_message", "target_hash", "minorminer_seed", "lane_width", "rounds"):
            if row[field] != reference[key][field]:
                raise ValueError(f"Pairing mismatch for {field}, attempt {key}")


def verify_graphs(width, rounds, args, reference):
    slot = middle_slot(rounds)
    for target in range(5):
        build, message, digest, error = experiment.build_condition(
            lane_width=width, rounds=rounds, target_seed=target, formulation="RM", args=args)
        if error or build is None:
            raise RuntimeError(f"Instance {target}: {error}")
        ref = reference[target, 0]
        if ("".join(map(str, message)), "".join(map(str, digest))) != (ref["target_message"], ref["target_hash"]):
            raise RuntimeError(f"Target mismatch on instance {target}")
        nodes = build["graph"]["nodes"]
        # The conventional theta introduces c<slot>_ column parities; compact theta eliminates them.
        conventional_slots = {i for i in range(rounds) if any(str(n).startswith(f"c{i}_") for n in nodes)}
        if conventional_slots != set(range(rounds)) - {slot}:
            raise RuntimeError(f"Unexpected conventional theta slots {conventional_slots}")
    print(f"Verified 5 seeded instances at w={width}, R={rounds}; compact theta only in round {slot+1}.", flush=True)


def run_probe(name, check_only):
    width, rounds = PROBES[name]
    filename = "keccak_embedding.csv"
    reference = indexed_attempts(ROOT / "data/classic/raw/first_only/initial_10" / name / filename, "RA")
    last_path = ROOT / "data/classic/raw/new_runs/placement/last_only" / name / filename
    if not last_path.is_file():
        last_path = ROOT / "data/classic/raw/round_placement/last_only" / name / filename
    last = indexed_attempts(last_path, "RL")
    check_pairing(last, reference)
    dest = ROOT / "data/classic/raw/new_runs/placement/middle_only" / name
    sys.argv = [sys.argv[0], "--stage", "all", "--formulations", "RM",
                "--lane-widths", str(width), "--rounds", str(rounds), "--round-schedule", "last",
                "--seed", "20260719", "--target-seeds", "0:4", "--topologies", "zephyr",
                "--zephyr-size", "16", "--embedding-seeds", "10", "--embedding-timeout", "60",
                "--build-jobs", "1", "--jobs", "2", "--no-logical-sa", "--no-embedded-sa",
                "--out-dir", str(dest)]
    if (dest / "keccak_config.json").exists():
        sys.argv.append("--resume")
    verify_graphs(width, rounds, experiment.parse_args(), reference)
    if check_only:
        return

    def paired_seed(*, target_seed, seed_index, **kwargs):
        return int(reference[target_seed, seed_index]["minorminer_seed"])

    experiment.embedding_seed_value = paired_seed
    experiment.main()
    results = indexed_attempts(dest / filename, "RM")
    check_pairing(results, reference)
    for key, row in results.items():
        if row["embedding_status"] not in {"embedded","embedding_failed"}:
            raise RuntimeError(f"Unexpected attempt status at {key}: {row['embedding_status']}")
        if row["embedding_status"] == "embedding_failed" and "no embedding" not in row["embedding_error"].lower():
            raise RuntimeError(f"Embedding error at {key}: {row['embedding_error']}")
    successes = [key for key,row in results.items() if row["embedding_found"].lower() == "true"]
    print(f"{name}: {len({t for t,_ in successes})}/5 instances, {len(successes)}/50 attempts. {dest}",flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--only", nargs="+", choices=list(PROBES), default=list(PROBES))
    parser.add_argument("--check-only", action="store_true", help="Check the ten graphs and reference seeds without embedding.")
    options = parser.parse_args()
    for probe in options.only:
        run_probe(probe, options.check_only)
