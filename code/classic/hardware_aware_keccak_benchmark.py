#!/usr/bin/env python3
"""
Hardware-aware benchmark for reduced-round toy Keccak preimage QUBOs.

The benchmark compares:
  - Burek-style baseline chi encoding with Rosenberg product variables
  - Morse-style compact truth-table chi encoding

It produces:
  - semantic equivalence / ground-state diagnostic CSV for 3x3x2
  - logical QUBO metric CSV
  - minor-embedding metric CSV for Pegasus/Zephyr with repeated embedding seeds
  - logical-SA and embedded-SA solver CSV
  - failure sample diagnostics CSV for unsuccessful 5x5x4 runs
  - aggregated CSV with bootstrap 95% CI and paired baseline-vs-chi-opt comparison
  - paper-style PNG figures

The script is designed to be reproducible: the same target seeds, message sets,
reads, sweeps, embedding seeds, and chain strengths are paired across encodings.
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
import subprocess
import sys
import time
import types
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Iterable


SCRIPT_DIR = Path(__file__).resolve().parent
BASE_SCRIPT = SCRIPT_DIR / "qubo_base.py"
EMBED_SCRIPT = SCRIPT_DIR / "embedding_utils.py"


def load_module(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Could not load {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def ensure_neal_stub() -> None:
    if "neal" in sys.modules:
        return
    try:
        import neal  # noqa: F401
    except ModuleNotFoundError:
        missing_neal = types.ModuleType("neal")

        class MissingNealSampler:
            def __init__(self, *args: object, **kwargs: object) -> None:
                raise ModuleNotFoundError(
                    "The 'neal' package is required for SA portions of the benchmark. "
                    "Install dwave-neal or dwave-ocean-sdk in the runtime environment."
                )

        missing_neal.SimulatedAnnealingSampler = MissingNealSampler
        sys.modules["neal"] = missing_neal


ensure_neal_stub()
bench = load_module(BASE_SCRIPT, "_keccak_qubo_base_for_hw_bench")
embed = load_module(EMBED_SCRIPT, "_keccak_embedding_utils_for_hw_bench")

Var = str
Pair = tuple[Var, Var]


CASE_KEYS = ("baseline", "chi_opt")
CASE_LABELS = {
    "baseline": "Baseline",
    "chi_opt": "Optimized chi",
}


@dataclass(frozen=True)
class ModelConfig:
    key: str
    label: str
    builder_class: type
    state_bits: int
    rate_bits: int
    message_bits_values: tuple[int, ...]
    target_message_bits: int
    hash_bits_values: tuple[int, ...]


@dataclass(frozen=True)
class BuildResult:
    qubo: dict[Pair, float]
    offset: float
    metadata: dict[str, Any]
    fixed_values: dict[str, int]
    category_qubos: dict[str, dict[Pair, float]]
    category_offsets: dict[str, float]
    constraints: list[dict[str, Any]]
    build_seconds: float


@dataclass(frozen=True)
class SemanticRow:
    run_config_hash: str
    git_commit: str
    model_key: str
    model_label: str
    rounds: int
    message_bits: int
    hash_bits: int
    target_seed: int
    target_message: str
    target_hash: str
    exact_message_count: int | None
    exact_preimage_count: int | None
    exact_random_success_probability: float | None
    forward_semantic_equivalent: bool
    case_key: str
    case: str
    ground_analysis_mode: str
    ground_energy: float | None
    ground_state_degeneracy: int | None
    valid_ground_states: int | None
    invalid_ground_states: int | None
    false_positive_ground_states: int | None
    false_negative_ground_state_flag: bool | None
    valid_invalid_energy_gap: float | None
    sample_unique_valid_preimages: int | None
    note: str


@dataclass(frozen=True)
class LogicalMetricRow:
    run_config_hash: str
    git_commit: str
    instance_id: str
    formulation: str
    model_key: str
    model_label: str
    state_bits: int
    rounds: int
    rate_bits: int
    message_bits: int
    hash_bits: int
    target_seed: int
    target_message: str
    target_hash: str
    case_key: str
    case: str
    logical_variables: int
    auxiliary_variables: int
    and_auxiliary_variables: int
    chi_auxiliary_variables: int
    xor_auxiliary_variables: int
    couplers: int
    qubo_terms: int
    density: float
    mean_degree: float
    max_degree: int
    degree_stdev: float
    connected_components: int
    graph_degeneracy: int
    coeff_min: float
    coeff_max: float
    min_abs_nonzero_coeff: float
    max_abs_coeff: float
    dynamic_range: float
    normalized: bool
    normalization_divisor: float
    problem_reference_scale: float
    and_penalty_weight: float
    chi_penalty_weight: float
    xor_penalty_weight: float
    build_seconds: float


@dataclass(frozen=True)
class EmbeddingMetricRow:
    run_config_hash: str
    git_commit: str
    instance_id: str
    formulation: str
    model_key: str
    model_label: str
    state_bits: int
    rounds: int
    rate_bits: int
    message_bits: int
    hash_bits: int
    target_seed: int
    target_message: str
    target_hash: str
    case_key: str
    case: str
    topology: str
    embedding_seed: int
    embedding_found: bool
    embedding_seconds: float
    logical_variables: int
    logical_couplers: int
    target_nodes: int
    target_edges: int
    physical_qubits: int | None
    physical_couplers: int | None
    expansion_ratio: float | None
    chain_length_mean: float | None
    chain_length_median: float | None
    chain_length_max: int | None
    chain_length_p90: float | None
    chain_length_p95: float | None
    nontrivial_chain_fraction: float | None
    normalized: bool
    normalization_divisor: float
    problem_reference_scale: float
    and_penalty_weight: float
    chi_penalty_weight: float
    xor_penalty_weight: float
    error: str


@dataclass(frozen=True)
class SolverMetricRow:
    run_config_hash: str
    git_commit: str
    instance_id: str
    formulation: str
    model_key: str
    model_label: str
    state_bits: int
    rounds: int
    rate_bits: int
    message_bits: int
    hash_bits: int
    target_seed: int
    target_message: str
    target_hash: str
    case_key: str
    case: str
    solver_kind: str
    topology: str
    embedding_seed: int | None
    chain_strength_multiplier: float | None
    problem_reference_scale: float
    actual_chain_strength: float | None
    sampler_seed: int
    normalized: bool
    normalization_divisor: float
    and_penalty_weight: float
    chi_penalty_weight: float
    xor_penalty_weight: float
    reads: int
    sweeps: int
    total_occurrences: int
    sampling_succeeded: bool
    invalid_sample_count: int
    invalid_sample_occurrences: int
    hash_valid_probability: float
    hash_valid_success_any: bool
    qubo_feasible_probability: float
    qubo_feasible_success_any: bool
    feasible_preimage_probability: float
    feasible_preimage_success_any: bool
    per_read_valid_probability: float
    valid_preimage_probability: float
    valid_preimage_probability_definition: str
    any_valid_preimage: bool
    valid_preimage_success_any: bool
    best_energy: float | None
    median_energy: float | None
    lowest_energy_sample_hash_hamming_distance: int | None
    minimum_hash_hamming_distance_over_samples: int | None
    lowest_violation_sample_hash_hamming_distance: int | None
    mean_hash_hamming_distance: float | None
    mean_hash_hamming_distance_over_reads: float | None
    median_hash_hamming_distance_over_reads: float | None
    top_1pct_low_energy_mean_hash_hamming_distance: float | None
    top_5pct_low_energy_mean_hash_hamming_distance: float | None
    energy_hash_hamming_pearson_correlation: float | None
    energy_hash_hamming_spearman_correlation: float | None
    distinct_hash_valid_messages: int
    distinct_qubo_feasible_logical_assignments: int
    distinct_feasible_preimages: int
    distinct_valid_preimages: int
    unique_valid_preimages: int
    distinct_messages: int
    duplicate_rate: float | None
    chain_break_fraction_mean: float | None
    chain_break_fraction_max: float | None
    zero_chain_break_rate: float | None
    zero_chain_break_success_rate: float | None
    zero_chain_break_valid_probability: float | None
    random_success_probability: float | None
    random_valid_probability: float | None
    random_hash_valid_probability: float | None
    random_hash_valid_probability_ci95_low: float | None
    random_hash_valid_probability_ci95_high: float | None
    success_enrichment: float | None
    hash_valid_enrichment: float | None
    sa_wallclock_tts99_seconds: float | None
    sa_wallclock_tts99_hash_valid_seconds: float | None
    sa_wallclock_tts99_qubo_feasible_seconds: float | None
    sa_wallclock_tts99_feasible_preimage_seconds: float | None
    time_to_first_solution_seconds: float | None
    logical_sa_elapsed_seconds: float | None
    embedded_sa_elapsed_seconds: float | None
    solve_seconds: float
    encoded_constraint_count: int
    min_energy_normalized_violation_rate: float | None
    min_violation_normalized_violation_rate: float | None
    min_hashdist_normalized_violation_rate: float | None
    min_energy_linear_violation_count: int | None
    min_energy_chi_and_violation_count_new: int | None
    min_energy_padding_violation_count: int | None
    min_energy_round_constant_violation_count: int | None
    min_energy_output_constraint_violation_count: int | None
    min_energy_total_violation_count: int | None
    min_violation_linear_violation_count: int | None
    min_violation_chi_and_violation_count: int | None
    min_violation_padding_violation_count: int | None
    min_violation_round_constant_violation_count: int | None
    min_violation_output_constraint_violation_count: int | None
    min_violation_total_violation_count: int | None
    min_hashdist_linear_violation_count: int | None
    min_hashdist_chi_and_violation_count_new: int | None
    min_hashdist_padding_violation_count: int | None
    min_hashdist_round_constant_violation_count: int | None
    min_hashdist_output_constraint_violation_count: int | None
    min_hashdist_total_violation_count: int | None
    min_energy_linear_layer_violation_count: int | None
    min_energy_chi_and_violation_count: int | None
    min_energy_target_hash_violation_count: int | None
    min_energy_linear_layer_penalty_contribution: float | None
    min_energy_chi_and_penalty_contribution: float | None
    min_energy_target_hash_penalty_contribution: float | None
    min_hashdist_linear_layer_violation_count: int | None
    min_hashdist_chi_and_violation_count: int | None
    min_hashdist_target_hash_violation_count: int | None
    min_hashdist_linear_layer_penalty_contribution: float | None
    min_hashdist_chi_and_penalty_contribution: float | None
    min_hashdist_target_hash_penalty_contribution: float | None
    error: str


@dataclass(frozen=True)
class FailureDiagnosticRow:
    run_config_hash: str
    git_commit: str
    instance_id: str
    formulation: str
    model_key: str
    model_label: str
    state_bits: int
    rounds: int
    message_bits: int
    hash_bits: int
    target_seed: int
    target_message: str
    target_hash: str
    case_key: str
    solver_kind: str
    topology: str
    chain_strength_multiplier: float | None
    problem_reference_scale: float
    actual_chain_strength: float | None
    sampler_seed: int | None
    reads: int
    sweeps: int
    sample_rank: int
    diagnostic_kind: str
    num_occurrences: int
    sample_energy: float
    candidate_message: str
    candidate_hash: str
    hash_valid: bool
    all_constraints_satisfied: bool
    feasible_preimage: bool
    hash_hamming_distance: int
    linear_violation_count: int
    chi_and_violation_count: int
    padding_violation_count: int
    round_constant_violation_count: int
    output_constraint_violation_count: int
    total_violation_count: int
    linear_layer_violation_count: int
    chi_and_violation_count: int
    target_hash_violation_count: int
    missing_message_variables: str
    chain_break_fraction: float | None


SampleDiagnosticRow = FailureDiagnosticRow


@dataclass(frozen=True)
class ConsistencyViolationRow:
    run_config_hash: str
    git_commit: str
    instance_id: str
    formulation: str
    model_key: str
    model_label: str
    rounds: int
    message_bits: int
    hash_bits: int
    target_seed: int
    target_message: str
    target_hash: str
    solver_kind: str
    topology: str
    embedding_seed: int | None
    chain_strength_multiplier: float | None
    sampler_seed: int | None
    sample_energy: float
    num_occurrences: int
    candidate_message: str
    candidate_hash: str
    hash_hamming_distance: int
    linear_violation_count: int
    chi_and_violation_count: int
    padding_violation_count: int
    round_constant_violation_count: int
    output_constraint_violation_count: int
    total_violation_count: int
    reason: str


@dataclass(frozen=True)
class AggregateRow:
    run_config_hash: str
    git_commit: str
    group_key: str
    model_key: str
    model_label: str
    state_bits: int
    rounds: int
    message_bits: int
    hash_bits: int
    case_key: str
    case: str
    solver_kind: str
    topology: str
    chain_strength_multiplier: float | None
    actual_chain_strength: float | None
    rows: int
    sampling_success_rate: float
    embedding_success_rate: float
    end_to_end_success_rate: float
    mean_per_read_valid_probability: float
    mean_hash_valid_probability: float
    mean_qubo_feasible_probability: float
    mean_feasible_preimage_probability: float
    mean_valid_preimage_probability: float
    ci95_low: float
    ci95_high: float
    trial_success_rate: float
    hash_valid_success_rate: float
    qubo_feasible_success_rate: float
    feasible_preimage_success_rate: float
    mean_unique_valid_preimages: float
    mean_distinct_hash_valid_messages: float
    mean_distinct_qubo_feasible_logical_assignments: float
    mean_distinct_feasible_preimages: float
    mean_best_energy: float | None
    mean_hash_hamming_distance: float | None
    mean_lowest_energy_sample_hash_hamming_distance: float | None
    mean_lowest_violation_sample_hash_hamming_distance: float | None
    mean_chain_break_fraction: float | None
    mean_zero_chain_break_success_rate: float | None
    mean_success_enrichment: float | None
    mean_hash_valid_enrichment: float | None
    mean_sa_wallclock_tts99_seconds: float | None
    mean_sa_wallclock_tts99_hash_valid_seconds: float | None
    mean_sa_wallclock_tts99_qubo_feasible_seconds: float | None
    mean_sa_wallclock_tts99_feasible_preimage_seconds: float | None
    paired_against: str
    paired_mean_difference_chi_minus_baseline: float | None
    paired_sign_test_p_value: float | None
    paired_n: int


@dataclass(frozen=True)
class InstanceTask:
    index: int
    model_key: str
    rounds: int
    message_bits: int
    hash_bits: int
    target_seed: int


@dataclass
class InstanceTaskResult:
    index: int
    model_label: str
    rounds: int
    message_bits: int
    hash_bits: int
    target_seed: int
    completed_cases: int
    progress_lines: list[str]
    errors: list[str]
    semantic_rows: list[SemanticRow]
    logical_rows: list[LogicalMetricRow]
    embedding_rows: list[EmbeddingMetricRow]
    solver_rows: list[SolverMetricRow]
    failure_rows: list[FailureDiagnosticRow]
    sample_rows: list[SampleDiagnosticRow]
    consistency_rows: list[ConsistencyViolationRow]


class AnnotatedSparseQUBO(bench.SparseQUBO):
    def __init__(
        self,
        and_penalty_weight: float = 6,
        chi_penalty_weight: float = 1,
    ) -> None:
        super().__init__(and_penalty_weight, chi_penalty_weight)
        self.current_category = "other"
        self.category_coeffs: dict[str, dict[Pair, float]] = {}

    def add_qubo_term(self, left: Var, right: Var, coeff: float) -> None:
        super().add_qubo_term(left, right, coeff)
        if coeff == 0:
            return
        category_terms = self.category_coeffs.setdefault(self.current_category, {})
        key = self._pair(left, right)
        new_value = category_terms.get(key, 0.0) + coeff
        if new_value:
            category_terms[key] = new_value
        else:
            category_terms.pop(key, None)


class AnnotatedToyBuilder(bench.Toy332QUBOBuilder):
    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.qubo = AnnotatedSparseQUBO(
            and_penalty_weight=self.qubo.and_penalty_weight,
            chi_penalty_weight=self.qubo.chi_penalty_weight,
        )
        self.constraints: list[dict[str, Any]] = []

    @contextmanager
    def qubo_category(self, category: str):
        old_category = self.qubo.current_category
        self.qubo.current_category = category
        try:
            yield
        finally:
            self.qubo.current_category = old_category

    def add_xor_zero_constraint(
        self,
        variables: Iterable[bench.StateBit],
        *,
        constant: int = 0,
    ) -> None:
        vars_clean, const = self._xor_simplify(variables, constant)
        self.constraints.append(
            {
                "type": "xor",
                "category": self.qubo.current_category,
                "variables": vars_clean,
                "constant": const,
            }
        )
        super().add_xor_zero_constraint(variables, constant=constant)

    def add_theta(self, source_state: list[bench.StateBit], round_index: int) -> list[Var]:
        with self.qubo_category("linear_layer"):
            return super().add_theta(source_state, round_index)

    def add_chi_bit(
        self,
        chi_input: list[Var],
        output_state: list[Var],
        x: int,
        y: int,
        z: int,
    ) -> None:
        out = output_state[self.idx(x, y, z)]
        b0 = chi_input[self.idx(x, y, z)]
        b1 = chi_input[self.idx((x + 1) % self.X_DIM, y, z)]
        b2 = chi_input[self.idx((x + 2) % self.X_DIM, y, z)]

        with self.qubo_category("chi_and"):
            if b1 == b2:
                self.add_xor_zero_constraint([out, b0])
                return
            if self.case == "chi_opt":
                slack = self.new_chi_slack_var()
                self.constraints.append(
                    {
                        "type": "chi_truth",
                        "category": "chi_and",
                        "a": b0,
                        "b": b1,
                        "c": b2,
                        "y": out,
                        "slack": slack,
                    }
                )
                self.qubo.add_optimized_chi_constraint(b0, b1, b2, out, slack)
                return

            product = self.new_and_var()
            self.constraints.append(
                {
                    "type": "and",
                    "category": "chi_and",
                    "left": b1,
                    "right": b2,
                    "product": product,
                }
            )
            self.qubo.add_and_constraint(b1, b2, product)
            self.add_xor_zero_constraint([out, b0, b2, product])


class AnnotatedToy554Builder(AnnotatedToyBuilder):
    X_DIM = 5
    Y_DIM = 5
    W = 4
    STATE_SIZE = X_DIM * Y_DIM * W

    RHO_OFFSETS = [
        [0, 36, 3, 41, 18],
        [1, 44, 10, 45, 2],
        [62, 6, 43, 15, 61],
        [28, 55, 25, 21, 56],
        [27, 20, 39, 8, 14],
    ]


def parse_int_values(spec: str) -> tuple[int, ...]:
    values: list[int] = []
    for chunk in spec.split(","):
        chunk = chunk.strip()
        if not chunk:
            continue
        if ":" in chunk:
            parts = [part.strip() for part in chunk.split(":")]
            if len(parts) not in (2, 3):
                raise ValueError(f"invalid integer range: {chunk}")
            start = int(parts[0])
            end = int(parts[1])
            step = int(parts[2]) if len(parts) == 3 else 1
            if step <= 0:
                raise ValueError(f"range step must be positive: {chunk}")
            values.extend(range(start, end + 1, step))
        else:
            values.append(int(chunk))
    out = tuple(sorted(dict.fromkeys(values)))
    if not out:
        raise ValueError("integer list cannot be empty")
    return out


def parse_float_values(spec: str) -> tuple[float, ...]:
    return tuple(float(value.strip()) for value in spec.split(",") if value.strip())


def mean_optional(values: Iterable[float | int | None]) -> float | None:
    cleaned = [float(value) for value in values if value is not None and math.isfinite(float(value))]
    return statistics.mean(cleaned) if cleaned else None


def git_commit_hash() -> str:
    try:
        result = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=str(SCRIPT_DIR.parent),
            check=False,
            text=True,
            capture_output=True,
        )
        if result.returncode == 0:
            return result.stdout.strip()
    except Exception:
        pass
    return "unknown"


def run_config_hash(args: argparse.Namespace) -> str:
    ignored = {
        "out_dir",
        "out_prefix",
        "resume",
        "run_logical_metrics",
        "run_embedding",
        "run_logical_sa",
        "run_embedded_sa",
        "skip_logical_sa",
        "skip_embedded_sa",
        "bootstrap_reps",
        "failure_sample_limit",
        "sample_diagnostic_limit",
        "sample_diagnostics_mode",
        "sample_diagnostics_topk",
        "jobs",
    }
    payload = {
        key: value
        for key, value in sorted(vars(args).items())
        if key not in ignored
    }
    encoded = json.dumps(payload, sort_keys=True, default=str).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()[:16]


RUN_CONFIG_HASH = ""
GIT_COMMIT = ""


def apply_run_stage_defaults(args: argparse.Namespace) -> None:
    explicit = any(
        [
            args.run_logical_metrics,
            args.run_embedding,
            args.run_logical_sa,
            args.run_embedded_sa,
        ]
    )
    if not explicit:
        args.run_logical_metrics = True
        args.run_embedding = True
        args.run_logical_sa = True
        args.run_embedded_sa = True
    if args.skip_logical_sa:
        args.run_logical_sa = False
    if args.skip_embedded_sa:
        args.run_embedded_sa = False
    if args.run_embedded_sa:
        args.run_embedding = True


def resolve_jobs(requested_jobs: int, task_count: int) -> int:
    if task_count <= 1:
        return 1
    cpu_count = os.cpu_count() or 1
    auto_jobs = max(1, cpu_count // 2)
    if requested_jobs == 0:
        return min(auto_jobs, task_count)
    return min(max(1, requested_jobs), task_count)


def tolerate_process_pool_limit_probe_permission_error() -> None:
    try:
        import concurrent.futures.process as process_module
    except Exception:
        return
    original_check = getattr(process_module, "_check_system_limits", None)
    if original_check is None or getattr(original_check, "_keccak_tolerant", False):
        return

    def tolerant_check() -> None:
        try:
            original_check()
        except PermissionError:
            return

    tolerant_check._keccak_tolerant = True  # type: ignore[attr-defined]
    process_module._check_system_limits = tolerant_check


def optional_key(value: Any) -> str:
    if value is None or value == "":
        return ""
    if isinstance(value, float):
        return f"{value:.12g}"
    return str(value)


def read_existing_csv_rows(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        return []
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def logical_resume_key_from_row(row: dict[str, str]) -> tuple[str, str]:
    return row.get("run_config_hash", ""), row.get("instance_id", "")


def embedding_resume_key_from_row(row: dict[str, str]) -> tuple[str, str, str, str]:
    return (
        row.get("run_config_hash", ""),
        row.get("instance_id", ""),
        row.get("topology", ""),
        row.get("embedding_seed", ""),
    )


def solver_resume_key_from_parts(
    *,
    instance: str,
    solver_kind: str,
    topology: str,
    embedding_seed: int | None,
    chain_strength_multiplier: float | None,
    reads: int,
    sweeps: int,
) -> tuple[str, str, str, str, str, str, str, str]:
    return (
        RUN_CONFIG_HASH,
        instance,
        solver_kind,
        topology,
        optional_key(embedding_seed),
        optional_key(chain_strength_multiplier),
        str(reads),
        str(sweeps),
    )


def solver_resume_key_from_row(row: dict[str, str]) -> tuple[str, str, str, str, str, str, str, str]:
    return (
        row.get("run_config_hash", ""),
        row.get("instance_id", ""),
        row.get("solver_kind", ""),
        row.get("topology", ""),
        row.get("embedding_seed", ""),
        row.get("chain_strength_multiplier", ""),
        row.get("reads", ""),
        row.get("sweeps", ""),
    )


def weighted_mean(values: list[tuple[float, int]]) -> float | None:
    total = sum(weight for _, weight in values)
    if total == 0:
        return None
    return sum(value * weight for value, weight in values) / total


def weighted_median(values: list[tuple[float, int]]) -> float | None:
    total = sum(weight for _, weight in values)
    if total == 0:
        return None
    midpoint = total / 2
    running = 0
    for value, weight in sorted(values, key=lambda pair: pair[0]):
        running += weight
        if running >= midpoint:
            return value
    return values[-1][0]


def weighted_top_fraction_mean(
    items: list[tuple[float, float, int]],
    fraction: float,
) -> float | None:
    """Mean value among the lowest-energy fraction of reads.

    Items are (energy, value, occurrence). The fraction is read-weighted, not
    compressed-sample weighted.
    """
    total = sum(weight for _, _, weight in items)
    if total <= 0:
        return None
    limit = max(1, math.ceil(total * fraction))
    remaining = limit
    weighted_sum = 0.0
    used = 0
    for _, value, weight in sorted(items, key=lambda item: item[0]):
        take = min(weight, remaining)
        if take <= 0:
            break
        weighted_sum += value * take
        used += take
        remaining -= take
    return weighted_sum / used if used else None


def expanded_weighted_pairs(pairs: list[tuple[float, float, int]]) -> list[tuple[float, float]]:
    out: list[tuple[float, float]] = []
    for left, right, weight in pairs:
        out.extend([(left, right)] * max(0, int(weight)))
    return out


def pearson_corr_from_pairs(pairs: list[tuple[float, float, int]]) -> float:
    expanded = expanded_weighted_pairs(pairs)
    if len(expanded) < 2:
        return math.nan
    xs = [left for left, _ in expanded]
    ys = [right for _, right in expanded]
    if len(set(xs)) < 2 or len(set(ys)) < 2:
        return math.nan
    mean_x = statistics.mean(xs)
    mean_y = statistics.mean(ys)
    cov = sum((x - mean_x) * (y - mean_y) for x, y in expanded)
    var_x = sum((x - mean_x) ** 2 for x in xs)
    var_y = sum((y - mean_y) ** 2 for y in ys)
    denom = math.sqrt(var_x * var_y)
    return cov / denom if denom else math.nan


def average_ranks(values: list[float]) -> list[float]:
    indexed = sorted(enumerate(values), key=lambda item: item[1])
    ranks = [0.0] * len(values)
    index = 0
    while index < len(indexed):
        end = index + 1
        while end < len(indexed) and indexed[end][1] == indexed[index][1]:
            end += 1
        rank = (index + 1 + end) / 2
        for original_index, _ in indexed[index:end]:
            ranks[original_index] = rank
        index = end
    return ranks


def spearman_corr_from_pairs(pairs: list[tuple[float, float, int]]) -> float:
    expanded = expanded_weighted_pairs(pairs)
    if len(expanded) < 2:
        return math.nan
    xs = [left for left, _ in expanded]
    ys = [right for _, right in expanded]
    if len(set(xs)) < 2 or len(set(ys)) < 2:
        return math.nan
    ranked_pairs = [(x_rank, y_rank, 1) for x_rank, y_rank in zip(average_ranks(xs), average_ranks(ys))]
    return pearson_corr_from_pairs(ranked_pairs)


def tts99_from_probability(probability: float, elapsed: float, total_reads: int) -> float:
    if total_reads <= 0:
        return math.inf
    time_per_read = elapsed / total_reads
    if probability <= 0:
        return math.inf
    if probability >= 1:
        return time_per_read
    return math.log(0.01) / math.log(1 - probability) * time_per_read


def hamming_distance(left: list[int], right: list[int]) -> int:
    return sum(1 for a, b in zip(left, right) if a != b)


def bits_from_int(value: int, width: int) -> list[int]:
    return [(value >> index) & 1 for index in range(width)]


def qubo_energy(qubo: dict[Pair, float], sample: dict[str, int], offset: float = 0.0) -> float:
    energy = offset
    for (left, right), bias in qubo.items():
        energy += bias * int(sample.get(left, 0)) * int(sample.get(right, 0))
    return float(energy)


def validate_message_variables(sample: dict[str, int], message_bits: int) -> tuple[bool, list[str]]:
    missing = [f"m_{index}" for index in range(message_bits) if f"m_{index}" not in sample]
    return len(missing) == 0, missing


def extract_message_or_none(sample: dict[str, int], message_bits: int) -> tuple[list[int] | None, list[str]]:
    ok, missing = validate_message_variables(sample, message_bits)
    if not ok:
        return None, missing
    return [int(sample[f"m_{index}"]) for index in range(message_bits)], []


def problem_reference_scale(qubo: dict[Pair, float], normalized: bool) -> float:
    if normalized:
        return 1.0
    linear = [abs(bias) for (left, right), bias in qubo.items() if left == right]
    quadratic = [abs(bias) for (left, right), bias in qubo.items() if left != right]
    scale = max(max(linear, default=0.0), max(quadratic, default=0.0))
    return scale if scale > 0 else 1.0


def actual_chain_strength(alpha: float | None, reference_scale: float) -> float | None:
    if alpha is None:
        return None
    return alpha * reference_scale


def normalize_category_qubos(
    category_qubos: dict[str, dict[Pair, float]],
    category_offsets: dict[str, float],
    divisor: float,
) -> tuple[dict[str, dict[Pair, float]], dict[str, float]]:
    if divisor == 0:
        divisor = 1.0
    return (
        {
            category: {pair: bias / divisor for pair, bias in qubo.items()}
            for category, qubo in category_qubos.items()
        },
        {category: offset / divisor for category, offset in category_offsets.items()},
    )


def model_configs_from_args(args: argparse.Namespace) -> list[ModelConfig]:
    configs = {
        "332": ModelConfig(
            key="332",
            label="3x3x2",
            builder_class=AnnotatedToyBuilder,
            state_bits=18,
            rate_bits=args.rate_332,
            message_bits_values=parse_int_values(args.message_bits_332),
            target_message_bits=args.target_message_bits_332,
            hash_bits_values=parse_int_values(args.hash_bits_332),
        ),
        "554": ModelConfig(
            key="554",
            label="5x5x4",
            builder_class=AnnotatedToy554Builder,
            state_bits=100,
            rate_bits=args.rate_554,
            message_bits_values=parse_int_values(args.message_bits_554),
            target_message_bits=args.target_message_bits_554,
            hash_bits_values=parse_int_values(args.hash_bits_554),
        ),
    }
    return [configs[key] for key in args.models]


def validate_model_config(config: ModelConfig) -> None:
    max_message_bits = config.rate_bits - 3
    if not 1 <= config.rate_bits <= config.state_bits:
        raise ValueError(f"{config.label}: rate must be between 1 and {config.state_bits}")
    if config.target_message_bits < 1 or config.target_message_bits > max_message_bits:
        raise ValueError(f"{config.label}: target message bits out of range 1..{max_message_bits}")
    for message_bits in config.message_bits_values:
        if message_bits < 1 or message_bits > max_message_bits:
            raise ValueError(f"{config.label}: message bits {message_bits} out of range 1..{max_message_bits}")
    for hash_bits in config.hash_bits_values:
        if hash_bits < 1 or hash_bits > config.state_bits:
            raise ValueError(f"{config.label}: hash bits {hash_bits} out of range 1..{config.state_bits}")


def make_target(config: ModelConfig, target_seed: int, hash_bits: int, rounds: int, global_seed: int, target_case: str) -> tuple[list[int], list[int]]:
    bench.Toy332QUBOBuilder = config.builder_class
    rng = random.Random(global_seed + 10_000_019 * target_seed + 7_919 * config.state_bits + 131 * hash_bits)
    target_message = [rng.randrange(2) for _ in range(config.target_message_bits)]
    target_hash = bench.forward_hash_bits(
        target_message,
        case=target_case,
        hash_bits=hash_bits,
        rounds=rounds,
        rate_bits=config.rate_bits,
    )
    return target_message, target_hash


def instance_id(
    *,
    model_key: str,
    rounds: int,
    message_bits: int,
    hash_bits: int,
    target_seed: int,
    case_key: str,
) -> str:
    return f"{model_key}_r{rounds}_m{message_bits}_h{hash_bits}_seed{target_seed}_{case_key}"


def build_annotated_qubo(
    *,
    config: ModelConfig,
    case_key: str,
    target_hash: list[int],
    message_bits: int,
    hash_bits: int,
    rounds: int,
    args: argparse.Namespace,
) -> BuildResult:
    bench.Toy332QUBOBuilder = config.builder_class
    start = time.perf_counter()
    builder = config.builder_class(
        case=case_key,
        message_bits=message_bits,
        rounds=rounds,
        rate_bits=config.rate_bits,
        and_penalty_weight=args.and_penalty_weight,
        chi_penalty_weight=args.chi_penalty_weight,
        xor_penalty_weight=args.xor_penalty_weight,
        final_hash_bits=hash_bits,
        prune_final_nonhash=args.prune_final_nonhash,
    )
    qubo_full, metadata = builder.build()
    hash_nodes = metadata["hash_nodes"][:hash_bits]
    fixed_values = dict(zip(hash_nodes, target_hash))
    reduced, offset = bench.fix_variables(qubo_full, fixed_values)
    category_qubos: dict[str, dict[Pair, float]] = {}
    category_offsets: dict[str, float] = {}
    for category, cat_qubo_full in builder.qubo.category_coeffs.items():
        cat_reduced, cat_offset = bench.fix_variables(cat_qubo_full, fixed_values)
        category_qubos[category] = cat_reduced
        category_offsets[category] = cat_offset

    max_abs_before = bench.max_abs_qubo_coefficient(reduced)
    divisor = 1.0
    if args.normalize_coefficients:
        reduced, offset, divisor = bench.normalize_qubo_coefficients(reduced, offset)
        category_qubos, category_offsets = normalize_category_qubos(category_qubos, category_offsets, divisor)
    max_abs_after = bench.max_abs_qubo_coefficient(reduced)
    build_seconds = time.perf_counter() - start

    metadata = dict(metadata)
    metadata.update(
        {
            "hash_bits": hash_bits,
            "fixed_hash_nodes": len(fixed_values),
            "fixed_offset": offset,
            "coefficients_normalized": bool(args.normalize_coefficients),
            "coeff_normalization_divisor": divisor,
            "max_abs_coefficient_before_normalization": max_abs_before,
            "max_abs_coefficient_after_normalization": max_abs_after,
            "original_variables": len(embed.qubo_variables(qubo_full)),
            "reduced_variables": len(embed.qubo_variables(reduced)),
            "original_terms": len(qubo_full),
            "reduced_terms": len(reduced),
            "target_hash": bench.bits_to_str(target_hash),
        }
    )
    return BuildResult(
        qubo=reduced,
        offset=offset,
        metadata=metadata,
        fixed_values=fixed_values,
        category_qubos=category_qubos,
        category_offsets=category_offsets,
        constraints=list(builder.constraints),
        build_seconds=build_seconds,
    )


def graph_stats(qubo: dict[Pair, float]) -> dict[str, Any]:
    stats = embed.source_graph_stats(qubo)
    coeffs = list(qubo.values())
    abs_nonzero = [abs(value) for value in coeffs if value != 0]
    adjacency: dict[str, set[str]] = stats["adjacency"]
    degrees = [len(neighbors) for neighbors in adjacency.values()]
    seen: set[str] = set()
    components = 0
    for node in adjacency:
        if node in seen:
            continue
        components += 1
        stack = [node]
        seen.add(node)
        while stack:
            current = stack.pop()
            for neighbor in adjacency[current]:
                if neighbor not in seen:
                    seen.add(neighbor)
                    stack.append(neighbor)

    remaining = {node: set(neighbors) for node, neighbors in adjacency.items()}
    degeneracy = 0
    while remaining:
        node = min(remaining, key=lambda item: len(remaining[item]))
        degree = len(remaining[node])
        degeneracy = max(degeneracy, degree)
        for neighbor in list(remaining[node]):
            remaining[neighbor].discard(node)
        remaining.pop(node, None)

    stats.update(
        {
            "coeff_min": min(coeffs, default=0.0),
            "coeff_max": max(coeffs, default=0.0),
            "min_abs_nonzero_coeff": min(abs_nonzero, default=0.0),
            "max_abs_coeff": max(abs_nonzero, default=0.0),
            "dynamic_range": (
                max(abs_nonzero) / min(abs_nonzero)
                if abs_nonzero and min(abs_nonzero) > 0
                else 0.0
            ),
            "degree_stdev": statistics.pstdev(degrees) if len(degrees) > 1 else 0.0,
            "connected_components": components,
            "graph_degeneracy": degeneracy,
        }
    )
    return stats


def logical_metric_row(
    *,
    instance: str,
    config: ModelConfig,
    case_key: str,
    rounds: int,
    message_bits: int,
    hash_bits: int,
    target_seed: int,
    target_message: list[int],
    target_hash: list[int],
    build: BuildResult,
) -> LogicalMetricRow:
    stats = graph_stats(build.qubo)
    reference_scale = problem_reference_scale(
        build.qubo,
        bool(build.metadata["coefficients_normalized"]),
    )
    aux_count = (
        int(build.metadata["and_variables_created"])
        + int(build.metadata["chi_slack_variables_created"])
        + int(build.metadata["k_variables_created"])
    )
    return LogicalMetricRow(
        run_config_hash=RUN_CONFIG_HASH,
        git_commit=GIT_COMMIT,
        instance_id=instance,
        formulation=case_key,
        model_key=config.key,
        model_label=config.label,
        state_bits=config.state_bits,
        rounds=rounds,
        rate_bits=config.rate_bits,
        message_bits=message_bits,
        hash_bits=hash_bits,
        target_seed=target_seed,
        target_message=bench.bits_to_str(target_message),
        target_hash=bench.bits_to_str(target_hash),
        case_key=case_key,
        case=CASE_LABELS[case_key],
        logical_variables=int(stats["logical_variables"]),
        auxiliary_variables=aux_count,
        and_auxiliary_variables=int(build.metadata["and_variables_created"]),
        chi_auxiliary_variables=int(build.metadata["chi_slack_variables_created"]),
        xor_auxiliary_variables=int(build.metadata["k_variables_created"]),
        couplers=int(stats["logical_couplers"]),
        qubo_terms=int(stats["qubo_terms"]),
        density=float(stats["qubo_density"]),
        mean_degree=float(stats["source_mean_degree"]),
        max_degree=int(stats["source_max_degree"]),
        degree_stdev=float(stats["degree_stdev"]),
        connected_components=int(stats["connected_components"]),
        graph_degeneracy=int(stats["graph_degeneracy"]),
        coeff_min=float(stats["coeff_min"]),
        coeff_max=float(stats["coeff_max"]),
        min_abs_nonzero_coeff=float(stats["min_abs_nonzero_coeff"]),
        max_abs_coeff=float(stats["max_abs_coeff"]),
        dynamic_range=float(stats["dynamic_range"]),
        normalized=bool(build.metadata["coefficients_normalized"]),
        normalization_divisor=float(build.metadata["coeff_normalization_divisor"]),
        problem_reference_scale=reference_scale,
        and_penalty_weight=float(build.metadata["and_penalty_weight"]),
        chi_penalty_weight=float(build.metadata["chi_penalty_weight"]),
        xor_penalty_weight=float(build.metadata["xor_penalty_weight"]),
        build_seconds=build.build_seconds,
    )


def exact_preimage_stats(
    *,
    config: ModelConfig,
    message_bits: int,
    hash_bits: int,
    rounds: int,
    target_hash: list[int],
    target_case: str,
    max_messages: int,
) -> tuple[int | None, int | None, float | None, set[str] | None]:
    if message_bits > 62:
        return None, None, None, None
    total = 1 << message_bits
    if total > max_messages:
        return None, None, None, None
    bench.Toy332QUBOBuilder = config.builder_class
    preimages: set[str] = set()
    for value in range(total):
        message = bits_from_int(value, message_bits)
        digest = bench.forward_hash_bits(
            message,
            case=target_case,
            hash_bits=hash_bits,
            rounds=rounds,
            rate_bits=config.rate_bits,
        )
        if digest == target_hash:
            preimages.add(bench.bits_to_str(message))
    return total, len(preimages), len(preimages) / total if total else None, preimages


def random_sample_baseline(
    *,
    config: ModelConfig,
    message_bits: int,
    hash_bits: int,
    rounds: int,
    target_hash: list[int],
    target_case: str,
    seed: int,
    reads: int,
) -> float:
    probability, _, _ = random_sample_baseline_stats(
        config=config,
        message_bits=message_bits,
        hash_bits=hash_bits,
        rounds=rounds,
        target_hash=target_hash,
        target_case=target_case,
        seed=seed,
        reads=reads,
    )
    return probability


def random_sample_baseline_stats(
    *,
    config: ModelConfig,
    message_bits: int,
    hash_bits: int,
    rounds: int,
    target_hash: list[int],
    target_case: str,
    seed: int,
    reads: int,
) -> tuple[float, float, float]:
    bench.Toy332QUBOBuilder = config.builder_class
    rng = random.Random(seed)
    successes = 0
    for _ in range(reads):
        message = [rng.randrange(2) for _ in range(message_bits)]
        digest = bench.forward_hash_bits(
            message,
            case=target_case,
            hash_bits=hash_bits,
            rounds=rounds,
            rate_bits=config.rate_bits,
        )
        successes += int(digest == target_hash)
    if reads <= 0:
        return 0.0, math.nan, math.nan
    probability = successes / reads
    stderr = math.sqrt(probability * (1 - probability) / reads) if reads else 0.0
    low = max(0.0, probability - 1.96 * stderr)
    high = min(1.0, probability + 1.96 * stderr)
    return probability, low, high


def sample_data_from_sampleset(sampleset: Any):
    for datum in sampleset.data():
        yield dict(datum.sample), int(getattr(datum, "num_occurrences", 1)), float(datum.energy), getattr(datum, "chain_break_fraction", None)


def logical_assignment_key(sample: dict[str, int]) -> str:
    return "|".join(f"{key}={int(value)}" for key, value in sorted(sample.items()))


def evaluate_logical_samples(
    *,
    samples: Iterable[tuple[dict[str, int], int, float, float | None]],
    build: BuildResult,
    config: ModelConfig,
    message_bits: int,
    hash_bits: int,
    rounds: int,
    target_message: list[int],
    target_hash: list[int],
    target_case: str,
    elapsed: float,
    random_success_probability: float | None,
    random_success_probability_ci95_low: float | None,
    random_success_probability_ci95_high: float | None,
    chain_break_available: bool,
) -> dict[str, Any]:
    bench.Toy332QUBOBuilder = config.builder_class
    total = 0
    hash_valid_occurrences = 0
    qubo_feasible_occurrences = 0
    feasible_preimage_occurrences = 0
    zero_chain_hash_valid = 0
    zero_chain_feasible_preimage = 0
    exact_success = 0
    invalid_sample_count = 0
    invalid_sample_occurrences = 0
    energies: list[tuple[float, int]] = []
    hamming_values: list[tuple[float, int]] = []
    energy_distance_pairs: list[tuple[float, float, int]] = []
    low_energy_distance_items: list[tuple[float, float, int]] = []
    distinct_hash_valid_messages: set[str] = set()
    distinct_qubo_feasible_assignments: set[str] = set()
    distinct_feasible_preimages: set[str] = set()
    distinct_messages: set[str] = set()
    chain_values: list[tuple[float, int]] = []
    chain_max: float | None = None
    zero_chain = 0
    best_energy: float | None = None
    lowest_energy_hamming: int | None = None
    minimum_hamming: int | None = None
    lowest_violation_hamming: int | None = None
    min_energy_sample: dict[str, int] | None = None
    min_energy_violation: dict[str, Any] | None = None
    min_hamming_sample: dict[str, int] | None = None
    min_hamming_violation: dict[str, Any] | None = None
    min_violation_sample: dict[str, int] | None = None
    min_violation_breakdown: dict[str, Any] | None = None
    min_total_violation: int | None = None
    min_violation_energy: float | None = None
    first_hash_valid_occurrence: int | None = None
    first_qubo_feasible_occurrence: int | None = None
    first_feasible_preimage_occurrence: int | None = None
    cumulative_occurrences = 0
    stored_samples: list[dict[str, Any]] = []
    consistency_warnings: list[str] = []

    for sample, occurrence, energy, chain_break_fraction in samples:
        message, missing = extract_message_or_none(sample, message_bits)
        violation = constraint_violations(
            build=build,
            sample=sample,
            config=config,
            message_bits=message_bits,
            hash_bits=hash_bits,
            rounds=rounds,
            target_hash=target_hash,
            target_case=target_case,
        )
        if message is None:
            invalid_sample_count += 1
            invalid_sample_occurrences += occurrence
            message_str = ""
            digest_str = ""
            distance = hash_bits
            hash_valid = False
        else:
            digest = bench.forward_hash_bits(
                message,
                case=target_case,
                hash_bits=hash_bits,
                rounds=rounds,
                rate_bits=config.rate_bits,
            )
            message_str = bench.bits_to_str(message)
            digest_str = bench.bits_to_str(digest)
            distance = hamming_distance(digest, target_hash)
            distinct_messages.add(message_str)
            hash_valid = distance == 0

        all_constraints_satisfied = bool(violation["all_constraints_satisfied"])
        feasible_preimage = hash_valid and all_constraints_satisfied
        total += occurrence
        cumulative_occurrences += occurrence
        hash_valid_occurrences += occurrence if hash_valid else 0
        qubo_feasible_occurrences += occurrence if all_constraints_satisfied else 0
        feasible_preimage_occurrences += occurrence if feasible_preimage else 0
        exact_success += occurrence if message is not None and message == target_message and len(message) == len(target_message) else 0
        if hash_valid:
            distinct_hash_valid_messages.add(message_str)
            if first_hash_valid_occurrence is None:
                first_hash_valid_occurrence = cumulative_occurrences
        if all_constraints_satisfied:
            distinct_qubo_feasible_assignments.add(logical_assignment_key(sample))
            if first_qubo_feasible_occurrence is None:
                first_qubo_feasible_occurrence = cumulative_occurrences
        if feasible_preimage:
            distinct_feasible_preimages.add(message_str)
            if first_feasible_preimage_occurrence is None:
                first_feasible_preimage_occurrence = cumulative_occurrences
        energies.append((energy, occurrence))
        hamming_values.append((float(distance), occurrence))
        energy_distance_pairs.append((float(energy), float(distance), occurrence))
        low_energy_distance_items.append((float(energy), float(distance), occurrence))
        if best_energy is None or energy < best_energy:
            best_energy = energy
            lowest_energy_hamming = distance
            min_energy_sample = sample
            min_energy_violation = violation
        if minimum_hamming is None or distance < minimum_hamming:
            minimum_hamming = distance
            min_hamming_sample = sample
            min_hamming_violation = violation
        total_violation = int(violation["total_violation_count"])
        if (
            min_total_violation is None
            or total_violation < min_total_violation
            or (total_violation == min_total_violation and (min_violation_energy is None or energy < min_violation_energy))
        ):
            min_total_violation = total_violation
            min_violation_energy = energy
            lowest_violation_hamming = distance
            min_violation_sample = sample
            min_violation_breakdown = violation
        if all_constraints_satisfied and not hash_valid:
            consistency_warnings.append("qubo_feasible_without_hash_valid")
        if chain_break_fraction is not None:
            cbf = float(chain_break_fraction)
            chain_values.append((cbf, occurrence))
            chain_max = cbf if chain_max is None else max(chain_max, cbf)
            if cbf == 0:
                zero_chain += occurrence
                if hash_valid:
                    zero_chain_hash_valid += occurrence
                if feasible_preimage:
                    zero_chain_feasible_preimage += occurrence
        stored_samples.append(
            {
                "sample": sample,
                "num_occurrences": occurrence,
                "sample_energy": energy,
                "chain_break_fraction": chain_break_fraction,
                "candidate_message": message_str,
                "candidate_hash": digest_str,
                "hash_hamming_distance": distance,
                "hash_valid": hash_valid,
                "all_constraints_satisfied": all_constraints_satisfied,
                "feasible_preimage": feasible_preimage,
                **violation,
            }
        )

    valid_total = total - invalid_sample_occurrences
    hash_valid_probability = hash_valid_occurrences / total if total else 0.0
    qubo_feasible_probability = qubo_feasible_occurrences / total if total else 0.0
    feasible_preimage_probability = feasible_preimage_occurrences / total if total else 0.0
    duplicate_rate = 1 - (len(distinct_messages) / valid_total) if valid_total else None
    hash_valid_tts99 = tts99_from_probability(hash_valid_probability, elapsed, total)
    qubo_feasible_tts99 = tts99_from_probability(qubo_feasible_probability, elapsed, total)
    feasible_preimage_tts99 = tts99_from_probability(feasible_preimage_probability, elapsed, total)
    if first_feasible_preimage_occurrence is None or total == 0:
        ttfs = None
    else:
        time_per_read = elapsed / total
        ttfs = first_feasible_preimage_occurrence * time_per_read
    hash_valid_enrichment = (
        hash_valid_probability / random_success_probability
        if random_success_probability and random_success_probability > 0
        else None
    )
    min_energy_breakdown = min_energy_violation or {}
    min_hamming_breakdown = min_hamming_violation or {}
    min_violation_breakdown = min_violation_breakdown or {}
    if not (0 <= feasible_preimage_probability <= qubo_feasible_probability + 1e-12):
        consistency_warnings.append("feasible_preimage_probability_gt_qubo_feasible_probability")
    if not (0 <= feasible_preimage_probability <= hash_valid_probability + 1e-12):
        consistency_warnings.append("feasible_preimage_probability_gt_hash_valid_probability")
    for name, probability in [
        ("hash_valid_probability", hash_valid_probability),
        ("qubo_feasible_probability", qubo_feasible_probability),
        ("feasible_preimage_probability", feasible_preimage_probability),
    ]:
        if not (0 <= probability <= 1):
            consistency_warnings.append(f"{name}_out_of_range")
    return {
        "total_occurrences": total,
        "sampling_succeeded": total > 0,
        "invalid_sample_count": invalid_sample_count,
        "invalid_sample_occurrences": invalid_sample_occurrences,
        "hash_valid_probability": hash_valid_probability,
        "hash_valid_success_any": hash_valid_occurrences > 0,
        "qubo_feasible_probability": qubo_feasible_probability,
        "qubo_feasible_success_any": qubo_feasible_occurrences > 0,
        "feasible_preimage_probability": feasible_preimage_probability,
        "feasible_preimage_success_any": feasible_preimage_occurrences > 0,
        "per_read_valid_probability": hash_valid_probability,
        "valid_preimage_probability": hash_valid_probability,
        "valid_preimage_probability_definition": "backward_compat_alias_of_hash_valid_probability_message_only",
        "any_valid_preimage": hash_valid_occurrences > 0,
        "valid_preimage_success_any": hash_valid_occurrences > 0,
        "exact_match_probability": exact_success / total if total else 0.0,
        "best_energy": best_energy,
        "median_energy": weighted_median(energies),
        "lowest_energy_sample_hash_hamming_distance": lowest_energy_hamming,
        "minimum_hash_hamming_distance_over_samples": minimum_hamming,
        "lowest_violation_sample_hash_hamming_distance": lowest_violation_hamming,
        "mean_hash_hamming_distance": weighted_mean(hamming_values),
        "mean_hash_hamming_distance_over_reads": weighted_mean(hamming_values),
        "median_hash_hamming_distance_over_reads": weighted_median(hamming_values),
        "top_1pct_low_energy_mean_hash_hamming_distance": weighted_top_fraction_mean(low_energy_distance_items, 0.01),
        "top_5pct_low_energy_mean_hash_hamming_distance": weighted_top_fraction_mean(low_energy_distance_items, 0.05),
        "energy_hash_hamming_pearson_correlation": pearson_corr_from_pairs(energy_distance_pairs),
        "energy_hash_hamming_spearman_correlation": spearman_corr_from_pairs(energy_distance_pairs),
        "distinct_hash_valid_messages": len(distinct_hash_valid_messages),
        "distinct_qubo_feasible_logical_assignments": len(distinct_qubo_feasible_assignments),
        "distinct_feasible_preimages": len(distinct_feasible_preimages),
        "distinct_valid_preimages": len(distinct_hash_valid_messages),
        "unique_valid_preimages": len(distinct_hash_valid_messages),
        "distinct_messages": len(distinct_messages),
        "duplicate_rate": duplicate_rate,
        "chain_break_fraction_mean": weighted_mean(chain_values) if chain_break_available else None,
        "chain_break_fraction_max": chain_max if chain_break_available else None,
        "zero_chain_break_rate": zero_chain / total if chain_break_available and total else None,
        "zero_chain_break_success_rate": zero_chain_feasible_preimage / total if chain_break_available and total else None,
        "zero_chain_break_valid_probability": zero_chain_feasible_preimage / total if chain_break_available and total else None,
        "random_success_probability": random_success_probability,
        "random_valid_probability": random_success_probability,
        "random_hash_valid_probability": random_success_probability,
        "random_hash_valid_probability_ci95_low": random_success_probability_ci95_low,
        "random_hash_valid_probability_ci95_high": random_success_probability_ci95_high,
        "success_enrichment": hash_valid_enrichment,
        "hash_valid_enrichment": hash_valid_enrichment,
        "sa_wallclock_tts99_seconds": feasible_preimage_tts99,
        "sa_wallclock_tts99_hash_valid_seconds": hash_valid_tts99,
        "sa_wallclock_tts99_qubo_feasible_seconds": qubo_feasible_tts99,
        "sa_wallclock_tts99_feasible_preimage_seconds": feasible_preimage_tts99,
        "time_to_first_solution_seconds": ttfs,
        "min_energy_breakdown": min_energy_breakdown,
        "min_hamming_breakdown": min_hamming_breakdown,
        "min_violation_breakdown": min_violation_breakdown,
        "consistency_warnings": sorted(set(consistency_warnings)),
        "stored_samples": stored_samples,
    }


def run_logical_sa(
    *,
    build: BuildResult,
    config: ModelConfig,
    instance: str,
    case_key: str,
    rounds: int,
    message_bits: int,
    hash_bits: int,
    target_seed: int,
    target_message: list[int],
    target_hash: list[int],
    random_success_probability: float | None,
    random_success_probability_ci95_low: float | None,
    random_success_probability_ci95_high: float | None,
    args: argparse.Namespace,
) -> tuple[SolverMetricRow, list[dict[str, Any]]]:
    import neal

    seed = args.seed + 2_000_003 * target_seed + 1_009 * message_bits
    start = time.perf_counter()
    sampleset = neal.SimulatedAnnealingSampler().sample_qubo(
        build.qubo,
        num_reads=args.reads,
        num_sweeps=args.sweeps,
        seed=seed,
    )
    elapsed = time.perf_counter() - start
    metrics = evaluate_logical_samples(
        samples=sample_data_from_sampleset(sampleset),
        build=build,
        config=config,
        message_bits=message_bits,
        hash_bits=hash_bits,
        rounds=rounds,
        target_message=target_message,
        target_hash=target_hash,
        target_case=args.target_case,
        elapsed=elapsed,
        random_success_probability=random_success_probability,
        random_success_probability_ci95_low=random_success_probability_ci95_low,
        random_success_probability_ci95_high=random_success_probability_ci95_high,
        chain_break_available=False,
    )
    row = solver_row_from_metrics(
        metrics=metrics,
        instance=instance,
        config=config,
        case_key=case_key,
        solver_kind="logical_sa",
        topology="logical",
        embedding_seed=None,
        chain_strength_multiplier=None,
        problem_reference_scale=problem_reference_scale(
            build.qubo,
            bool(build.metadata["coefficients_normalized"]),
        ),
        actual_chain_strength=None,
        sampler_seed=seed,
        build=build,
        rounds=rounds,
        message_bits=message_bits,
        hash_bits=hash_bits,
        target_seed=target_seed,
        target_message=target_message,
        target_hash=target_hash,
        reads=args.reads,
        sweeps=args.sweeps,
        solve_seconds=elapsed,
        error="",
    )
    return row, metrics["stored_samples"]


def unembed_physical_sample(
    physical_sample: dict[Any, int],
    embedding: dict[str, list[Any]],
) -> tuple[dict[str, int], float]:
    logical: dict[str, int] = {}
    broken = 0
    for var, chain in embedding.items():
        values = [int(physical_sample.get(node, 0)) for node in chain]
        if values and any(value != values[0] for value in values):
            broken += 1
        ones = sum(values)
        logical[var] = 1 if ones * 2 >= len(values) else 0
    return logical, broken / len(embedding) if embedding else 0.0


def run_embedded_sa(
    *,
    build: BuildResult,
    embedding: dict[str, list[Any]],
    target_adjacency: dict[Any, set[Any]],
    config: ModelConfig,
    instance: str,
    case_key: str,
    topology: str,
    embedding_seed: int,
    chain_strength_multiplier: float,
    rounds: int,
    message_bits: int,
    hash_bits: int,
    target_seed: int,
    target_message: list[int],
    target_hash: list[int],
    random_success_probability: float | None,
    random_success_probability_ci95_low: float | None,
    random_success_probability_ci95_high: float | None,
    args: argparse.Namespace,
) -> tuple[SolverMetricRow, list[dict[str, Any]]]:
    import dimod
    import neal
    from dwave.embedding import embed_bqm

    bqm = dimod.BinaryQuadraticModel.from_qubo(build.qubo, offset=build.offset)
    reference_scale = problem_reference_scale(
        build.qubo,
        bool(build.metadata["coefficients_normalized"]),
    )
    chain_strength = actual_chain_strength(chain_strength_multiplier, reference_scale)
    if chain_strength is None:
        raise ValueError("embedded SA requires a chain strength multiplier")
    physical_bqm = embed_bqm(
        bqm,
        embedding,
        target_adjacency,
        chain_strength=chain_strength,
    )
    seed = (
        args.seed
        + 3_000_017 * target_seed
        + 1_009 * message_bits
        + 31 * embedding_seed
        + int(chain_strength_multiplier * 1000)
    )
    start = time.perf_counter()
    sampleset = neal.SimulatedAnnealingSampler().sample(
        physical_bqm,
        num_reads=args.reads,
        num_sweeps=args.sweeps,
        seed=seed,
    )
    elapsed = time.perf_counter() - start
    logical_samples: list[tuple[dict[str, int], int, float, float | None]] = []
    for datum in sampleset.data():
        logical_sample, cbf = unembed_physical_sample(dict(datum.sample), embedding)
        logical_energy = qubo_energy(build.qubo, logical_sample, build.offset)
        logical_samples.append((logical_sample, int(getattr(datum, "num_occurrences", 1)), logical_energy, cbf))

    metrics = evaluate_logical_samples(
        samples=logical_samples,
        build=build,
        config=config,
        message_bits=message_bits,
        hash_bits=hash_bits,
        rounds=rounds,
        target_message=target_message,
        target_hash=target_hash,
        target_case=args.target_case,
        elapsed=elapsed,
        random_success_probability=random_success_probability,
        random_success_probability_ci95_low=random_success_probability_ci95_low,
        random_success_probability_ci95_high=random_success_probability_ci95_high,
        chain_break_available=True,
    )
    row = solver_row_from_metrics(
        metrics=metrics,
        instance=instance,
        config=config,
        case_key=case_key,
        solver_kind="embedded_sa",
        topology=topology,
        embedding_seed=embedding_seed,
        chain_strength_multiplier=chain_strength_multiplier,
        problem_reference_scale=reference_scale,
        actual_chain_strength=chain_strength,
        sampler_seed=seed,
        build=build,
        rounds=rounds,
        message_bits=message_bits,
        hash_bits=hash_bits,
        target_seed=target_seed,
        target_message=target_message,
        target_hash=target_hash,
        reads=args.reads,
        sweeps=args.sweeps,
        solve_seconds=elapsed,
        error="",
    )
    return row, metrics["stored_samples"]


def solver_row_from_metrics(
    *,
    metrics: dict[str, Any],
    instance: str,
    config: ModelConfig,
    case_key: str,
    solver_kind: str,
    topology: str,
    embedding_seed: int | None,
    chain_strength_multiplier: float | None,
    problem_reference_scale: float,
    actual_chain_strength: float | None,
    sampler_seed: int,
    build: BuildResult,
    rounds: int,
    message_bits: int,
    hash_bits: int,
    target_seed: int,
    target_message: list[int],
    target_hash: list[int],
    reads: int,
    sweeps: int,
    solve_seconds: float,
    error: str,
) -> SolverMetricRow:
    logical_elapsed = solve_seconds if solver_kind == "logical_sa" else None
    embedded_elapsed = solve_seconds if solver_kind == "embedded_sa" else None
    min_energy = metrics.get("min_energy_breakdown", {})
    min_hash = metrics.get("min_hamming_breakdown", {})
    min_violation = metrics.get("min_violation_breakdown", {})
    encoded_constraint_count = len(build.constraints) + len(build.fixed_values)

    def normalized_violation_rate(breakdown: dict[str, Any]) -> float | None:
        if encoded_constraint_count <= 0:
            return None
        total_violation = breakdown.get("total_violation_count")
        if total_violation is None:
            return None
        return float(total_violation) / encoded_constraint_count

    return SolverMetricRow(
        run_config_hash=RUN_CONFIG_HASH,
        git_commit=GIT_COMMIT,
        instance_id=instance,
        formulation=case_key,
        model_key=config.key,
        model_label=config.label,
        state_bits=config.state_bits,
        rounds=rounds,
        rate_bits=config.rate_bits,
        message_bits=message_bits,
        hash_bits=hash_bits,
        target_seed=target_seed,
        target_message=bench.bits_to_str(target_message),
        target_hash=bench.bits_to_str(target_hash),
        case_key=case_key,
        case=CASE_LABELS[case_key],
        solver_kind=solver_kind,
        topology=topology,
        embedding_seed=embedding_seed,
        chain_strength_multiplier=chain_strength_multiplier,
        problem_reference_scale=problem_reference_scale,
        actual_chain_strength=actual_chain_strength,
        sampler_seed=sampler_seed,
        normalized=bool(build.metadata["coefficients_normalized"]),
        normalization_divisor=float(build.metadata["coeff_normalization_divisor"]),
        and_penalty_weight=float(build.metadata["and_penalty_weight"]),
        chi_penalty_weight=float(build.metadata["chi_penalty_weight"]),
        xor_penalty_weight=float(build.metadata["xor_penalty_weight"]),
        reads=reads,
        sweeps=sweeps,
        total_occurrences=int(metrics["total_occurrences"]),
        sampling_succeeded=bool(metrics["sampling_succeeded"]),
        invalid_sample_count=int(metrics["invalid_sample_count"]),
        invalid_sample_occurrences=int(metrics["invalid_sample_occurrences"]),
        hash_valid_probability=float(metrics["hash_valid_probability"]),
        hash_valid_success_any=bool(metrics["hash_valid_success_any"]),
        qubo_feasible_probability=float(metrics["qubo_feasible_probability"]),
        qubo_feasible_success_any=bool(metrics["qubo_feasible_success_any"]),
        feasible_preimage_probability=float(metrics["feasible_preimage_probability"]),
        feasible_preimage_success_any=bool(metrics["feasible_preimage_success_any"]),
        per_read_valid_probability=float(metrics["per_read_valid_probability"]),
        valid_preimage_probability=float(metrics["valid_preimage_probability"]),
        valid_preimage_probability_definition=str(metrics["valid_preimage_probability_definition"]),
        any_valid_preimage=bool(metrics["any_valid_preimage"]),
        valid_preimage_success_any=bool(metrics["valid_preimage_success_any"]),
        best_energy=metrics["best_energy"],
        median_energy=metrics["median_energy"],
        lowest_energy_sample_hash_hamming_distance=metrics["lowest_energy_sample_hash_hamming_distance"],
        minimum_hash_hamming_distance_over_samples=metrics["minimum_hash_hamming_distance_over_samples"],
        lowest_violation_sample_hash_hamming_distance=metrics["lowest_violation_sample_hash_hamming_distance"],
        mean_hash_hamming_distance=metrics["mean_hash_hamming_distance"],
        mean_hash_hamming_distance_over_reads=metrics["mean_hash_hamming_distance_over_reads"],
        median_hash_hamming_distance_over_reads=metrics["median_hash_hamming_distance_over_reads"],
        top_1pct_low_energy_mean_hash_hamming_distance=metrics["top_1pct_low_energy_mean_hash_hamming_distance"],
        top_5pct_low_energy_mean_hash_hamming_distance=metrics["top_5pct_low_energy_mean_hash_hamming_distance"],
        energy_hash_hamming_pearson_correlation=metrics["energy_hash_hamming_pearson_correlation"],
        energy_hash_hamming_spearman_correlation=metrics["energy_hash_hamming_spearman_correlation"],
        distinct_hash_valid_messages=int(metrics["distinct_hash_valid_messages"]),
        distinct_qubo_feasible_logical_assignments=int(metrics["distinct_qubo_feasible_logical_assignments"]),
        distinct_feasible_preimages=int(metrics["distinct_feasible_preimages"]),
        distinct_valid_preimages=int(metrics["distinct_valid_preimages"]),
        unique_valid_preimages=int(metrics["unique_valid_preimages"]),
        distinct_messages=int(metrics["distinct_messages"]),
        duplicate_rate=metrics["duplicate_rate"],
        chain_break_fraction_mean=metrics["chain_break_fraction_mean"],
        chain_break_fraction_max=metrics["chain_break_fraction_max"],
        zero_chain_break_rate=metrics["zero_chain_break_rate"],
        zero_chain_break_success_rate=metrics["zero_chain_break_success_rate"],
        zero_chain_break_valid_probability=metrics["zero_chain_break_valid_probability"],
        random_success_probability=metrics.get("random_success_probability"),
        random_valid_probability=metrics.get("random_valid_probability"),
        random_hash_valid_probability=metrics.get("random_hash_valid_probability"),
        random_hash_valid_probability_ci95_low=metrics.get("random_hash_valid_probability_ci95_low"),
        random_hash_valid_probability_ci95_high=metrics.get("random_hash_valid_probability_ci95_high"),
        success_enrichment=metrics["success_enrichment"],
        hash_valid_enrichment=metrics["hash_valid_enrichment"],
        sa_wallclock_tts99_seconds=metrics["sa_wallclock_tts99_seconds"],
        sa_wallclock_tts99_hash_valid_seconds=metrics["sa_wallclock_tts99_hash_valid_seconds"],
        sa_wallclock_tts99_qubo_feasible_seconds=metrics["sa_wallclock_tts99_qubo_feasible_seconds"],
        sa_wallclock_tts99_feasible_preimage_seconds=metrics["sa_wallclock_tts99_feasible_preimage_seconds"],
        time_to_first_solution_seconds=metrics["time_to_first_solution_seconds"],
        logical_sa_elapsed_seconds=logical_elapsed,
        embedded_sa_elapsed_seconds=embedded_elapsed,
        solve_seconds=solve_seconds,
        encoded_constraint_count=encoded_constraint_count,
        min_energy_normalized_violation_rate=normalized_violation_rate(min_energy),
        min_violation_normalized_violation_rate=normalized_violation_rate(min_violation),
        min_hashdist_normalized_violation_rate=normalized_violation_rate(min_hash),
        min_energy_linear_violation_count=min_energy.get("linear_violation_count"),
        min_energy_chi_and_violation_count_new=min_energy.get("chi_and_violation_count"),
        min_energy_padding_violation_count=min_energy.get("padding_violation_count"),
        min_energy_round_constant_violation_count=min_energy.get("round_constant_violation_count"),
        min_energy_output_constraint_violation_count=min_energy.get("output_constraint_violation_count"),
        min_energy_total_violation_count=min_energy.get("total_violation_count"),
        min_violation_linear_violation_count=min_violation.get("linear_violation_count"),
        min_violation_chi_and_violation_count=min_violation.get("chi_and_violation_count"),
        min_violation_padding_violation_count=min_violation.get("padding_violation_count"),
        min_violation_round_constant_violation_count=min_violation.get("round_constant_violation_count"),
        min_violation_output_constraint_violation_count=min_violation.get("output_constraint_violation_count"),
        min_violation_total_violation_count=min_violation.get("total_violation_count"),
        min_hashdist_linear_violation_count=min_hash.get("linear_violation_count"),
        min_hashdist_chi_and_violation_count_new=min_hash.get("chi_and_violation_count"),
        min_hashdist_padding_violation_count=min_hash.get("padding_violation_count"),
        min_hashdist_round_constant_violation_count=min_hash.get("round_constant_violation_count"),
        min_hashdist_output_constraint_violation_count=min_hash.get("output_constraint_violation_count"),
        min_hashdist_total_violation_count=min_hash.get("total_violation_count"),
        min_energy_linear_layer_violation_count=min_energy.get("linear_layer_violation_count"),
        min_energy_chi_and_violation_count=min_energy.get("chi_and_violation_count"),
        min_energy_target_hash_violation_count=min_energy.get("target_hash_violation_count"),
        min_energy_linear_layer_penalty_contribution=None,
        min_energy_chi_and_penalty_contribution=None,
        min_energy_target_hash_penalty_contribution=None,
        min_hashdist_linear_layer_violation_count=min_hash.get("linear_layer_violation_count"),
        min_hashdist_chi_and_violation_count=min_hash.get("chi_and_violation_count"),
        min_hashdist_target_hash_violation_count=min_hash.get("target_hash_violation_count"),
        min_hashdist_linear_layer_penalty_contribution=None,
        min_hashdist_chi_and_penalty_contribution=None,
        min_hashdist_target_hash_penalty_contribution=None,
        error=error,
    )


def constraint_violations(
    *,
    build: BuildResult,
    sample: dict[str, int],
    config: ModelConfig,
    message_bits: int,
    hash_bits: int,
    rounds: int,
    target_hash: list[int],
    target_case: str,
) -> dict[str, Any]:
    assignment = {**sample, **build.fixed_values}
    linear = 0
    chi = 0
    padding = 0
    round_constant = 0
    _, missing_message_vars = extract_message_or_none(sample, message_bits)
    missing_constraint_vars: set[str] = set()
    for constraint in build.constraints:
        category = constraint["category"]
        violated = False
        if constraint["type"] == "xor":
            required_vars = list(constraint["variables"])
        elif constraint["type"] == "and":
            required_vars = [constraint["product"], constraint["left"], constraint["right"]]
        elif constraint["type"] == "chi_truth":
            required_vars = [constraint["a"], constraint["b"], constraint["c"], constraint["y"]]
        else:
            required_vars = []
        missing_vars = [var for var in required_vars if var not in assignment]
        if missing_vars:
            missing_constraint_vars.update(str(var) for var in missing_vars)
            violated = True
        if constraint["type"] == "xor":
            parity = int(constraint["constant"]) & 1
            if not missing_vars:
                for var in constraint["variables"]:
                    parity ^= int(assignment[var]) & 1
                violated = parity != 0
        elif constraint["type"] == "and":
            if not missing_vars:
                violated = (
                    int(assignment[constraint["product"]])
                    != (int(assignment[constraint["left"]]) & int(assignment[constraint["right"]]))
                )
        elif constraint["type"] == "chi_truth":
            if not missing_vars:
                a = int(assignment[constraint["a"]])
                b = int(assignment[constraint["b"]])
                c = int(assignment[constraint["c"]])
                y = int(assignment[constraint["y"]])
                violated = y != (a ^ ((b ^ 1) & c))
        if not violated:
            continue
        if category == "linear_layer":
            linear += 1
        elif category == "chi_and":
            chi += 1
        elif category == "padding":
            padding += 1
        elif category == "round_constant":
            round_constant += 1
        else:
            chi += 1

    for var in missing_message_vars:
        if var not in missing_constraint_vars:
            linear += 1

    output_violation = 0
    for var, expected in build.fixed_values.items():
        if var in sample and (int(sample[var]) & 1) != (int(expected) & 1):
            output_violation += 1
    total_violation = linear + chi + padding + round_constant + output_violation
    return {
        "linear_violation_count": linear,
        "chi_and_violation_count": chi,
        "padding_violation_count": padding,
        "round_constant_violation_count": round_constant,
        "output_constraint_violation_count": output_violation,
        "total_violation_count": total_violation,
        "all_constraints_satisfied": total_violation == 0,
        "linear_layer_violation_count": linear,
        "chi_and_violation_count": chi,
        "target_hash_violation_count": output_violation,
        "missing_message_variables": ",".join(missing_message_vars),
    }


def failure_rows_from_samples(
    *,
    stored_samples: list[dict[str, Any]],
    build: BuildResult,
    instance: str,
    config: ModelConfig,
    case_key: str,
    solver_kind: str,
    topology: str,
    chain_strength_multiplier: float | None,
    problem_reference_scale: float,
    actual_chain_strength: float | None,
    sampler_seed: int | None,
    rounds: int,
    message_bits: int,
    hash_bits: int,
    target_seed: int,
    target_message: list[int],
    target_hash: list[int],
    args: argparse.Namespace,
    limit: int,
    mode: str = "topk",
) -> list[FailureDiagnosticRow]:
    out: list[FailureDiagnosticRow] = []
    if not stored_samples or limit == 0:
        return out
    if mode == "all":
        ranked = list(stored_samples)
        diagnostic_kinds = ["all"] * len(ranked)
    elif mode == "summary":
        selected: list[tuple[str, dict[str, Any]]] = []
        selected.append(("lowest_energy", min(stored_samples, key=lambda item: (item["sample_energy"], item["total_violation_count"], item["hash_hamming_distance"]))))
        selected.append(("lowest_violation", min(stored_samples, key=lambda item: (item["total_violation_count"], item["sample_energy"], item["hash_hamming_distance"]))))
        selected.append(("lowest_hash_distance", min(stored_samples, key=lambda item: (item["hash_hamming_distance"], item["sample_energy"], item["total_violation_count"]))))
        deduped: list[tuple[str, dict[str, Any]]] = []
        seen: set[int] = set()
        for kind, item in selected:
            identity = id(item)
            if identity in seen:
                continue
            seen.add(identity)
            deduped.append((kind, item))
        ranked = [item for _, item in deduped]
        diagnostic_kinds = [kind for kind, _ in deduped]
    else:
        ranked = sorted(
            stored_samples,
            key=lambda item: (item["sample_energy"], item["total_violation_count"], item["hash_hamming_distance"], item["candidate_message"]),
        )[:limit]
        diagnostic_kinds = ["topk"] * len(ranked)

    for rank, (record, diagnostic_kind) in enumerate(zip(ranked, diagnostic_kinds), start=1):
        out.append(
            FailureDiagnosticRow(
                run_config_hash=RUN_CONFIG_HASH,
                git_commit=GIT_COMMIT,
                instance_id=instance,
                formulation=case_key,
                model_key=config.key,
                model_label=config.label,
                state_bits=config.state_bits,
                rounds=rounds,
                message_bits=message_bits,
                hash_bits=hash_bits,
                target_seed=target_seed,
                target_message=bench.bits_to_str(target_message),
                target_hash=bench.bits_to_str(target_hash),
                case_key=case_key,
                solver_kind=solver_kind,
                topology=topology,
                chain_strength_multiplier=chain_strength_multiplier,
                problem_reference_scale=problem_reference_scale,
                actual_chain_strength=actual_chain_strength,
                sampler_seed=sampler_seed,
                reads=args.reads,
                sweeps=args.sweeps,
                sample_rank=rank,
                diagnostic_kind=diagnostic_kind,
                num_occurrences=int(record["num_occurrences"]),
                sample_energy=float(record["sample_energy"]),
                candidate_message=str(record["candidate_message"]),
                candidate_hash=str(record["candidate_hash"]),
                hash_valid=bool(record["hash_valid"]),
                all_constraints_satisfied=bool(record["all_constraints_satisfied"]),
                feasible_preimage=bool(record["feasible_preimage"]),
                hash_hamming_distance=int(record["hash_hamming_distance"]),
                linear_violation_count=int(record["linear_violation_count"]),
                chi_and_violation_count=int(record["chi_and_violation_count"]),
                padding_violation_count=int(record["padding_violation_count"]),
                round_constant_violation_count=int(record["round_constant_violation_count"]),
                output_constraint_violation_count=int(record["output_constraint_violation_count"]),
                total_violation_count=int(record["total_violation_count"]),
                linear_layer_violation_count=int(record["linear_layer_violation_count"]),
                target_hash_violation_count=int(record["target_hash_violation_count"]),
                missing_message_variables=str(record["missing_message_variables"]),
                chain_break_fraction=record["chain_break_fraction"],
            )
        )
    return out


def sample_diagnostic_limit(args: argparse.Namespace, stored_samples: list[Any]) -> int:
    if args.sample_diagnostics_mode == "summary":
        return min(3, len(stored_samples))
    if args.sample_diagnostics_mode == "topk":
        return max(0, args.sample_diagnostics_topk)
    if args.sample_diagnostic_limit < 0:
        return len(stored_samples)
    return min(args.sample_diagnostic_limit, len(stored_samples))


def consistency_rows_from_samples(
    *,
    stored_samples: list[dict[str, Any]],
    instance: str,
    config: ModelConfig,
    case_key: str,
    solver_kind: str,
    topology: str,
    embedding_seed: int | None,
    chain_strength_multiplier: float | None,
    sampler_seed: int | None,
    rounds: int,
    message_bits: int,
    hash_bits: int,
    target_seed: int,
    target_message: list[int],
    target_hash: list[int],
) -> list[ConsistencyViolationRow]:
    rows: list[ConsistencyViolationRow] = []
    for record in stored_samples:
        if not bool(record["all_constraints_satisfied"]) or bool(record["hash_valid"]):
            continue
        rows.append(
            ConsistencyViolationRow(
                run_config_hash=RUN_CONFIG_HASH,
                git_commit=GIT_COMMIT,
                instance_id=instance,
                formulation=case_key,
                model_key=config.key,
                model_label=config.label,
                rounds=rounds,
                message_bits=message_bits,
                hash_bits=hash_bits,
                target_seed=target_seed,
                target_message=bench.bits_to_str(target_message),
                target_hash=bench.bits_to_str(target_hash),
                solver_kind=solver_kind,
                topology=topology,
                embedding_seed=embedding_seed,
                chain_strength_multiplier=chain_strength_multiplier,
                sampler_seed=sampler_seed,
                sample_energy=float(record["sample_energy"]),
                num_occurrences=int(record["num_occurrences"]),
                candidate_message=str(record["candidate_message"]),
                candidate_hash=str(record["candidate_hash"]),
                hash_hamming_distance=int(record["hash_hamming_distance"]),
                linear_violation_count=int(record["linear_violation_count"]),
                chi_and_violation_count=int(record["chi_and_violation_count"]),
                padding_violation_count=int(record["padding_violation_count"]),
                round_constant_violation_count=int(record["round_constant_violation_count"]),
                output_constraint_violation_count=int(record["output_constraint_violation_count"]),
                total_violation_count=int(record["total_violation_count"]),
                reason="qubo_feasible_but_forward_hash_not_target",
            )
        )
    return rows


def physical_coupler_count(
    embedding: dict[str, list[Any]],
    source_edges: list[Pair],
    target_edge_set: set[frozenset[Any]],
) -> int:
    used: set[frozenset[Any]] = set()
    for chain in embedding.values():
        chain_set = set(chain)
        for left in chain:
            for right in chain_set:
                if left != right and embed.edge_key(left, right) in target_edge_set:
                    used.add(embed.edge_key(left, right))
    for left, right in source_edges:
        for phys_left in embedding[left]:
            for phys_right in embedding[right]:
                key = embed.edge_key(phys_left, phys_right)
                if key in target_edge_set:
                    used.add(key)
    return len(used)


def embedding_rows_for_instance(
    *,
    instance: str,
    config: ModelConfig,
    case_key: str,
    rounds: int,
    message_bits: int,
    hash_bits: int,
    target_seed: int,
    target_message: list[int],
    target_hash: list[int],
    build: BuildResult,
    topologies: dict[str, tuple[list[Any], list[tuple[Any, Any]], dict[Any, set[Any]], set[frozenset[Any]]]],
    args: argparse.Namespace,
) -> tuple[list[EmbeddingMetricRow], dict[str, tuple[int, dict[str, list[Any]], dict[str, Any]]]]:
    stats = embed.source_graph_stats(build.qubo)
    reference_scale = problem_reference_scale(
        build.qubo,
        bool(build.metadata["coefficients_normalized"]),
    )
    rows: list[EmbeddingMetricRow] = []
    best_by_topology: dict[str, tuple[int, dict[str, list[Any]], dict[str, Any]]] = {}
    for topology, (target_nodes, target_edges, target_adjacency, target_edge_set) in topologies.items():
        for emb_seed in range(args.embedding_seeds):
            seed = (
                args.seed
                + 4_000_037 * target_seed
                + 17_171 * config.state_bits
                + 1_009 * message_bits
                + emb_seed
            )
            embedding, metrics, elapsed, errors = embed.find_best_embedding(
                stats["nodes"],
                stats["edges"],
                target_nodes,
                target_edges,
                target_adjacency,
                target_edge_set,
                repeats=1,
                timeout=args.embedding_timeout,
                seed=seed,
            )
            physical_couplers = None
            if embedding is not None and metrics is not None:
                physical_couplers = physical_coupler_count(embedding, stats["edges"], target_edge_set)
                current_key = (
                    float(metrics["chain_length_max"]),
                    float(metrics["chain_length_mean"]),
                    float(metrics["physical_qubits"]),
                    float(physical_couplers),
                )
                old = best_by_topology.get(topology)
                if old is None:
                    best_by_topology[topology] = (emb_seed, embedding, metrics | {"physical_couplers": physical_couplers})
                else:
                    old_metrics = old[2]
                    old_key = (
                        float(old_metrics["chain_length_max"]),
                        float(old_metrics["chain_length_mean"]),
                        float(old_metrics["physical_qubits"]),
                        float(old_metrics["physical_couplers"]),
                    )
                    if current_key < old_key:
                        best_by_topology[topology] = (emb_seed, embedding, metrics | {"physical_couplers": physical_couplers})

            rows.append(
                EmbeddingMetricRow(
                    run_config_hash=RUN_CONFIG_HASH,
                    git_commit=GIT_COMMIT,
                    instance_id=instance,
                    formulation=case_key,
                    model_key=config.key,
                    model_label=config.label,
                    state_bits=config.state_bits,
                    rounds=rounds,
                    rate_bits=config.rate_bits,
                    message_bits=message_bits,
                    hash_bits=hash_bits,
                    target_seed=target_seed,
                    target_message=bench.bits_to_str(target_message),
                    target_hash=bench.bits_to_str(target_hash),
                    case_key=case_key,
                    case=CASE_LABELS[case_key],
                    topology=topology,
                    embedding_seed=emb_seed,
                    embedding_found=embedding is not None,
                    embedding_seconds=elapsed,
                    logical_variables=int(stats["logical_variables"]),
                    logical_couplers=int(stats["logical_couplers"]),
                    target_nodes=len(target_nodes),
                    target_edges=len(target_edges),
                    physical_qubits=metrics["physical_qubits"] if metrics else None,
                    physical_couplers=physical_couplers,
                    expansion_ratio=metrics["embedding_expansion"] if metrics else None,
                    chain_length_mean=metrics["chain_length_mean"] if metrics else None,
                    chain_length_median=metrics["chain_length_median"] if metrics else None,
                    chain_length_max=metrics["chain_length_max"] if metrics else None,
                    chain_length_p90=metrics["chain_length_p90"] if metrics else None,
                    chain_length_p95=metrics["chain_length_p95"] if metrics else None,
                    nontrivial_chain_fraction=metrics["nontrivial_chain_fraction"] if metrics else None,
                    normalized=bool(build.metadata["coefficients_normalized"]),
                    normalization_divisor=float(build.metadata["coeff_normalization_divisor"]),
                    problem_reference_scale=reference_scale,
                    and_penalty_weight=float(build.metadata["and_penalty_weight"]),
                    chi_penalty_weight=float(build.metadata["chi_penalty_weight"]),
                    xor_penalty_weight=float(build.metadata["xor_penalty_weight"]),
                    error=errors,
                )
            )
    return rows, best_by_topology


def semantic_check_rows(
    *,
    config: ModelConfig,
    rounds: int,
    message_bits: int,
    hash_bits: int,
    target_seed: int,
    target_message: list[int],
    target_hash: list[int],
    exact_total: int | None,
    exact_count: int | None,
    exact_probability: float | None,
    exact_preimages: set[str] | None,
    builds: dict[str, BuildResult],
    args: argparse.Namespace,
) -> list[SemanticRow]:
    if config.key != "332":
        return []
    bench.Toy332QUBOBuilder = config.builder_class
    equivalent = True
    if exact_total is not None:
        for value in range(exact_total):
            message = bits_from_int(value, message_bits)
            baseline_hash = bench.forward_hash_bits(
                message,
                case="baseline",
                hash_bits=hash_bits,
                rounds=rounds,
                rate_bits=config.rate_bits,
            )
            chi_hash = bench.forward_hash_bits(
                message,
                case="chi_opt",
                hash_bits=hash_bits,
                rounds=rounds,
                rate_bits=config.rate_bits,
            )
            if baseline_hash != chi_hash:
                equivalent = False
                break

    rows: list[SemanticRow] = []
    for case_key, build in builds.items():
        mode = "sampled_neal"
        ground_energy = None
        degeneracy = None
        valid_ground = None
        invalid_ground = None
        false_positive = None
        false_negative = None
        gap = None
        unique_valid = None
        note = ""
        try:
            if len(embed.qubo_variables(build.qubo)) <= args.exact_variable_cap:
                import dimod

                bqm = dimod.BinaryQuadraticModel.from_qubo(build.qubo, offset=build.offset)
                sampleset = dimod.ExactSolver().sample(bqm)
                mode = "exact_bqm"
            else:
                import neal

                sampleset = neal.SimulatedAnnealingSampler().sample_qubo(
                    build.qubo,
                    num_reads=args.semantic_reads,
                    num_sweeps=args.sweeps,
                    seed=args.seed + 5_000_021 * target_seed + message_bits,
                )
            records: list[tuple[float, str, int]] = []
            valid_energies: list[float] = []
            invalid_energies: list[float] = []
            valid_messages: set[str] = set()
            for sample, occurrence, energy, _ in sample_data_from_sampleset(sampleset):
                message, missing = extract_message_or_none(sample, message_bits)
                if message is None:
                    records.append((energy, f"missing:{','.join(missing)}", -occurrence))
                    invalid_energies.append(energy)
                    continue
                digest = bench.forward_hash_bits(
                    message,
                    case=args.target_case,
                    hash_bits=hash_bits,
                    rounds=rounds,
                    rate_bits=config.rate_bits,
                )
                message_str = bench.bits_to_str(message)
                is_valid = digest == target_hash
                records.append((energy, message_str, occurrence if is_valid else -occurrence))
                if is_valid:
                    valid_energies.append(energy)
                    valid_messages.add(message_str)
                else:
                    invalid_energies.append(energy)
            if records:
                ground_energy = min(energy for energy, _, _ in records)
                ground_records = [record for record in records if record[0] == ground_energy]
                degeneracy = len({message for _, message, _ in ground_records})
                valid_ground = len({message for _, message, occurrence in ground_records if occurrence > 0})
                invalid_ground = len({message for _, message, occurrence in ground_records if occurrence < 0})
                false_positive = invalid_ground
                false_negative = bool(exact_count and valid_ground == 0)
                if valid_energies and invalid_energies:
                    gap = min(invalid_energies) - min(valid_energies)
                unique_valid = len(valid_messages)
        except Exception as exc:
            mode = "unavailable"
            note = str(exc)

        rows.append(
            SemanticRow(
                run_config_hash=RUN_CONFIG_HASH,
                git_commit=GIT_COMMIT,
                model_key=config.key,
                model_label=config.label,
                rounds=rounds,
                message_bits=message_bits,
                hash_bits=hash_bits,
                target_seed=target_seed,
                target_message=bench.bits_to_str(target_message),
                target_hash=bench.bits_to_str(target_hash),
                exact_message_count=exact_total,
                exact_preimage_count=exact_count,
                exact_random_success_probability=exact_probability,
                forward_semantic_equivalent=equivalent,
                case_key=case_key,
                case=CASE_LABELS[case_key],
                ground_analysis_mode=mode,
                ground_energy=ground_energy,
                ground_state_degeneracy=degeneracy,
                valid_ground_states=valid_ground,
                invalid_ground_states=invalid_ground,
                false_positive_ground_states=false_positive,
                false_negative_ground_state_flag=false_negative,
                valid_invalid_energy_gap=gap,
                sample_unique_valid_preimages=unique_valid,
                note=note,
            )
        )
    return rows


def bootstrap_ci(values: list[float], *, rng: random.Random, reps: int) -> tuple[float, float]:
    if not values:
        return math.nan, math.nan
    if len(values) == 1:
        return values[0], values[0]
    means = []
    for _ in range(reps):
        sample = [values[rng.randrange(len(values))] for _ in values]
        means.append(statistics.mean(sample))
    means.sort()
    low = means[int(0.025 * (len(means) - 1))]
    high = means[int(0.975 * (len(means) - 1))]
    return low, high


def sign_test_p_value(differences: list[float]) -> float | None:
    nonzero = [diff for diff in differences if diff != 0]
    n = len(nonzero)
    if n == 0:
        return None
    positives = sum(1 for diff in nonzero if diff > 0)
    k = min(positives, n - positives)
    # two-sided exact sign test under p=0.5
    prob = 2 * sum(math.comb(n, i) for i in range(k + 1)) / (2**n)
    return min(1.0, prob)


def aggregate_solver_rows(
    rows: list[SolverMetricRow],
    *,
    embedding_rows: list[EmbeddingMetricRow],
    bootstrap_reps: int,
    seed: int,
) -> list[AggregateRow]:
    embedding_success_lookup: dict[tuple[Any, ...], float] = {}
    embedding_groups: dict[tuple[Any, ...], list[EmbeddingMetricRow]] = {}
    for row in embedding_rows:
        key = (
            row.run_config_hash,
            row.model_key,
            row.rounds,
            row.message_bits,
            row.hash_bits,
            row.case_key,
            row.topology,
        )
        embedding_groups.setdefault(key, []).append(row)
    for key, group in embedding_groups.items():
        embedding_success_lookup[key] = statistics.mean(1.0 if row.embedding_found else 0.0 for row in group)

    groups: dict[tuple[Any, ...], list[SolverMetricRow]] = {}
    for row in rows:
        key = (
            row.run_config_hash,
            row.model_key,
            row.rounds,
            row.message_bits,
            row.hash_bits,
            row.case_key,
            row.solver_kind,
            row.topology,
            row.chain_strength_multiplier,
        )
        groups.setdefault(key, []).append(row)

    baseline_lookup: dict[tuple[Any, ...], list[SolverMetricRow]] = {}
    for row in rows:
        if row.case_key != "baseline":
            continue
        key = (
            row.run_config_hash,
            row.model_key,
            row.rounds,
            row.message_bits,
            row.hash_bits,
            row.solver_kind,
            row.topology,
            row.chain_strength_multiplier,
        )
        baseline_lookup.setdefault(key, []).append(row)

    out: list[AggregateRow] = []
    rng = random.Random(seed)
    for key, group in sorted(groups.items()):
        values = [row.feasible_preimage_probability for row in group]
        low, high = bootstrap_ci(values, rng=rng, reps=bootstrap_reps)
        paired_diff: float | None = None
        paired_p: float | None = None
        paired_n = 0
        paired_against = ""
        if group[0].case_key == "chi_opt":
            base_key = (
                group[0].run_config_hash,
                group[0].model_key,
                group[0].rounds,
                group[0].message_bits,
                group[0].hash_bits,
                group[0].solver_kind,
                group[0].topology,
                group[0].chain_strength_multiplier,
            )
            baseline_by_pair = {
                (
                    row.target_seed,
                    row.embedding_seed,
                ): row.feasible_preimage_probability
                for row in baseline_lookup.get(base_key, [])
            }
            diffs = []
            for row in group:
                pair_key = (row.target_seed, row.embedding_seed)
                if pair_key in baseline_by_pair:
                    diffs.append(row.feasible_preimage_probability - baseline_by_pair[pair_key])
            if diffs:
                paired_diff = statistics.mean(diffs)
                paired_p = sign_test_p_value(diffs)
                paired_n = len(diffs)
                paired_against = "baseline"

        first = group[0]
        sampling_succeeded_rows = [row for row in group if row.sampling_succeeded]
        sampling_success_rate = statistics.mean(1.0 if row.sampling_succeeded else 0.0 for row in group)
        if first.solver_kind == "logical_sa":
            embedding_success_rate = 1.0
        else:
            embedding_success_rate = embedding_success_lookup.get(
                (
                    first.run_config_hash,
                    first.model_key,
                    first.rounds,
                    first.message_bits,
                    first.hash_bits,
                    first.case_key,
                    first.topology,
                ),
                0.0,
            )
        hash_valid_success_rate = statistics.mean(1.0 if row.hash_valid_success_any else 0.0 for row in group)
        qubo_feasible_success_rate = statistics.mean(1.0 if row.qubo_feasible_success_any else 0.0 for row in group)
        feasible_preimage_success_rate = statistics.mean(1.0 if row.feasible_preimage_success_any else 0.0 for row in group)
        out.append(
            AggregateRow(
                run_config_hash=first.run_config_hash,
                git_commit=first.git_commit,
                group_key="|".join(str(part) for part in key),
                model_key=first.model_key,
                model_label=first.model_label,
                state_bits=first.state_bits,
                rounds=first.rounds,
                message_bits=first.message_bits,
                hash_bits=first.hash_bits,
                case_key=first.case_key,
                case=first.case,
                solver_kind=first.solver_kind,
                topology=first.topology,
                chain_strength_multiplier=first.chain_strength_multiplier,
                actual_chain_strength=first.actual_chain_strength,
                rows=len(group),
                sampling_success_rate=sampling_success_rate,
                embedding_success_rate=embedding_success_rate,
                end_to_end_success_rate=embedding_success_rate * feasible_preimage_success_rate,
                mean_per_read_valid_probability=(
                    statistics.mean(row.per_read_valid_probability for row in sampling_succeeded_rows)
                    if sampling_succeeded_rows
                    else 0.0
                ),
                mean_hash_valid_probability=statistics.mean(row.hash_valid_probability for row in group),
                mean_qubo_feasible_probability=statistics.mean(row.qubo_feasible_probability for row in group),
                mean_feasible_preimage_probability=statistics.mean(row.feasible_preimage_probability for row in group),
                mean_valid_preimage_probability=statistics.mean(row.valid_preimage_probability for row in group),
                ci95_low=low,
                ci95_high=high,
                trial_success_rate=feasible_preimage_success_rate,
                hash_valid_success_rate=hash_valid_success_rate,
                qubo_feasible_success_rate=qubo_feasible_success_rate,
                feasible_preimage_success_rate=feasible_preimage_success_rate,
                mean_unique_valid_preimages=statistics.mean(row.unique_valid_preimages for row in group),
                mean_distinct_hash_valid_messages=statistics.mean(row.distinct_hash_valid_messages for row in group),
                mean_distinct_qubo_feasible_logical_assignments=statistics.mean(row.distinct_qubo_feasible_logical_assignments for row in group),
                mean_distinct_feasible_preimages=statistics.mean(row.distinct_feasible_preimages for row in group),
                mean_best_energy=mean_optional(row.best_energy for row in group),
                mean_hash_hamming_distance=mean_optional(row.mean_hash_hamming_distance for row in group),
                mean_lowest_energy_sample_hash_hamming_distance=mean_optional(row.lowest_energy_sample_hash_hamming_distance for row in group),
                mean_lowest_violation_sample_hash_hamming_distance=mean_optional(row.lowest_violation_sample_hash_hamming_distance for row in group),
                mean_chain_break_fraction=mean_optional(row.chain_break_fraction_mean for row in group),
                mean_zero_chain_break_success_rate=mean_optional(row.zero_chain_break_success_rate for row in group),
                mean_success_enrichment=mean_optional(row.success_enrichment for row in group),
                mean_hash_valid_enrichment=mean_optional(row.hash_valid_enrichment for row in group),
                mean_sa_wallclock_tts99_seconds=mean_optional(row.sa_wallclock_tts99_seconds for row in group),
                mean_sa_wallclock_tts99_hash_valid_seconds=mean_optional(row.sa_wallclock_tts99_hash_valid_seconds for row in group),
                mean_sa_wallclock_tts99_qubo_feasible_seconds=mean_optional(row.sa_wallclock_tts99_qubo_feasible_seconds for row in group),
                mean_sa_wallclock_tts99_feasible_preimage_seconds=mean_optional(row.sa_wallclock_tts99_feasible_preimage_seconds for row in group),
                paired_against=paired_against,
                paired_mean_difference_chi_minus_baseline=paired_diff,
                paired_sign_test_p_value=paired_p,
                paired_n=paired_n,
            )
        )
    return out


def write_csv(path: Path, rows: list[Any], fieldnames: list[str]) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            raw = row if isinstance(row, dict) else asdict(row)
            writer.writerow({field: raw.get(field, "") for field in fieldnames})


def plot_outputs(
    *,
    prefix: Path,
    logical_rows: list[LogicalMetricRow],
    embedding_rows: list[EmbeddingMetricRow],
    solver_rows: list[SolverMetricRow],
) -> list[Path]:
    mpl_cache = Path(os.environ.get("MPLCONFIGDIR", "/private/tmp/codex_matplotlib_cache"))
    mpl_cache.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("MPLCONFIGDIR", str(mpl_cache))
    try:
        import matplotlib.pyplot as plt
    except Exception as exc:
        print(f"Skipping plots because matplotlib could not be imported: {exc}")
        return []

    paths: list[Path] = []
    colors = {"baseline": "#2563eb", "chi_opt": "#d97706"}

    def by_case(rows: Iterable[Any]) -> dict[str, list[Any]]:
        grouped: dict[str, list[Any]] = {}
        for row in rows:
            grouped.setdefault(row.case_key, []).append(row)
        return grouped

    def clean_value(value: Any) -> float | None:
        if value is None:
            return None
        try:
            number = float(value)
        except (TypeError, ValueError):
            return None
        return number if math.isfinite(number) else None

    def median_ci(values: list[float]) -> tuple[float, float, float]:
        if not values:
            return math.nan, math.nan, math.nan
        median = statistics.median(values)
        if len(values) == 1:
            return median, median, median
        rng = random.Random(20260715 + len(values))
        medians = []
        for _ in range(500):
            sample = [values[rng.randrange(len(values))] for _ in values]
            medians.append(statistics.median(sample))
        medians.sort()
        return median, medians[int(0.025 * (len(medians) - 1))], medians[int(0.975 * (len(medians) - 1))]

    def plot_message_median(
        ax: Any,
        rows: list[Any],
        attr: str,
        *,
        label_prefix: str = "",
    ) -> bool:
        grouped: dict[tuple[str, int], list[float]] = {}
        for row in rows:
            value = clean_value(getattr(row, attr))
            if value is None:
                continue
            grouped.setdefault((row.case_key, row.message_bits), []).append(value)
        plotted = False
        for case_key in sorted({key[0] for key in grouped}):
            xs: list[int] = []
            ys: list[float] = []
            lows: list[float] = []
            highs: list[float] = []
            for (case, message_bits), values in sorted(grouped.items(), key=lambda item: item[0][1]):
                if case != case_key:
                    continue
                median, low, high = median_ci(values)
                xs.append(message_bits)
                ys.append(median)
                lows.append(low)
                highs.append(high)
            if not xs:
                continue
            label = f"{label_prefix}{CASE_LABELS[case_key]}"
            ax.plot(xs, ys, marker="o", label=label, color=colors.get(case_key), alpha=0.9)
            ax.fill_between(xs, lows, highs, color=colors.get(case_key), alpha=0.16, linewidth=0)
            plotted = True
        return plotted

    if logical_rows:
        fig, axes = plt.subplots(2, 2, figsize=(12, 7.4), dpi=160)
        fig.suptitle("Logical QUBO scaling", fontsize=14, fontweight="bold")
        panels = [
            ("Logical variables", "logical_variables"),
            ("Couplers", "couplers"),
            ("Density", "density"),
            ("Dynamic range", "dynamic_range"),
        ]
        for ax, (title, attr) in zip(axes.ravel(), panels):
            plotted = plot_message_median(ax, logical_rows, attr)
            ax.set_title(title)
            ax.set_xlabel("Message bits")
            ax.grid(True, alpha=0.3)
            if plotted:
                ax.legend()
        fig.tight_layout(rect=[0, 0, 1, 0.94])
        path = prefix.with_name(prefix.name + "_logical_scaling.png")
        fig.savefig(path)
        plt.close(fig)
        paths.append(path)

    successful_embeddings = [row for row in embedding_rows if row.embedding_found]
    if successful_embeddings:
        fig, axes = plt.subplots(2, 2, figsize=(12, 7.4), dpi=160)
        fig.suptitle("Minor embedding metrics", fontsize=14, fontweight="bold")
        panels = [
            ("Physical qubits", "physical_qubits"),
            ("Expansion ratio", "expansion_ratio"),
            ("Mean chain length", "chain_length_mean"),
            ("p90 chain length", "chain_length_p90"),
        ]
        for ax, (title, attr) in zip(axes.ravel(), panels):
            plotted = plot_message_median(ax, successful_embeddings, attr)
            ax.set_title(title)
            ax.set_xlabel("Message bits")
            ax.grid(True, alpha=0.3)
            if plotted:
                ax.legend()
        fig.tight_layout(rect=[0, 0, 1, 0.94])
        path = prefix.with_name(prefix.name + "_embedding_metrics.png")
        fig.savefig(path)
        plt.close(fig)
        paths.append(path)

    if solver_rows:
        fig, axes = plt.subplots(2, 2, figsize=(12, 7.4), dpi=160)
        fig.suptitle("SA preimage metrics", fontsize=14, fontweight="bold")
        panels = [
            ("Hash-valid probability", "hash_valid_probability"),
            ("QUBO-feasible probability", "qubo_feasible_probability"),
            ("Feasible-preimage probability", "feasible_preimage_probability"),
            ("Feasible-preimage TTS99 seconds", "sa_wallclock_tts99_feasible_preimage_seconds"),
        ]
        for ax, (title, attr) in zip(axes.ravel(), panels):
            plotted = plot_message_median(ax, solver_rows, attr)
            ax.set_title(title)
            ax.set_xlabel("Message bits")
            ax.grid(True, alpha=0.3)
            if plotted:
                ax.legend()
        fig.tight_layout(rect=[0, 0, 1, 0.94])
        path = prefix.with_name(prefix.name + "_solver_metrics.png")
        fig.savefig(path)
        plt.close(fig)
        paths.append(path)

    embedded_solver_rows = [row for row in solver_rows if row.solver_kind == "embedded_sa"]
    if embedded_solver_rows:
        fig, ax = plt.subplots(1, 1, figsize=(7.5, 4.2), dpi=160)
        fig.suptitle("Embedded SA chain-break fraction", fontsize=14, fontweight="bold")
        plotted = plot_message_median(ax, embedded_solver_rows, "chain_break_fraction_mean")
        ax.set_title("Chain break fraction")
        ax.set_xlabel("Message bits")
        ax.grid(True, alpha=0.3)
        if plotted:
            ax.legend()
        fig.tight_layout(rect=[0, 0, 1, 0.9])
        path = prefix.with_name(prefix.name + "_embedded_chain_break_metrics.png")
        fig.savefig(path)
        plt.close(fig)
        paths.append(path)

    chain_rows = [row for row in solver_rows if row.solver_kind == "embedded_sa" and row.chain_strength_multiplier is not None]
    if chain_rows:
        fig, axes = plt.subplots(1, 3, figsize=(13, 3.8), dpi=160)
        fig.suptitle("Embedded SA chain-strength sweep", fontsize=14, fontweight="bold")
        panels = [
            ("Feasible-preimage probability", "feasible_preimage_probability"),
            ("Chain break fraction", "chain_break_fraction_mean"),
            ("Logical energy", "median_energy"),
        ]
        for ax, (title, attr) in zip(axes.ravel(), panels):
            grouped: dict[tuple[str, float], list[float]] = {}
            for row in chain_rows:
                value = clean_value(getattr(row, attr))
                if value is None:
                    continue
                grouped.setdefault((row.case_key, float(row.chain_strength_multiplier)), []).append(value)
            plotted = False
            for case_key in sorted({key[0] for key in grouped}):
                xs: list[float] = []
                ys: list[float] = []
                lows: list[float] = []
                highs: list[float] = []
                for (case, multiplier), values in sorted(grouped.items(), key=lambda item: item[0][1]):
                    if case != case_key:
                        continue
                    median, low, high = median_ci(values)
                    xs.append(multiplier)
                    ys.append(median)
                    lows.append(low)
                    highs.append(high)
                ax.plot(xs, ys, marker="o", label=CASE_LABELS[case_key], color=colors.get(case_key), alpha=0.9)
                ax.fill_between(xs, lows, highs, color=colors.get(case_key), alpha=0.16, linewidth=0)
                plotted = True
            ax.set_title(title)
            ax.set_xlabel("Chain-strength multiplier")
            ax.grid(True, alpha=0.3)
            if plotted:
                ax.legend()
        fig.tight_layout(rect=[0, 0, 1, 0.9])
        path = prefix.with_name(prefix.name + "_chain_strength_metrics.png")
        fig.savefig(path)
        plt.close(fig)
        paths.append(path)

    return paths


def build_topologies(args: argparse.Namespace) -> dict[str, tuple[list[Any], list[tuple[Any, Any]], dict[Any, set[Any]], set[frozenset[Any]]]]:
    topologies: dict[str, tuple[list[Any], list[tuple[Any, Any]], dict[Any, set[Any]], set[frozenset[Any]]]] = {}
    dnx = embed.require_module("dwave_networkx", "python3 -m pip install dwave-ocean-sdk")
    for topology in args.topologies:
        if topology == "pegasus":
            graph = embed.make_dwave_networkx_graph(dnx.pegasus_graph, args.pegasus_size)
            name = f"pegasus_m{args.pegasus_size}"
        elif topology == "zephyr":
            graph = embed.make_dwave_networkx_graph(dnx.zephyr_graph, args.zephyr_size)
            name = f"zephyr_m{args.zephyr_size}"
        else:
            raise ValueError(f"unsupported topology: {topology}")
        nodes = list(graph.nodes)
        edges = list(graph.edges)
        adjacency = embed.adjacency_from_edges(nodes, edges)
        edge_set = {embed.edge_key(left, right) for left, right in edges}
        topologies[name] = (nodes, edges, adjacency, edge_set)
    return topologies


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Hardware-aware toy Keccak preimage QUBO benchmark.")
    parser.add_argument("--models", nargs="+", choices=["332", "554"], default=["332", "554"])
    parser.add_argument("--rounds", default="2", help="comma list/ranges, e.g. 1:3 or 2")
    parser.add_argument("--target-seeds", default="0:2", help="comma list/ranges")
    parser.add_argument("--cases", nargs="+", choices=list(CASE_KEYS), default=list(CASE_KEYS))
    parser.add_argument("--seed", type=int, default=20260710)

    parser.add_argument("--rate-332", type=int, default=14)
    parser.add_argument("--message-bits-332", default="4:11")
    parser.add_argument("--target-message-bits-332", type=int, default=4)
    parser.add_argument("--hash-bits-332", default="4")

    parser.add_argument("--rate-554", type=int, default=68)
    parser.add_argument("--message-bits-554", default="8,16,24,32,40,48,56,65")
    parser.add_argument("--target-message-bits-554", type=int, default=8)
    parser.add_argument("--hash-bits-554", default="8")

    parser.add_argument("--topologies", nargs="+", choices=["pegasus", "zephyr"], default=["pegasus", "zephyr"])
    parser.add_argument("--pegasus-size", type=int, default=16)
    parser.add_argument("--zephyr-size", type=int, default=16)
    parser.add_argument("--embedding-seeds", type=int, default=20)
    parser.add_argument("--embedding-timeout", type=int, default=60)
    parser.add_argument("--solve-embedding-policy", choices=["best", "all"], default="best")
    parser.add_argument("--chain-strengths", default="0.5,1,1.5,2,3,4")

    parser.add_argument("--reads", type=int, default=1000)
    parser.add_argument("--sweeps", type=int, default=10000)
    parser.add_argument("--semantic-reads", type=int, default=5000)
    parser.add_argument("--random-reads", type=int, default=10000)
    parser.add_argument("--exact-message-cap", type=int, default=1 << 16)
    parser.add_argument("--exact-variable-cap", type=int, default=24)
    parser.add_argument("--bootstrap-reps", type=int, default=1000)
    parser.add_argument("--failure-sample-limit", type=int, default=25)
    parser.add_argument(
        "--sample-diagnostic-limit",
        type=int,
        default=-1,
        help="number of unique solver samples to write per solver row; -1 writes all stored samples",
    )
    parser.add_argument(
        "--sample-diagnostics-mode",
        choices=["summary", "topk", "all"],
        default="summary",
        help="raw sample diagnostics volume control",
    )
    parser.add_argument("--sample-diagnostics-topk", type=int, default=25)

    parser.add_argument("--and-penalty-weight", type=int, default=6)
    parser.add_argument("--chi-penalty-weight", type=float, default=1)
    parser.add_argument("--xor-penalty-weight", type=int, default=1)
    parser.add_argument("--normalize-coefficients", action="store_true")
    parser.add_argument("--target-case", choices=list(CASE_KEYS), default="baseline")
    parser.add_argument("--no-prune-final-nonhash", dest="prune_final_nonhash", action="store_false")
    parser.add_argument("--run-logical-metrics", action="store_true", help="run logical graph/BQM metric stage")
    parser.add_argument("--run-embedding", action="store_true", help="run minor-embedding metric stage")
    parser.add_argument("--run-logical-sa", action="store_true", help="run logical Neal simulated annealing stage")
    parser.add_argument("--run-embedded-sa", action="store_true", help="run embedded Neal simulated annealing stage")
    parser.add_argument("--resume", action="store_true", help="skip instance/seed/config combinations already present in output CSV files")
    parser.add_argument(
        "--jobs",
        type=int,
        default=0,
        help="parallel worker processes; 0 uses about half of available CPU cores, 1 disables multiprocessing",
    )
    parser.add_argument("--skip-embedded-sa", action="store_true")
    parser.add_argument("--skip-logical-sa", action="store_true")
    parser.add_argument("--out-dir", default=str(SCRIPT_DIR))
    parser.add_argument("--out-prefix", default=None)
    parser.set_defaults(prune_final_nonhash=True)
    return parser.parse_args()


def validate_args(args: argparse.Namespace, configs: list[ModelConfig]) -> None:
    if args.reads < 1 or args.sweeps < 1:
        raise ValueError("reads and sweeps must be positive")
    if args.embedding_seeds < 1:
        raise ValueError("embedding-seeds must be positive")
    if args.jobs < 0:
        raise ValueError("jobs must be nonnegative; use 0 for auto")
    if args.and_penalty_weight <= 0 or args.chi_penalty_weight <= 0 or args.xor_penalty_weight <= 0:
        raise ValueError("penalty weights must be positive")
    for config in configs:
        validate_model_config(config)


def output_prefix(args: argparse.Namespace) -> Path:
    out_dir = Path(args.out_dir).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    if args.out_prefix:
        return out_dir / args.out_prefix
    models = "".join(args.models)
    topologies = "_".join(args.topologies)
    stem = (
        f"hardware_keccak_{models}_{topologies}"
        f"_reads{args.reads}_sweeps{args.sweeps}_emb{args.embedding_seeds}"
    )
    if args.normalize_coefficients:
        stem += "_normcoeff"
    stem += f"_chipen{args.chi_penalty_weight:g}"
    return out_dir / stem


_WORKER_ARGS: argparse.Namespace | None = None
_WORKER_TOPOLOGIES: dict[str, tuple[list[Any], list[tuple[Any, Any]], dict[Any, set[Any]], set[frozenset[Any]]]] = {}
_WORKER_CONFIG_BY_KEY: dict[str, ModelConfig] = {}
_WORKER_CHAIN_STRENGTHS: tuple[float, ...] = ()
_WORKER_EXISTING_LOGICAL_KEYS: set[tuple[str, str]] = set()
_WORKER_EXISTING_EMBEDDING_KEYS: set[tuple[str, str, str, str]] = set()
_WORKER_EXISTING_SOLVER_KEYS: set[tuple[str, str, str, str, str, str, str, str]] = set()
_WORKER_EXISTING_SEMANTIC_KEYS: set[tuple[str, str, str, str, str, str, str]] = set()
_WORKER_BUILD_CACHE: dict[tuple[Any, ...], BuildResult] = {}


def initialize_parallel_worker(
    args_payload: dict[str, Any],
    topologies: dict[str, tuple[list[Any], list[tuple[Any, Any]], dict[Any, set[Any]], set[frozenset[Any]]]],
    existing_logical_keys: set[tuple[str, str]],
    existing_embedding_keys: set[tuple[str, str, str, str]],
    existing_solver_keys: set[tuple[str, str, str, str, str, str, str, str]],
    existing_semantic_keys: set[tuple[str, str, str, str, str, str, str]],
    chain_strengths: tuple[float, ...],
    run_config_hash_value: str,
    git_commit_value: str,
) -> None:
    global RUN_CONFIG_HASH, GIT_COMMIT
    global _WORKER_ARGS, _WORKER_TOPOLOGIES, _WORKER_CONFIG_BY_KEY, _WORKER_CHAIN_STRENGTHS
    global _WORKER_EXISTING_LOGICAL_KEYS, _WORKER_EXISTING_EMBEDDING_KEYS
    global _WORKER_EXISTING_SOLVER_KEYS, _WORKER_EXISTING_SEMANTIC_KEYS, _WORKER_BUILD_CACHE

    args = argparse.Namespace(**args_payload)
    RUN_CONFIG_HASH = run_config_hash_value
    GIT_COMMIT = git_commit_value
    _WORKER_ARGS = args
    _WORKER_TOPOLOGIES = topologies
    _WORKER_CONFIG_BY_KEY = {config.key: config for config in model_configs_from_args(args)}
    _WORKER_CHAIN_STRENGTHS = chain_strengths
    _WORKER_EXISTING_LOGICAL_KEYS = existing_logical_keys
    _WORKER_EXISTING_EMBEDDING_KEYS = existing_embedding_keys
    _WORKER_EXISTING_SOLVER_KEYS = existing_solver_keys
    _WORKER_EXISTING_SEMANTIC_KEYS = existing_semantic_keys
    _WORKER_BUILD_CACHE = {}


def parallel_process_instance_task(task: InstanceTask) -> InstanceTaskResult:
    if _WORKER_ARGS is None:
        raise RuntimeError("parallel worker was not initialized")
    return process_instance_task(
        task=task,
        args=_WORKER_ARGS,
        config_by_key=_WORKER_CONFIG_BY_KEY,
        topologies=_WORKER_TOPOLOGIES,
        chain_strengths=_WORKER_CHAIN_STRENGTHS,
        existing_logical_keys=_WORKER_EXISTING_LOGICAL_KEYS,
        existing_embedding_keys=_WORKER_EXISTING_EMBEDDING_KEYS,
        existing_solver_keys=_WORKER_EXISTING_SOLVER_KEYS,
        existing_semantic_keys=_WORKER_EXISTING_SEMANTIC_KEYS,
        build_cache=_WORKER_BUILD_CACHE,
    )


def process_instance_task(
    *,
    task: InstanceTask,
    args: argparse.Namespace,
    config_by_key: dict[str, ModelConfig],
    topologies: dict[str, tuple[list[Any], list[tuple[Any, Any]], dict[Any, set[Any]], set[frozenset[Any]]]],
    chain_strengths: tuple[float, ...],
    existing_logical_keys: set[tuple[str, str]],
    existing_embedding_keys: set[tuple[str, str, str, str]],
    existing_solver_keys: set[tuple[str, str, str, str, str, str, str, str]],
    existing_semantic_keys: set[tuple[str, str, str, str, str, str, str]],
    build_cache: dict[tuple[Any, ...], BuildResult],
) -> InstanceTaskResult:
    config = config_by_key[task.model_key]
    result = InstanceTaskResult(
        index=task.index,
        model_label=config.label,
        rounds=task.rounds,
        message_bits=task.message_bits,
        hash_bits=task.hash_bits,
        target_seed=task.target_seed,
        completed_cases=0,
        progress_lines=[],
        errors=[],
        semantic_rows=[],
        logical_rows=[],
        embedding_rows=[],
        solver_rows=[],
        failure_rows=[],
        sample_rows=[],
        consistency_rows=[],
    )

    target_message, target_hash = make_target(
        config,
        task.target_seed,
        task.hash_bits,
        task.rounds,
        args.seed,
        args.target_case,
    )
    exact_total, exact_count, exact_probability, exact_preimages = exact_preimage_stats(
        config=config,
        message_bits=task.message_bits,
        hash_bits=task.hash_bits,
        rounds=task.rounds,
        target_hash=target_hash,
        target_case=args.target_case,
        max_messages=args.exact_message_cap,
    )
    random_probability = exact_probability
    random_probability_ci_low = exact_probability
    random_probability_ci_high = exact_probability
    if random_probability is None:
        (
            random_probability,
            random_probability_ci_low,
            random_probability_ci_high,
        ) = random_sample_baseline_stats(
            config=config,
            message_bits=task.message_bits,
            hash_bits=task.hash_bits,
            rounds=task.rounds,
            target_hash=target_hash,
            target_case=args.target_case,
            seed=args.seed + task.target_seed + task.message_bits + task.hash_bits,
            reads=args.random_reads,
        )

    builds_for_semantic: dict[str, BuildResult] = {}
    for case_key in args.cases:
        inst = instance_id(
            model_key=config.key,
            rounds=task.rounds,
            message_bits=task.message_bits,
            hash_bits=task.hash_bits,
            target_seed=task.target_seed,
            case_key=case_key,
        )
        try:
            build_key = (
                task.target_seed,
                config.key,
                task.rounds,
                task.message_bits,
                task.hash_bits,
                bench.bits_to_str(target_hash),
                case_key,
                bool(args.normalize_coefficients),
                args.and_penalty_weight,
                args.chi_penalty_weight,
                args.xor_penalty_weight,
                bool(args.prune_final_nonhash),
            )
            build = build_cache.get(build_key)
            if build is None:
                build = build_annotated_qubo(
                    config=config,
                    case_key=case_key,
                    target_hash=target_hash,
                    message_bits=task.message_bits,
                    hash_bits=task.hash_bits,
                    rounds=task.rounds,
                    args=args,
                )
                build_cache[build_key] = build
            builds_for_semantic[case_key] = build

            if args.run_logical_metrics and (RUN_CONFIG_HASH, inst) not in existing_logical_keys:
                result.logical_rows.append(
                    logical_metric_row(
                        instance=inst,
                        config=config,
                        case_key=case_key,
                        rounds=task.rounds,
                        message_bits=task.message_bits,
                        hash_bits=task.hash_bits,
                        target_seed=task.target_seed,
                        target_message=target_message,
                        target_hash=target_hash,
                        build=build,
                    )
                )

            logical_solver_key = solver_resume_key_from_parts(
                instance=inst,
                solver_kind="logical_sa",
                topology="logical",
                embedding_seed=None,
                chain_strength_multiplier=None,
                reads=args.reads,
                sweeps=args.sweeps,
            )
            if args.run_logical_sa and logical_solver_key not in existing_solver_keys:
                try:
                    solver_row, stored_samples = run_logical_sa(
                        build=build,
                        config=config,
                        instance=inst,
                        case_key=case_key,
                        rounds=task.rounds,
                        message_bits=task.message_bits,
                        hash_bits=task.hash_bits,
                        target_seed=task.target_seed,
                        target_message=target_message,
                        target_hash=target_hash,
                        random_success_probability=random_probability,
                        random_success_probability_ci95_low=random_probability_ci_low,
                        random_success_probability_ci95_high=random_probability_ci_high,
                        args=args,
                    )
                    result.solver_rows.append(solver_row)
                    result.sample_rows.extend(
                        failure_rows_from_samples(
                            stored_samples=stored_samples,
                            build=build,
                            instance=inst,
                            config=config,
                            case_key=case_key,
                            solver_kind="logical_sa",
                            topology="logical",
                            chain_strength_multiplier=None,
                            problem_reference_scale=solver_row.problem_reference_scale,
                            actual_chain_strength=None,
                            sampler_seed=solver_row.sampler_seed,
                            rounds=task.rounds,
                            message_bits=task.message_bits,
                            hash_bits=task.hash_bits,
                            target_seed=task.target_seed,
                            target_message=target_message,
                            target_hash=target_hash,
                            args=args,
                            limit=sample_diagnostic_limit(args, stored_samples),
                            mode=args.sample_diagnostics_mode,
                        )
                    )
                    result.consistency_rows.extend(
                        consistency_rows_from_samples(
                            stored_samples=stored_samples,
                            instance=inst,
                            config=config,
                            case_key=case_key,
                            solver_kind="logical_sa",
                            topology="logical",
                            embedding_seed=None,
                            chain_strength_multiplier=None,
                            sampler_seed=solver_row.sampler_seed,
                            rounds=task.rounds,
                            message_bits=task.message_bits,
                            hash_bits=task.hash_bits,
                            target_seed=task.target_seed,
                            target_message=target_message,
                            target_hash=target_hash,
                        )
                    )
                except Exception as exc:
                    result.errors.append(f"Logical SA failed for {inst}: {exc}")

            emb_rows: list[EmbeddingMetricRow] = []
            best_embeddings: dict[str, tuple[int, dict[str, list[Any]], dict[str, Any]]] = {}
            if args.run_embedding:
                emb_rows, best_embeddings = embedding_rows_for_instance(
                    instance=inst,
                    config=config,
                    case_key=case_key,
                    rounds=task.rounds,
                    message_bits=task.message_bits,
                    hash_bits=task.hash_bits,
                    target_seed=task.target_seed,
                    target_message=target_message,
                    target_hash=target_hash,
                    build=build,
                    topologies=topologies,
                    args=args,
                )
                result.embedding_rows.extend(
                    row
                    for row in emb_rows
                    if embedding_resume_key_from_row(
                        {
                            "run_config_hash": row.run_config_hash,
                            "instance_id": row.instance_id,
                            "topology": row.topology,
                            "embedding_seed": str(row.embedding_seed),
                        }
                    )
                    not in existing_embedding_keys
                )

            if args.run_embedded_sa:
                for topology, best in best_embeddings.items():
                    selected_embeddings = [best]
                    if args.solve_embedding_policy == "all":
                        selected_embeddings = []
                        for row in emb_rows:
                            if row.topology == topology and row.embedding_found:
                                topo_nodes, topo_edges, topo_adj, topo_edge_set = topologies[topology]
                                stats = embed.source_graph_stats(build.qubo)
                                seed = (
                                    args.seed
                                    + 4_000_037 * task.target_seed
                                    + 17_171 * config.state_bits
                                    + 1_009 * task.message_bits
                                    + row.embedding_seed
                                )
                                embedding, metrics, _, _ = embed.find_best_embedding(
                                    stats["nodes"],
                                    stats["edges"],
                                    topo_nodes,
                                    topo_edges,
                                    topo_adj,
                                    topo_edge_set,
                                    repeats=1,
                                    timeout=args.embedding_timeout,
                                    seed=seed,
                                )
                                if embedding and metrics:
                                    selected_embeddings.append((row.embedding_seed, embedding, metrics))
                    _, _, topo_adj, _ = topologies[topology]
                    for emb_seed, embedding, _metrics in selected_embeddings:
                        for alpha in chain_strengths:
                            embedded_solver_key = solver_resume_key_from_parts(
                                instance=inst,
                                solver_kind="embedded_sa",
                                topology=topology,
                                embedding_seed=emb_seed,
                                chain_strength_multiplier=alpha,
                                reads=args.reads,
                                sweeps=args.sweeps,
                            )
                            if embedded_solver_key in existing_solver_keys:
                                continue
                            try:
                                solver_row, stored_samples = run_embedded_sa(
                                    build=build,
                                    embedding=embedding,
                                    target_adjacency=topo_adj,
                                    config=config,
                                    instance=inst,
                                    case_key=case_key,
                                    topology=topology,
                                    embedding_seed=emb_seed,
                                    chain_strength_multiplier=alpha,
                                    rounds=task.rounds,
                                    message_bits=task.message_bits,
                                    hash_bits=task.hash_bits,
                                    target_seed=task.target_seed,
                                    target_message=target_message,
                                    target_hash=target_hash,
                                    random_success_probability=random_probability,
                                    random_success_probability_ci95_low=random_probability_ci_low,
                                    random_success_probability_ci95_high=random_probability_ci_high,
                                    args=args,
                                )
                                result.solver_rows.append(solver_row)
                                result.sample_rows.extend(
                                    failure_rows_from_samples(
                                        stored_samples=stored_samples,
                                        build=build,
                                        instance=inst,
                                        config=config,
                                        case_key=case_key,
                                        solver_kind="embedded_sa",
                                        topology=topology,
                                        chain_strength_multiplier=alpha,
                                        problem_reference_scale=solver_row.problem_reference_scale,
                                        actual_chain_strength=solver_row.actual_chain_strength,
                                        sampler_seed=solver_row.sampler_seed,
                                        rounds=task.rounds,
                                        message_bits=task.message_bits,
                                        hash_bits=task.hash_bits,
                                        target_seed=task.target_seed,
                                        target_message=target_message,
                                        target_hash=target_hash,
                                        args=args,
                                        limit=sample_diagnostic_limit(args, stored_samples),
                                        mode=args.sample_diagnostics_mode,
                                    )
                                )
                                result.consistency_rows.extend(
                                    consistency_rows_from_samples(
                                        stored_samples=stored_samples,
                                        instance=inst,
                                        config=config,
                                        case_key=case_key,
                                        solver_kind="embedded_sa",
                                        topology=topology,
                                        embedding_seed=emb_seed,
                                        chain_strength_multiplier=alpha,
                                        sampler_seed=solver_row.sampler_seed,
                                        rounds=task.rounds,
                                        message_bits=task.message_bits,
                                        hash_bits=task.hash_bits,
                                        target_seed=task.target_seed,
                                        target_message=target_message,
                                        target_hash=target_hash,
                                    )
                                )
                                if (
                                    config.key == "554"
                                    and not solver_row.feasible_preimage_success_any
                                    and args.failure_sample_limit > 0
                                ):
                                    result.failure_rows.extend(
                                        failure_rows_from_samples(
                                            stored_samples=stored_samples,
                                            build=build,
                                            instance=inst,
                                            config=config,
                                            case_key=case_key,
                                            solver_kind="embedded_sa",
                                            topology=topology,
                                            chain_strength_multiplier=alpha,
                                            problem_reference_scale=solver_row.problem_reference_scale,
                                            actual_chain_strength=solver_row.actual_chain_strength,
                                            sampler_seed=solver_row.sampler_seed,
                                            rounds=task.rounds,
                                            message_bits=task.message_bits,
                                            hash_bits=task.hash_bits,
                                            target_seed=task.target_seed,
                                            target_message=target_message,
                                            target_hash=target_hash,
                                            args=args,
                                            limit=args.failure_sample_limit,
                                            mode="topk",
                                        )
                                    )
                            except Exception as exc:
                                result.errors.append(f"Embedded SA failed for {inst} {topology} alpha={alpha}: {exc}")

            result.completed_cases += 1
            result.progress_lines.append(
                f"{config.label} r={task.rounds} m={task.message_bits} h={task.hash_bits} "
                f"seed={task.target_seed} {CASE_LABELS[case_key]} built"
            )
        except Exception as exc:
            result.completed_cases += 1
            result.errors.append(f"Build/stage failed for {inst}: {exc}")
            result.progress_lines.append(
                f"{config.label} r={task.rounds} m={task.message_bits} h={task.hash_bits} "
                f"seed={task.target_seed} {CASE_LABELS[case_key]} failed"
            )

    if args.run_logical_metrics:
        try:
            for row in semantic_check_rows(
                config=config,
                rounds=task.rounds,
                message_bits=task.message_bits,
                hash_bits=task.hash_bits,
                target_seed=task.target_seed,
                target_message=target_message,
                target_hash=target_hash,
                exact_total=exact_total,
                exact_count=exact_count,
                exact_probability=exact_probability,
                exact_preimages=exact_preimages,
                builds=builds_for_semantic,
                args=args,
            ):
                semantic_key = (
                    row.run_config_hash,
                    row.model_key,
                    str(row.rounds),
                    str(row.message_bits),
                    str(row.hash_bits),
                    str(row.target_seed),
                    row.case_key,
                )
                if semantic_key not in existing_semantic_keys:
                    result.semantic_rows.append(row)
        except Exception as exc:
            result.errors.append(
                f"Semantic check failed for {config.key} r={task.rounds} "
                f"m={task.message_bits} h={task.hash_bits} seed={task.target_seed}: {exc}"
            )
    return result


def main() -> None:
    global RUN_CONFIG_HASH, GIT_COMMIT
    args = parse_args()
    apply_run_stage_defaults(args)
    RUN_CONFIG_HASH = run_config_hash(args)
    GIT_COMMIT = git_commit_hash()
    rounds_values = parse_int_values(args.rounds)
    target_seed_values = parse_int_values(args.target_seeds)
    chain_strengths = parse_float_values(args.chain_strengths)
    configs = model_configs_from_args(args)
    validate_args(args, configs)
    topologies = build_topologies(args) if args.run_embedding or args.run_embedded_sa else {}
    prefix = output_prefix(args)
    paths = {
        "semantic": prefix.with_name(prefix.name + "_semantic.csv"),
        "logical": prefix.with_name(prefix.name + "_logical_metrics.csv"),
        "embedding": prefix.with_name(prefix.name + "_embedding_metrics.csv"),
        "solver": prefix.with_name(prefix.name + "_solver_metrics.csv"),
        "sample": prefix.with_name(prefix.name + "_sample_diagnostics.csv"),
        "failure": prefix.with_name(prefix.name + "_failure_diagnostics.csv"),
        "consistency": prefix.with_name(prefix.name + "_metric_consistency_warnings.csv"),
        "aggregate": prefix.with_name(prefix.name + "_aggregate.csv"),
    }
    existing_rows: dict[str, list[dict[str, str]]] = {
        name: read_existing_csv_rows(path) if args.resume else []
        for name, path in paths.items()
    }
    existing_logical_keys = {
        logical_resume_key_from_row(row)
        for row in existing_rows["logical"]
    }
    existing_embedding_keys = {
        embedding_resume_key_from_row(row)
        for row in existing_rows["embedding"]
    }
    existing_solver_keys = {
        solver_resume_key_from_row(row)
        for row in existing_rows["solver"]
    }
    existing_semantic_keys = {
        (
            row.get("run_config_hash", ""),
            row.get("model_key", ""),
            row.get("rounds", ""),
            row.get("message_bits", ""),
            row.get("hash_bits", ""),
            row.get("target_seed", ""),
            row.get("case_key", ""),
        )
        for row in existing_rows["semantic"]
    }

    print("Hardware-aware toy Keccak QUBO benchmark")
    print(f"  models              : {', '.join(config.label for config in configs)}")
    print(f"  rounds              : {list(rounds_values)}")
    print(f"  target seeds        : {list(target_seed_values)}")
    print(f"  cases               : {', '.join(args.cases)}")
    print(f"  topologies          : {', '.join(topologies) if topologies else 'none'}")
    print(
        "  stages              : "
        f"logical_metrics={args.run_logical_metrics}, embedding={args.run_embedding}, "
        f"logical_sa={args.run_logical_sa}, embedded_sa={args.run_embedded_sa}"
    )
    print(f"  resume              : {args.resume}")
    print(f"  run config hash     : {RUN_CONFIG_HASH}")
    print(f"  git commit          : {GIT_COMMIT}")
    print(f"  embedding seeds     : {args.embedding_seeds}")
    print(f"  chain strengths     : {chain_strengths}")
    print(f"  reads/sweeps        : {args.reads}/{args.sweeps}")
    print()

    semantic_rows: list[SemanticRow] = []
    logical_rows: list[LogicalMetricRow] = []
    embedding_rows: list[EmbeddingMetricRow] = []
    solver_rows: list[SolverMetricRow] = []
    failure_rows: list[FailureDiagnosticRow] = []
    sample_rows: list[SampleDiagnosticRow] = []
    consistency_rows: list[ConsistencyViolationRow] = []

    total_instances = sum(
        len(config.message_bits_values) * len(config.hash_bits_values) * len(rounds_values) * len(target_seed_values) * len(args.cases)
        for config in configs
    )
    completed_instances = 0
    start_all = time.perf_counter()
    tasks = [
        InstanceTask(
            index=index,
            model_key=config.key,
            rounds=rounds,
            message_bits=message_bits,
            hash_bits=hash_bits,
            target_seed=target_seed,
        )
        for index, (config, rounds, message_bits, hash_bits, target_seed) in enumerate(
            (
                (config, rounds, message_bits, hash_bits, target_seed)
                for config in configs
                for rounds in rounds_values
                for message_bits in config.message_bits_values
                for hash_bits in config.hash_bits_values
                for target_seed in target_seed_values
            ),
            start=1,
        )
    ]
    jobs = resolve_jobs(args.jobs, len(tasks))
    print(f"  worker processes    : {jobs} ({'auto half-core' if args.jobs == 0 else 'manual'})")
    print()

    if jobs != 1:
        config_by_key = {config.key: config for config in configs}

        def merge_result(result: InstanceTaskResult) -> None:
            nonlocal completed_instances
            semantic_rows.extend(result.semantic_rows)
            logical_rows.extend(result.logical_rows)
            embedding_rows.extend(result.embedding_rows)
            solver_rows.extend(result.solver_rows)
            failure_rows.extend(result.failure_rows)
            sample_rows.extend(result.sample_rows)
            consistency_rows.extend(result.consistency_rows)
            for error in result.errors:
                print(error)
            for line in result.progress_lines:
                completed_instances += 1
                print(f"[{completed_instances:04d}/{total_instances:04d}] {line}")

        tolerate_process_pool_limit_probe_permission_error()
        with concurrent.futures.ProcessPoolExecutor(
            max_workers=jobs,
            initializer=initialize_parallel_worker,
            initargs=(
                vars(args),
                topologies,
                existing_logical_keys,
                existing_embedding_keys,
                existing_solver_keys,
                existing_semantic_keys,
                chain_strengths,
                RUN_CONFIG_HASH,
                GIT_COMMIT,
            ),
        ) as executor:
            future_to_task = {
                executor.submit(parallel_process_instance_task, task): task
                for task in tasks
            }
            pending_results: dict[int, InstanceTaskResult] = {}
            next_index = 1
            for future in concurrent.futures.as_completed(future_to_task):
                task = future_to_task[future]
                try:
                    result = future.result()
                except Exception as exc:
                    config = config_by_key[task.model_key]
                    result = InstanceTaskResult(
                        index=task.index,
                        model_label=config.label,
                        rounds=task.rounds,
                        message_bits=task.message_bits,
                        hash_bits=task.hash_bits,
                        target_seed=task.target_seed,
                        completed_cases=0,
                        progress_lines=[],
                        errors=[
                            f"Worker failed for {config.label} r={task.rounds} "
                            f"m={task.message_bits} h={task.hash_bits} seed={task.target_seed}: {exc}"
                        ],
                        semantic_rows=[],
                        logical_rows=[],
                        embedding_rows=[],
                        solver_rows=[],
                        failure_rows=[],
                        sample_rows=[],
                        consistency_rows=[],
                    )
                pending_results[result.index] = result
                while next_index in pending_results:
                    merge_result(pending_results.pop(next_index))
                    next_index += 1

        aggregate_rows = aggregate_solver_rows(
            solver_rows,
            embedding_rows=embedding_rows,
            bootstrap_reps=args.bootstrap_reps,
            seed=args.seed + 9_000_001,
        )

        write_csv(paths["semantic"], existing_rows["semantic"] + semantic_rows, list(SemanticRow.__dataclass_fields__))
        write_csv(paths["logical"], existing_rows["logical"] + logical_rows, list(LogicalMetricRow.__dataclass_fields__))
        write_csv(paths["embedding"], existing_rows["embedding"] + embedding_rows, list(EmbeddingMetricRow.__dataclass_fields__))
        write_csv(paths["solver"], existing_rows["solver"] + solver_rows, list(SolverMetricRow.__dataclass_fields__))
        write_csv(paths["sample"], existing_rows["sample"] + sample_rows, list(SampleDiagnosticRow.__dataclass_fields__))
        write_csv(paths["failure"], existing_rows["failure"] + failure_rows, list(FailureDiagnosticRow.__dataclass_fields__))
        write_csv(paths["consistency"], existing_rows["consistency"] + consistency_rows, list(ConsistencyViolationRow.__dataclass_fields__))
        write_csv(paths["aggregate"], existing_rows["aggregate"] + aggregate_rows, list(AggregateRow.__dataclass_fields__))
        plot_paths = plot_outputs(prefix=prefix, logical_rows=logical_rows, embedding_rows=embedding_rows, solver_rows=solver_rows)

        elapsed = time.perf_counter() - start_all
        print(f"\nCompleted in {elapsed:.1f}s")
        print("Data Saved:")
        for path in paths.values():
            print(f"  {path}")
        for path in plot_paths:
            print(f"  {path}")
        return

    build_cache: dict[tuple[Any, ...], BuildResult] = {}

    for config in configs:
        for rounds in rounds_values:
            for message_bits in config.message_bits_values:
                for hash_bits in config.hash_bits_values:
                    for target_seed in target_seed_values:
                        target_message, target_hash = make_target(
                            config,
                            target_seed,
                            hash_bits,
                            rounds,
                            args.seed,
                            args.target_case,
                        )
                        exact_total, exact_count, exact_probability, exact_preimages = exact_preimage_stats(
                            config=config,
                            message_bits=message_bits,
                            hash_bits=hash_bits,
                            rounds=rounds,
                            target_hash=target_hash,
                            target_case=args.target_case,
                            max_messages=args.exact_message_cap,
                        )
                        random_probability = exact_probability
                        random_probability_ci_low = exact_probability
                        random_probability_ci_high = exact_probability
                        if random_probability is None:
                            (
                                random_probability,
                                random_probability_ci_low,
                                random_probability_ci_high,
                            ) = random_sample_baseline_stats(
                                config=config,
                                message_bits=message_bits,
                                hash_bits=hash_bits,
                                rounds=rounds,
                                target_hash=target_hash,
                                target_case=args.target_case,
                                seed=args.seed + target_seed + message_bits + hash_bits,
                                reads=args.random_reads,
                            )

                        builds_for_semantic: dict[str, BuildResult] = {}
                        for case_key in args.cases:
                            inst = instance_id(
                                model_key=config.key,
                                rounds=rounds,
                                message_bits=message_bits,
                                hash_bits=hash_bits,
                                target_seed=target_seed,
                                case_key=case_key,
                            )
                            build_key = (
                                target_seed,
                                config.key,
                                rounds,
                                message_bits,
                                hash_bits,
                                bench.bits_to_str(target_hash),
                                case_key,
                                bool(args.normalize_coefficients),
                                args.and_penalty_weight,
                                args.chi_penalty_weight,
                                args.xor_penalty_weight,
                                bool(args.prune_final_nonhash),
                            )
                            build = build_cache.get(build_key)
                            if build is None:
                                build = build_annotated_qubo(
                                    config=config,
                                    case_key=case_key,
                                    target_hash=target_hash,
                                    message_bits=message_bits,
                                    hash_bits=hash_bits,
                                    rounds=rounds,
                                    args=args,
                                )
                                build_cache[build_key] = build
                            builds_for_semantic[case_key] = build
                            if args.run_logical_metrics and (RUN_CONFIG_HASH, inst) not in existing_logical_keys:
                                logical_rows.append(
                                    logical_metric_row(
                                        instance=inst,
                                        config=config,
                                        case_key=case_key,
                                        rounds=rounds,
                                        message_bits=message_bits,
                                        hash_bits=hash_bits,
                                        target_seed=target_seed,
                                        target_message=target_message,
                                        target_hash=target_hash,
                                        build=build,
                                    )
                                )
                            logical_solver_key = solver_resume_key_from_parts(
                                instance=inst,
                                solver_kind="logical_sa",
                                topology="logical",
                                embedding_seed=None,
                                chain_strength_multiplier=None,
                                reads=args.reads,
                                sweeps=args.sweeps,
                            )
                            if args.run_logical_sa and logical_solver_key not in existing_solver_keys:
                                try:
                                    solver_row, stored_samples = run_logical_sa(
                                        build=build,
                                        config=config,
                                        instance=inst,
                                        case_key=case_key,
                                        rounds=rounds,
                                        message_bits=message_bits,
                                        hash_bits=hash_bits,
                                        target_seed=target_seed,
                                        target_message=target_message,
                                        target_hash=target_hash,
                                        random_success_probability=random_probability,
                                        random_success_probability_ci95_low=random_probability_ci_low,
                                        random_success_probability_ci95_high=random_probability_ci_high,
                                        args=args,
                                    )
                                    solver_rows.append(solver_row)
                                    sample_rows.extend(
                                        failure_rows_from_samples(
                                            stored_samples=stored_samples,
                                            build=build,
                                            instance=inst,
                                            config=config,
                                            case_key=case_key,
                                            solver_kind="logical_sa",
                                            topology="logical",
                                            chain_strength_multiplier=None,
                                            problem_reference_scale=solver_row.problem_reference_scale,
                                            actual_chain_strength=None,
                                            sampler_seed=solver_row.sampler_seed,
                                            rounds=rounds,
                                            message_bits=message_bits,
                                            hash_bits=hash_bits,
                                            target_seed=target_seed,
                                            target_message=target_message,
                                            target_hash=target_hash,
                                            args=args,
                                            limit=sample_diagnostic_limit(args, stored_samples),
                                            mode=args.sample_diagnostics_mode,
                                        )
                                    )
                                    consistency_rows.extend(
                                        consistency_rows_from_samples(
                                            stored_samples=stored_samples,
                                            instance=inst,
                                            config=config,
                                            case_key=case_key,
                                            solver_kind="logical_sa",
                                            topology="logical",
                                            embedding_seed=None,
                                            chain_strength_multiplier=None,
                                            sampler_seed=solver_row.sampler_seed,
                                            rounds=rounds,
                                            message_bits=message_bits,
                                            hash_bits=hash_bits,
                                            target_seed=target_seed,
                                            target_message=target_message,
                                            target_hash=target_hash,
                                        )
                                    )
                                except Exception as exc:
                                    print(f"Logical SA failed for {inst}: {exc}")

                            emb_rows: list[EmbeddingMetricRow] = []
                            best_embeddings: dict[str, tuple[int, dict[str, list[Any]], dict[str, Any]]] = {}
                            if args.run_embedding:
                                emb_rows, best_embeddings = embedding_rows_for_instance(
                                    instance=inst,
                                    config=config,
                                    case_key=case_key,
                                    rounds=rounds,
                                    message_bits=message_bits,
                                    hash_bits=hash_bits,
                                    target_seed=target_seed,
                                    target_message=target_message,
                                    target_hash=target_hash,
                                    build=build,
                                    topologies=topologies,
                                    args=args,
                                )
                                embedding_rows.extend(
                                    row
                                    for row in emb_rows
                                    if embedding_resume_key_from_row(
                                        {
                                            "run_config_hash": row.run_config_hash,
                                            "instance_id": row.instance_id,
                                            "topology": row.topology,
                                            "embedding_seed": str(row.embedding_seed),
                                        }
                                    )
                                    not in existing_embedding_keys
                                )

                            if args.run_embedded_sa:
                                for topology, best in best_embeddings.items():
                                    selected_embeddings = [best]
                                    if args.solve_embedding_policy == "all":
                                        # Reuse the successful embeddings already measured for this topology.
                                        selected_embeddings = []
                                        for row in emb_rows:
                                            if row.topology == topology and row.embedding_found:
                                                # Recompute deterministic embedding for this seed for solver use.
                                                topo_nodes, topo_edges, topo_adj, topo_edge_set = topologies[topology]
                                                stats = embed.source_graph_stats(build.qubo)
                                                seed = (
                                                    args.seed
                                                    + 4_000_037 * target_seed
                                                    + 17_171 * config.state_bits
                                                    + 1_009 * message_bits
                                                    + row.embedding_seed
                                                )
                                                embedding, metrics, _, _ = embed.find_best_embedding(
                                                    stats["nodes"],
                                                    stats["edges"],
                                                    topo_nodes,
                                                    topo_edges,
                                                    topo_adj,
                                                    topo_edge_set,
                                                    repeats=1,
                                                    timeout=args.embedding_timeout,
                                                    seed=seed,
                                                )
                                                if embedding and metrics:
                                                    selected_embeddings.append((row.embedding_seed, embedding, metrics))
                                    topo_nodes, topo_edges, topo_adj, _ = topologies[topology]
                                    del topo_nodes, topo_edges
                                    for emb_seed, embedding, _metrics in selected_embeddings:
                                        for alpha in chain_strengths:
                                            embedded_solver_key = solver_resume_key_from_parts(
                                                instance=inst,
                                                solver_kind="embedded_sa",
                                                topology=topology,
                                                embedding_seed=emb_seed,
                                                chain_strength_multiplier=alpha,
                                                reads=args.reads,
                                                sweeps=args.sweeps,
                                            )
                                            if embedded_solver_key in existing_solver_keys:
                                                continue
                                            try:
                                                solver_row, stored_samples = run_embedded_sa(
                                                    build=build,
                                                    embedding=embedding,
                                                    target_adjacency=topo_adj,
                                                    config=config,
                                                    instance=inst,
                                                    case_key=case_key,
                                                    topology=topology,
                                                    embedding_seed=emb_seed,
                                                    chain_strength_multiplier=alpha,
                                                    rounds=rounds,
                                                    message_bits=message_bits,
                                                    hash_bits=hash_bits,
                                                    target_seed=target_seed,
                                                    target_message=target_message,
                                                    target_hash=target_hash,
                                                    random_success_probability=random_probability,
                                                    random_success_probability_ci95_low=random_probability_ci_low,
                                                    random_success_probability_ci95_high=random_probability_ci_high,
                                                    args=args,
                                                )
                                                solver_rows.append(solver_row)
                                                sample_rows.extend(
                                                    failure_rows_from_samples(
                                                        stored_samples=stored_samples,
                                                        build=build,
                                                        instance=inst,
                                                        config=config,
                                                        case_key=case_key,
                                                        solver_kind="embedded_sa",
                                                        topology=topology,
                                                        chain_strength_multiplier=alpha,
                                                        problem_reference_scale=solver_row.problem_reference_scale,
                                                        actual_chain_strength=solver_row.actual_chain_strength,
                                                        sampler_seed=solver_row.sampler_seed,
                                                        rounds=rounds,
                                                        message_bits=message_bits,
                                                        hash_bits=hash_bits,
                                                        target_seed=target_seed,
                                                        target_message=target_message,
                                                        target_hash=target_hash,
                                                        args=args,
                                                        limit=sample_diagnostic_limit(args, stored_samples),
                                                        mode=args.sample_diagnostics_mode,
                                                    )
                                                )
                                                consistency_rows.extend(
                                                    consistency_rows_from_samples(
                                                        stored_samples=stored_samples,
                                                        instance=inst,
                                                        config=config,
                                                        case_key=case_key,
                                                        solver_kind="embedded_sa",
                                                        topology=topology,
                                                        embedding_seed=emb_seed,
                                                        chain_strength_multiplier=alpha,
                                                        sampler_seed=solver_row.sampler_seed,
                                                        rounds=rounds,
                                                        message_bits=message_bits,
                                                        hash_bits=hash_bits,
                                                        target_seed=target_seed,
                                                        target_message=target_message,
                                                        target_hash=target_hash,
                                                    )
                                                )
                                                if (
                                                    config.key == "554"
                                                    and not solver_row.feasible_preimage_success_any
                                                    and args.failure_sample_limit > 0
                                                ):
                                                    failure_rows.extend(
                                                        failure_rows_from_samples(
                                                            stored_samples=stored_samples,
                                                            build=build,
                                                            instance=inst,
                                                            config=config,
                                                            case_key=case_key,
                                                            solver_kind="embedded_sa",
                                                            topology=topology,
                                                            chain_strength_multiplier=alpha,
                                                            problem_reference_scale=solver_row.problem_reference_scale,
                                                            actual_chain_strength=solver_row.actual_chain_strength,
                                                            sampler_seed=solver_row.sampler_seed,
                                                            rounds=rounds,
                                                            message_bits=message_bits,
                                                            hash_bits=hash_bits,
                                                            target_seed=target_seed,
                                                            target_message=target_message,
                                                            target_hash=target_hash,
                                                            args=args,
                                                            limit=args.failure_sample_limit,
                                                            mode="topk",
                                                        )
                                                    )
                                            except Exception as exc:
                                                print(f"Embedded SA failed for {inst} {topology} alpha={alpha}: {exc}")

                            completed_instances += 1
                            print(
                                f"[{completed_instances:04d}/{total_instances:04d}] "
                                f"{config.label} r={rounds} m={message_bits} h={hash_bits} "
                                f"seed={target_seed} {CASE_LABELS[case_key]} built"
                            )

                        if args.run_logical_metrics:
                            for row in semantic_check_rows(
                                config=config,
                                rounds=rounds,
                                message_bits=message_bits,
                                hash_bits=hash_bits,
                                target_seed=target_seed,
                                target_message=target_message,
                                target_hash=target_hash,
                                exact_total=exact_total,
                                exact_count=exact_count,
                                exact_probability=exact_probability,
                                exact_preimages=exact_preimages,
                                builds=builds_for_semantic,
                                args=args,
                            ):
                                semantic_key = (
                                    row.run_config_hash,
                                    row.model_key,
                                    str(row.rounds),
                                    str(row.message_bits),
                                    str(row.hash_bits),
                                    str(row.target_seed),
                                    row.case_key,
                                )
                                if semantic_key not in existing_semantic_keys:
                                    semantic_rows.append(row)

    aggregate_rows = aggregate_solver_rows(
        solver_rows,
        embedding_rows=embedding_rows,
        bootstrap_reps=args.bootstrap_reps,
        seed=args.seed + 9_000_001,
    )

    write_csv(paths["semantic"], existing_rows["semantic"] + semantic_rows, list(SemanticRow.__dataclass_fields__))
    write_csv(paths["logical"], existing_rows["logical"] + logical_rows, list(LogicalMetricRow.__dataclass_fields__))
    write_csv(paths["embedding"], existing_rows["embedding"] + embedding_rows, list(EmbeddingMetricRow.__dataclass_fields__))
    write_csv(paths["solver"], existing_rows["solver"] + solver_rows, list(SolverMetricRow.__dataclass_fields__))
    write_csv(paths["sample"], existing_rows["sample"] + sample_rows, list(SampleDiagnosticRow.__dataclass_fields__))
    write_csv(paths["failure"], existing_rows["failure"] + failure_rows, list(FailureDiagnosticRow.__dataclass_fields__))
    write_csv(paths["consistency"], existing_rows["consistency"] + consistency_rows, list(ConsistencyViolationRow.__dataclass_fields__))
    write_csv(paths["aggregate"], existing_rows["aggregate"] + aggregate_rows, list(AggregateRow.__dataclass_fields__))
    plot_paths = plot_outputs(prefix=prefix, logical_rows=logical_rows, embedding_rows=embedding_rows, solver_rows=solver_rows)

    elapsed = time.perf_counter() - start_all
    print(f"\nCompleted in {elapsed:.1f}s")
    print("Data Saved:")
    for path in paths.values():
        print(f"  {path}")
    for path in plot_paths:
        print(f"  {path}")


if __name__ == "__main__":
    main()
