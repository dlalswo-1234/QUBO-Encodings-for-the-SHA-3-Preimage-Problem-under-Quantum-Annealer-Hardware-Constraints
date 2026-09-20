#!/usr/bin/env python3
"""Compare decomposed and Morse-pattern theta formulations for Keccak QUBOs.

This file restores the one-off ``theta_pattern_compare.py`` experiment whose
source was lost while its CPython 3.12 bytecode remained in ``tmp/__pycache__``.
The recovered experiment had three theta formulations:

``decomposed``
    The existing builder.  It materializes the five-bit column parities C,
    forms D from two C bits, and finally forms every theta output from A and D.

``flat_delta``
    It eliminates C and directly constrains D to the parity of the two
    five-bit columns.  The inherited generic binary-carry XOR encoder is used.

``paper_flat_delta``
    It uses the same flattened D relation and the bounded/relaxed binary
    representation of the parity target described by Morse et al., Eqs.
    (13)-(15).  For fidelity to the recovered prototype, this builder overrides
    the generic XOR encoder globally.  With ``chi_opt`` this changes the
    multi-input XORs in theta while chi remains the direct truth-table penalty.

``pattern_flat_delta``
    It uses the same Morse parity pattern, but only inside theta.  This is the
    formulation intended for a controlled theta-by-chi factorial experiment;
    XOR constraints belonging to baseline chi or other layers remain unchanged.

The script can reproduce the original build-only comparison or fix a
deterministically generated target hash before collecting graph metrics.  It
does not perform minor embedding or sampling.
"""

from __future__ import annotations

import argparse
import csv
import importlib.util
import itertools
import json
import math
import os
import statistics
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any, Iterable


SCRIPT_DIR = Path(__file__).resolve().parent
RUNNER_PATH = Path(
    os.environ.get(
        "KECCAK_STATE_WIDTH_RUNNER",
        str(SCRIPT_DIR / "run_state_width_iota_embedding.py"),
    )
).expanduser().resolve()
THETA_FORMULATIONS = (
    "decomposed",
    "flat_delta",
    "pattern_flat_delta",
    "round_aware_compact_first",
    "paper_flat_delta",
)
DEFAULT_THETA_FORMULATIONS = (
    "decomposed",
    "flat_delta",
    "pattern_flat_delta",
)
CHI_FORMULATIONS = ("baseline", "chi_opt")

OUTPUT_FIELDS = [
    "theta_formulation",
    "chi_formulation",
    "state_width",
    "lane_width",
    "rounds",
    "round_schedule",
    "first_round_index",
    "rate_bits",
    "message_bits",
    "hash_bits",
    "target_fixed",
    "target_seed",
    "target_message",
    "target_hash",
    "logical_variables",
    "logical_couplers",
    "qubo_terms",
    "logical_density",
    "mean_degree",
    "degree_p90",
    "degree_p99",
    "max_degree",
    "coefficient_min_nonzero",
    "coefficient_max_abs",
    "coefficient_dynamic_range",
    "normalization_divisor",
    "and_variables",
    "chi_slack_variables",
    "xor_slack_variables",
    "iota_temp_variables",
    "linear_layer_variables_pre_fix",
    "linear_layer_couplers_pre_fix",
    "linear_layer_terms_pre_fix",
    "theta_xor_constraints",
    "theta_xor_shape",
    "build_seconds",
]


def load_runner() -> Any:
    """Load the sibling state-width runner and its legacy dependencies."""
    if not RUNNER_PATH.exists():
        raise FileNotFoundError(f"State-width runner not found: {RUNNER_PATH}")
    os.environ.setdefault("KECCAK_LEGACY_DIR", str(RUNNER_PATH.parent))
    module_name = "_theta_pattern_state_width_runner"
    spec = importlib.util.spec_from_file_location(module_name, RUNNER_PATH)
    if spec is None or spec.loader is None:
        raise ImportError(f"Could not load module from {RUNNER_PATH}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


runner = load_runner()


def relaxed_bounded_weights(max_value: int) -> list[int]:
    """Return Morse-style weights that cover exactly ``0..max_value``.

    The last (most significant) coefficient is relaxed so that the binary
    representation cannot exceed the required upper bound.  Duplicate weights
    are allowed and are expected for some bounds, for example ``[1, 2, 2]``
    for ``max_value == 5``.
    """
    if max_value <= 0:
        return []
    count = math.ceil(math.log2(max_value + 1))
    lower = [1 << index for index in range(max(0, count - 1))]
    return [*lower, max_value - sum(lower)]


def add_pattern_xor_zero_constraint(
    builder: Any,
    variables: Iterable[Any],
    *,
    constant: int = 0,
) -> None:
    """Add the recovered Morse-pattern parity penalty to ``builder``."""
    vars_clean, const = builder._xor_simplify(variables, constant)
    builder.constraints.append(
        {
            "type": "xor",
            "category": builder.qubo.current_category,
            "variables": vars_clean,
            "constant": const,
        }
    )
    n_vars = len(vars_clean)

    if n_vars == 0:
        if const:
            raise ValueError(
                "encountered impossible constant XOR constraint"
            )
        return
    if n_vars == 1:
        var = vars_clean[0]
        coefficient = (
            builder.xor_penalty_weight
            if const == 0
            else -builder.xor_penalty_weight
        )
        builder.qubo.add_qubo_term(var, var, coefficient)
        return
    if n_vars == 2 and const == 0:
        left, right = vars_clean
        builder.qubo.add_linear_square(
            [(left, 1), (right, -1)],
            weight=builder.xor_penalty_weight,
        )
        return
    if n_vars == 2 and const == 1:
        left, right = vars_clean
        builder.qubo.add_linear_square(
            [(left, 1), (right, 1)],
            constant=-1,
            weight=builder.xor_penalty_weight,
        )
        return

    # XOR(vars) XOR const == 0.  For even parity T = 2t.  For
    # odd parity T = 2t + 1, shifted here to sum(vars) - 1 - 2t.
    max_k = (n_vars + const) // 2
    offset = const
    represented_max = max_k
    if const == 1:
        offset -= 2
        represented_max -= 1

    slack_terms = [
        (builder.new_k_var(), -2 * weight)
        for weight in relaxed_bounded_weights(represented_max)
    ]
    builder.qubo.add_linear_square(
        [(var, 1) for var in vars_clean] + slack_terms,
        constant=offset,
        weight=builder.xor_penalty_weight,
    )


def flat_delta_builder(lane_width: int) -> type[Any]:
    """Create a builder that eliminates the intermediate column-parity C."""
    original = runner.builder_for_lane_width(lane_width)

    class FlatDeltaBuilder(original):
        def add_theta_xor_zero_constraint(
            self,
            variables: Iterable[Any],
            *,
            constant: int = 0,
        ) -> None:
            self.add_xor_zero_constraint(
                variables,
                constant=constant,
            )

        def add_theta(
            self,
            source_state: list[Any],
            round_index: int,
        ) -> list[str]:
            with self.qubo_category("linear_layer"):
                d = [
                    [
                        f"d{round_index}_{x}_{z}"
                        for z in range(self.W)
                    ]
                    for x in range(self.X_DIM)
                ]
                theta_state = [
                    self.state_var("t", round_index, index)
                    for index in range(self.STATE_SIZE)
                ]

                for x in range(self.X_DIM):
                    for z in range(self.W):
                        left_column = [
                            source_state[
                                self.idx(
                                    (x - 1) % self.X_DIM,
                                    y,
                                    z,
                                )
                            ]
                            for y in range(self.Y_DIM)
                        ]
                        right_column = [
                            source_state[
                                self.idx(
                                    (x + 1) % self.X_DIM,
                                    y,
                                    (z - 1) % self.W,
                                )
                            ]
                            for y in range(self.Y_DIM)
                        ]
                        self.add_theta_xor_zero_constraint(
                            [*left_column, *right_column, d[x][z]]
                        )

                for x in range(self.X_DIM):
                    for y in range(self.Y_DIM):
                        for z in range(self.W):
                            index = self.idx(x, y, z)
                            self.add_theta_xor_zero_constraint(
                                [
                                    source_state[index],
                                    d[x][z],
                                    theta_state[index],
                                ]
                            )

                return theta_state

    FlatDeltaBuilder.__name__ = f"FlatDelta5x5x{lane_width}"
    FlatDeltaBuilder.__qualname__ = FlatDeltaBuilder.__name__
    FlatDeltaBuilder.__module__ = __name__
    return FlatDeltaBuilder


def pattern_flat_delta_builder(lane_width: int) -> type[Any]:
    """Create a flat builder that applies the Morse pattern only in theta."""
    flat_builder = flat_delta_builder(lane_width)

    class PatternFlatDeltaBuilder(flat_builder):
        def add_theta_xor_zero_constraint(
            self,
            variables: Iterable[Any],
            *,
            constant: int = 0,
        ) -> None:
            add_pattern_xor_zero_constraint(
                self,
                variables,
                constant=constant,
            )

    PatternFlatDeltaBuilder.__name__ = (
        f"PatternFlatDelta5x5x{lane_width}"
    )
    PatternFlatDeltaBuilder.__qualname__ = (
        PatternFlatDeltaBuilder.__name__
    )
    PatternFlatDeltaBuilder.__module__ = __name__
    return PatternFlatDeltaBuilder


def round_aware_compact_first_builder(lane_width: int) -> type[Any]:
    """Use compact theta in the first instantiated round and conventional theta later."""
    compact_builder = pattern_flat_delta_builder(lane_width)
    conventional_builder = runner.builder_for_lane_width(lane_width)

    class RoundAwareCompactFirstBuilder(compact_builder):
        def add_theta(
            self,
            source_state: list[Any],
            round_index: int,
        ) -> list[str]:
            if round_index == 0:
                return super().add_theta(source_state, round_index)
            return conventional_builder.add_theta(
                self,
                source_state,
                round_index,
            )

    RoundAwareCompactFirstBuilder.__name__ = (
        f"RoundAwareCompactFirst5x5x{lane_width}"
    )
    RoundAwareCompactFirstBuilder.__qualname__ = (
        RoundAwareCompactFirstBuilder.__name__
    )
    RoundAwareCompactFirstBuilder.__module__ = __name__
    return RoundAwareCompactFirstBuilder


def paper_flat_delta_builder(lane_width: int) -> type[Any]:
    """Create the recovered flat-theta builder with Morse parity weights."""
    flat_builder = flat_delta_builder(lane_width)

    class PaperFlatDeltaBuilder(flat_builder):
        @staticmethod
        def _bounded_weights(max_value: int) -> list[int]:
            return relaxed_bounded_weights(max_value)

        def add_xor_zero_constraint(
            self,
            variables: Iterable[Any],
            *,
            constant: int = 0,
        ) -> None:
            add_pattern_xor_zero_constraint(
                self,
                variables,
                constant=constant,
            )

    PaperFlatDeltaBuilder.__name__ = (
        f"PaperFlatDelta5x5x{lane_width}"
    )
    PaperFlatDeltaBuilder.__qualname__ = PaperFlatDeltaBuilder.__name__
    PaperFlatDeltaBuilder.__module__ = __name__
    return PaperFlatDeltaBuilder


def builder_for_formulation(
    lane_width: int,
    theta_formulation: str,
) -> type[Any]:
    if theta_formulation == "decomposed":
        return runner.builder_for_lane_width(lane_width)
    if theta_formulation == "flat_delta":
        return flat_delta_builder(lane_width)
    if theta_formulation == "pattern_flat_delta":
        return pattern_flat_delta_builder(lane_width)
    if theta_formulation == "round_aware_compact_first":
        return round_aware_compact_first_builder(lane_width)
    if theta_formulation == "paper_flat_delta":
        return paper_flat_delta_builder(lane_width)
    raise ValueError(f"Unknown theta formulation: {theta_formulation}")


def parse_target_hash(
    target_hash: str | bytes | Iterable[int],
) -> list[int]:
    """Normalize a binary, hexadecimal, byte, or bit-iterable digest."""
    if isinstance(target_hash, bytes):
        if not target_hash:
            raise ValueError("target_hash bytes must be nonempty")
        return [
            (byte >> bit_index) & 1
            for byte in target_hash
            for bit_index in range(8)
        ]

    if isinstance(target_hash, str):
        compact = "".join(
            character
            for character in target_hash.strip()
            if character not in {" ", "_"}
        )
        if compact.startswith(("0x", "0X")):
            hexadecimal = compact[2:]
            if (
                not hexadecimal
                or len(hexadecimal) % 2
                or any(
                    character not in "0123456789abcdefABCDEF"
                    for character in hexadecimal
                )
            ):
                raise ValueError(
                    "hex target_hash must contain complete bytes"
                )
            raw = bytes.fromhex(hexadecimal)
            return [
                (byte >> bit_index) & 1
                for byte in raw
                for bit_index in range(8)
            ]
        if compact.startswith(("0b", "0B")):
            compact = compact[2:]
        if not compact or any(character not in "01" for character in compact):
            raise ValueError(
                "target_hash string must use binary digits or a 0x prefix"
            )
        return [int(character) for character in compact]

    bits = [int(bit) for bit in target_hash]
    if not bits or any(bit not in (0, 1) for bit in bits):
        raise ValueError(
            "target_hash must be a nonempty iterable of binary values"
        )
    return bits


def build_keccak_objective(
    *,
    state_shape: tuple[int, int, int],
    rate_bits: int,
    message_bits: int,
    target_hash: str | bytes | Iterable[int],
    rounds: int,
    theta_formulation: str = "decomposed",
    chi_formulation: str = "baseline",
    iota_enabled: bool = True,
    round_schedule: str = "last",
    first_round_index: int | None = None,
    and_penalty_weight: float = 6,
    chi_penalty_weight: float = 1,
    xor_penalty_weight: float = 1,
    normalize_coefficients: bool = False,
) -> dict[str, Any]:
    """Build a fixed-digest Keccak QUBO from its external parameters.

    A binary ``target_hash`` string is ordered as the Keccak output string:
    all bits of A[0,0,*], followed by A[1,0,*], and so on.  Bytes and
    ``0x``-prefixed hexadecimal strings use the conventional digest byte
    representation and are converted LSB-first within each byte.  The digest
    length determines the number of final chi/iota outputs emitted.
    Non-digest outputs of the last round are pruned.
    """
    x_dim, y_dim, lane_width = state_shape
    if (x_dim, y_dim) != (5, 5):
        raise ValueError(
            "Keccak state_shape must be (5, 5, lane_width)"
        )
    if lane_width not in {1, 2, 4, 8, 16, 32, 64}:
        raise ValueError(
            "Keccak lane width must be one of 1,2,4,8,16,32,64"
        )
    if theta_formulation not in THETA_FORMULATIONS:
        raise ValueError(
            f"Unknown theta formulation: {theta_formulation}"
        )
    if chi_formulation not in CHI_FORMULATIONS:
        raise ValueError(
            f"Unknown chi formulation: {chi_formulation}"
        )

    state_width = 25 * lane_width
    if not 1 <= rate_bits <= state_width:
        raise ValueError(
            f"rate_bits must be between 1 and {state_width}"
        )
    if message_bits < 0 or message_bits > rate_bits - 3:
        raise ValueError(
            "message_bits must leave three rate positions for padding"
        )
    digest = parse_target_hash(target_hash)
    if len(digest) > rate_bits:
        raise ValueError(
            "This single-squeeze builder requires target hash length "
            f"<= rate_bits ({len(digest)} > {rate_bits})"
        )

    builder_class = builder_for_formulation(
        lane_width,
        theta_formulation,
    )
    result = runner.build_fixed_hash_qubo(
        builder_class=builder_class,
        formulation=chi_formulation,
        target_hash=digest,
        message_bits=message_bits,
        hash_bits=len(digest),
        rounds=rounds,
        rate_bits=rate_bits,
        iota_enabled=iota_enabled,
        round_schedule=round_schedule,
        first_round_index=first_round_index,
        and_penalty_weight=and_penalty_weight,
        chi_penalty_weight=chi_penalty_weight,
        xor_penalty_weight=xor_penalty_weight,
        normalize_coefficients=normalize_coefficients,
        prune_final_nonhash=True,
    )
    result["state_shape"] = state_shape
    result["theta_formulation"] = theta_formulation
    result["chi_formulation"] = chi_formulation
    result["target_hash"] = digest
    result["hash_bits"] = len(digest)
    return result


def percentile(values: list[int], fraction: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    if len(ordered) == 1:
        return float(ordered[0])
    position = (len(ordered) - 1) * fraction
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return float(ordered[lower])
    weight = position - lower
    return ordered[lower] * (1 - weight) + ordered[upper] * weight


def graph_counts(qubo: dict[tuple[str, str], float]) -> tuple[int, int, int]:
    variables = {variable for pair in qubo for variable in pair}
    couplers = sum(left != right for left, right in qubo)
    return len(variables), couplers, len(qubo)


def category_counts(
    builder: Any,
    category: str,
) -> tuple[int, int, int]:
    terms = builder.qubo.category_coeffs.get(category, {})
    return graph_counts(terms)


def generate_target(
    *,
    builder_class: type[Any],
    target_seed: int,
    global_seed: int,
    message_bits: int,
    hash_bits: int,
    rounds: int,
    rate_bits: int,
    iota_enabled: bool,
    round_schedule: str,
    first_round_index: int | None,
) -> tuple[list[int], list[int]]:
    message = runner.target_message_for_seed(
        target_seed,
        global_seed=global_seed,
        message_bits=message_bits,
    )
    target_hash = runner.forward_hash_bits_iota(
        message,
        builder_class=builder_class,
        hash_bits=hash_bits,
        rounds=rounds,
        rate_bits=rate_bits,
        iota_enabled=iota_enabled,
        round_schedule=round_schedule,
        first_round_index=first_round_index,
    )
    return message, target_hash


def build_stats(
    builder_class: type[Any],
    *,
    theta_formulation: str,
    chi_formulation: str,
    message_bits: int,
    rounds: int,
    rate_bits: int,
    hash_bits: int,
    target_seed: int,
    global_seed: int,
    fix_target: bool,
    normalize_coefficients: bool,
    iota_enabled: bool,
    round_schedule: str,
    first_round_index: int | None,
    and_penalty_weight: float,
    chi_penalty_weight: float,
    xor_penalty_weight: float,
) -> dict[str, Any]:
    start = time.perf_counter()
    message, target_hash = generate_target(
        builder_class=builder_class,
        target_seed=target_seed,
        global_seed=global_seed,
        message_bits=message_bits,
        hash_bits=hash_bits,
        rounds=rounds,
        rate_bits=rate_bits,
        iota_enabled=iota_enabled,
        round_schedule=round_schedule,
        first_round_index=first_round_index,
    )
    builder = builder_class(
        case=chi_formulation,
        message_bits=message_bits,
        rounds=rounds,
        rate_bits=rate_bits,
        final_hash_bits=hash_bits,
        prune_final_nonhash=True,
        iota_enabled=iota_enabled,
        round_schedule=round_schedule,
        first_round_index=first_round_index,
        and_penalty_weight=and_penalty_weight,
        chi_penalty_weight=chi_penalty_weight,
        xor_penalty_weight=xor_penalty_weight,
    )
    qubo, metadata = builder.build()
    if fix_target:
        hash_nodes = list(metadata["hash_nodes"])[:hash_bits]
        if len(hash_nodes) != hash_bits:
            raise RuntimeError(
                f"Expected {hash_bits} hash nodes, found {len(hash_nodes)}"
            )
        qubo, offset = runner.bench.fix_variables(
            qubo,
            dict(zip(hash_nodes, target_hash)),
        )
    else:
        offset = 0.0

    normalization_divisor = 1.0
    if normalize_coefficients:
        qubo, offset, normalization_divisor = (
            runner.bench.normalize_qubo_coefficients(qubo, offset)
        )

    graph = runner.embed.source_graph_stats(qubo)
    degrees = [
        len(graph["adjacency"][node])
        for node in graph["nodes"]
    ]
    coefficients = [
        abs(float(value))
        for value in qubo.values()
        if value
    ]
    coefficient_min = min(coefficients, default=0.0)
    coefficient_max = max(coefficients, default=0.0)
    linear_variables, linear_couplers, linear_terms = category_counts(
        builder,
        "linear_layer",
    )
    theta_xors = [
        constraint
        for constraint in builder.constraints
        if constraint["type"] == "xor"
        and constraint["category"] == "linear_layer"
    ]
    theta_shape = Counter(
        (
            len(constraint["variables"]),
            int(constraint["constant"]),
        )
        for constraint in theta_xors
    )

    return {
        "theta_formulation": theta_formulation,
        "chi_formulation": chi_formulation,
        "state_width": builder.STATE_SIZE,
        "lane_width": builder.W,
        "rounds": rounds,
        "round_schedule": round_schedule,
        "first_round_index": metadata["first_round_index"],
        "rate_bits": rate_bits,
        "message_bits": message_bits,
        "hash_bits": hash_bits,
        "target_fixed": fix_target,
        "target_seed": target_seed,
        "target_message": runner.bits_to_str(message),
        "target_hash": runner.bits_to_str(target_hash),
        "logical_variables": graph["logical_variables"],
        "logical_couplers": graph["logical_couplers"],
        "qubo_terms": graph["qubo_terms"],
        "logical_density": graph["source_edge_density"],
        "mean_degree": (
            statistics.mean(degrees)
            if degrees
            else 0.0
        ),
        "degree_p90": percentile(degrees, 0.90),
        "degree_p99": percentile(degrees, 0.99),
        "max_degree": max(degrees, default=0),
        "coefficient_min_nonzero": coefficient_min,
        "coefficient_max_abs": coefficient_max,
        "coefficient_dynamic_range": (
            coefficient_max / coefficient_min
            if coefficient_min > 0
            else math.inf
        ),
        "normalization_divisor": normalization_divisor,
        "and_variables": int(metadata["and_variables_created"]),
        "chi_slack_variables": int(
            metadata["chi_slack_variables_created"]
        ),
        "xor_slack_variables": int(metadata["k_variables_created"]),
        "iota_temp_variables": int(
            metadata["iota_temp_variables_created"]
        ),
        "linear_layer_variables_pre_fix": linear_variables,
        "linear_layer_couplers_pre_fix": linear_couplers,
        "linear_layer_terms_pre_fix": linear_terms,
        "theta_xor_constraints": len(theta_xors),
        "theta_xor_shape": json.dumps(
            {
                f"n{arity}_c{constant}": count
                for (arity, constant), count in sorted(theta_shape.items())
            },
            sort_keys=True,
        ),
        "build_seconds": time.perf_counter() - start,
    }


def qubo_energy(
    qubo: dict[tuple[str, str], float],
    sample: dict[str, int],
) -> float:
    return sum(
        coefficient * sample[left] * sample[right]
        for (left, right), coefficient in qubo.items()
    )


def verify_relaxed_weights() -> None:
    for max_value in range(1, 65):
        weights = relaxed_bounded_weights(max_value)
        represented = {
            sum(bit * weight for bit, weight in zip(bits, weights))
            for bits in itertools.product((0, 1), repeat=len(weights))
        }
        expected = set(range(max_value + 1))
        if represented != expected:
            raise AssertionError(
                f"weights for {max_value} represent {represented}, "
                f"expected {expected}"
            )


def verify_pattern_parity() -> None:
    builder_class = paper_flat_delta_builder(2)
    for arity in range(3, 12):
        for constant in (0, 1):
            builder = builder_class(
                case="chi_opt",
                message_bits=1,
                rounds=1,
                rate_bits=40,
                final_hash_bits=1,
                prune_final_nonhash=True,
                iota_enabled=True,
                round_schedule="first",
                and_penalty_weight=6,
                chi_penalty_weight=1,
                xor_penalty_weight=1,
            )
            primary = [f"x_{index}" for index in range(arity)]
            builder.add_xor_zero_constraint(
                primary,
                constant=constant,
            )
            qubo = dict(builder.qubo.coeffs)
            slack = sorted(
                variable
                for pair in qubo
                for variable in pair
                if variable.startswith("k_")
            )
            slack = list(dict.fromkeys(slack))
            valid_energies: list[float] = []
            invalid_energies: list[float] = []

            for primary_bits in itertools.product(
                (0, 1),
                repeat=arity,
            ):
                minimum = math.inf
                for slack_bits in itertools.product(
                    (0, 1),
                    repeat=len(slack),
                ):
                    sample = dict(zip(primary, primary_bits))
                    sample.update(zip(slack, slack_bits))
                    minimum = min(minimum, qubo_energy(qubo, sample))
                is_valid = (sum(primary_bits) + constant) % 2 == 0
                (
                    valid_energies
                    if is_valid
                    else invalid_energies
                ).append(minimum)

            if len(set(valid_energies)) != 1:
                raise AssertionError(
                    f"valid minima differ for n={arity}, c={constant}"
                )
            if min(invalid_energies) <= valid_energies[0]:
                raise AssertionError(
                    f"no parity gap for n={arity}, c={constant}"
                )


def verify_standard_boundary_metrics() -> None:
    expected = {
        "decomposed": (253, 537),
        "flat_delta": (241, 649),
        "pattern_flat_delta": (235, 619),
        "paper_flat_delta": (235, 619),
    }
    for theta_formulation, expected_counts in expected.items():
        builder_class = builder_for_formulation(
            4,
            theta_formulation,
        )
        row = build_stats(
            builder_class,
            theta_formulation=theta_formulation,
            chi_formulation="chi_opt",
            message_bits=32,
            rounds=1,
            rate_bits=40,
            hash_bits=8,
            target_seed=0,
            global_seed=20260719,
            fix_target=False,
            normalize_coefficients=False,
            iota_enabled=True,
            round_schedule="first",
            first_round_index=None,
            and_penalty_weight=6,
            chi_penalty_weight=1,
            xor_penalty_weight=1,
        )
        actual = (
            row["logical_variables"],
            row["logical_couplers"],
        )
        if actual != expected_counts:
            raise AssertionError(
                f"{theta_formulation}: got {actual}, "
                f"expected {expected_counts}"
            )


def verify_objective_interface() -> None:
    if parse_target_hash("0x80") != [0, 0, 0, 0, 0, 0, 0, 1]:
        raise AssertionError("Hex digest byte order is incorrect")
    target = "10100101"
    result = build_keccak_objective(
        state_shape=(5, 5, 2),
        rate_bits=34,
        message_bits=8,
        target_hash=target,
        rounds=1,
        theta_formulation="pattern_flat_delta",
        chi_formulation="chi_opt",
        round_schedule="last",
    )
    metadata = result["metadata"]
    if metadata["state_bit_order"] != runner.STATE_BIT_ORDER:
        raise AssertionError("Objective does not use Keccak bit ordering")
    if metadata["final_chi_constraints_emitted"] != len(target):
        raise AssertionError("Final non-hash chi outputs were not pruned")
    if len(result["fixed_values"]) != len(target):
        raise AssertionError("Target hash was not fixed completely")
    if result["target_hash"] != [int(bit) for bit in target]:
        raise AssertionError("Target hash parsing changed its bit order")


def run_self_test() -> None:
    verify_relaxed_weights()
    verify_pattern_parity()
    verify_standard_boundary_metrics()
    verify_objective_interface()
    print(
        "Self-test passed: bounded weights, exhaustive parity semantics, "
        "standard-order metrics, and the fixed-digest objective interface."
    )


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    with temporary.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=OUTPUT_FIELDS)
        writer.writeheader()
        for row in rows:
            writer.writerow(
                {
                    field: row.get(field, "")
                    for field in OUTPUT_FIELDS
                }
            )
    os.replace(temporary, path)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Build decomposed, flat-delta, and Morse-pattern flat-delta "
            "theta formulations for Keccak QUBOs."
        )
    )
    parser.add_argument("--lane-widths", default="2,4,8")
    parser.add_argument("--rounds", default="1")
    parser.add_argument(
        "--theta-formulations",
        nargs="+",
        choices=list(THETA_FORMULATIONS),
        default=list(DEFAULT_THETA_FORMULATIONS),
    )
    parser.add_argument(
        "--chi-formulations",
        nargs="+",
        choices=list(CHI_FORMULATIONS),
        default=["chi_opt"],
    )
    parser.add_argument("--message-bits", type=int, default=32)
    parser.add_argument("--rate-bits", type=int, default=40)
    parser.add_argument("--hash-bits", type=int, default=8)
    parser.add_argument("--target-seed", type=int, default=0)
    parser.add_argument("--seed", type=int, default=20260719)
    parser.add_argument("--fix-target", action="store_true")
    parser.add_argument(
        "--round-schedule",
        choices=["first", "last", "custom"],
        default="first",
    )
    parser.add_argument("--first-round-index", type=int, default=None)
    parser.add_argument(
        "--iota",
        dest="iota",
        action="store_true",
        default=True,
    )
    parser.add_argument("--no-iota", dest="iota", action="store_false")
    parser.add_argument("--and-penalty-weight", type=float, default=6)
    parser.add_argument("--chi-penalty-weight", type=float, default=1)
    parser.add_argument("--xor-penalty-weight", type=float, default=1)
    parser.add_argument(
        "--normalize-coefficients",
        action="store_true",
    )
    parser.add_argument("--output-csv", type=Path)
    parser.add_argument("--self-test", action="store_true")
    return parser.parse_args()


def validate_args(args: argparse.Namespace) -> tuple[tuple[int, ...], tuple[int, ...]]:
    lane_widths = runner.parse_int_values(args.lane_widths)
    rounds = runner.parse_int_values(args.rounds)
    if args.message_bits < 0:
        raise ValueError("--message-bits must be nonnegative")
    if args.hash_bits < 1:
        raise ValueError("--hash-bits must be positive")
    if args.rate_bits < args.message_bits + 3:
        raise ValueError(
            "--rate-bits must leave three positions for the inherited padding"
        )
    if args.round_schedule == "custom" and args.first_round_index is None:
        raise ValueError(
            "--first-round-index is required with --round-schedule custom"
        )
    for lane_width in lane_widths:
        state_width = 25 * lane_width
        if args.rate_bits > state_width:
            raise ValueError(
                f"rate {args.rate_bits} exceeds state width {state_width}"
            )
        if args.hash_bits > state_width:
            raise ValueError(
                f"hash length {args.hash_bits} exceeds state width "
                f"{state_width}"
            )
        for round_count in rounds:
            runner.selected_round_indices(
                lane_width,
                round_count,
                args.round_schedule,
                args.first_round_index,
            )
    return lane_widths, rounds


def main() -> None:
    args = parse_args()
    if args.self_test:
        run_self_test()
        return
    lane_widths, round_counts = validate_args(args)
    rows: list[dict[str, Any]] = []

    for lane_width in lane_widths:
        for rounds in round_counts:
            for theta_formulation in args.theta_formulations:
                builder_class = builder_for_formulation(
                    lane_width,
                    theta_formulation,
                )
                for chi_formulation in args.chi_formulations:
                    row = build_stats(
                        builder_class,
                        theta_formulation=theta_formulation,
                        chi_formulation=chi_formulation,
                        message_bits=args.message_bits,
                        rounds=rounds,
                        rate_bits=args.rate_bits,
                        hash_bits=args.hash_bits,
                        target_seed=args.target_seed,
                        global_seed=args.seed,
                        fix_target=args.fix_target,
                        normalize_coefficients=args.normalize_coefficients,
                        iota_enabled=args.iota,
                        round_schedule=args.round_schedule,
                        first_round_index=args.first_round_index,
                        and_penalty_weight=args.and_penalty_weight,
                        chi_penalty_weight=args.chi_penalty_weight,
                        xor_penalty_weight=args.xor_penalty_weight,
                    )
                    rows.append(row)
                    print(json.dumps(row, sort_keys=True))

    if args.output_csv is not None:
        write_csv(args.output_csv.resolve(), rows)
        print(f"Wrote {len(rows)} rows to {args.output_csv.resolve()}")


if __name__ == "__main__":
    main()
