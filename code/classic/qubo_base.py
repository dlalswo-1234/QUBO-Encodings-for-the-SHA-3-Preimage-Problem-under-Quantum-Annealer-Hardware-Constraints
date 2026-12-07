#!/usr/bin/env python3
"""
Length-sweep Neal SA preimage benchmark for a toy Keccak-like 3 x 3 x 2 state.

Heavy Overnight Setting with Multiprocessing:
  state:                3 x 3 x 2 = 18 bits
  rate:                 14 bits
  rounds:               2
  target message bits:  4 (Reduced for higher success probability)
  hash bits:            4 (Reduced)
  search message bits:  4 to 11 (Sweep range)
  trials:               10
  reads:                10000
  sweeps:               200000
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import random
import statistics
import time
import concurrent.futures  
import multiprocessing  
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable

import neal

Var = str
StateBit = str | int | None
Pair = tuple[Var, Var]
Term = tuple[Var, int]

CASE_LABELS = {
    "baseline": "Baseline",
    "sbox": "S-box",
    "cube_like": "Cube-like",
    "chi_opt": "Optimized chi",
}
DEFAULT_CASES = ["baseline", "chi_opt"]
SCRIPT_DIR = Path(__file__).resolve().parent

class SparseQUBO:
    def __init__(
        self,
        and_penalty_weight: float = 6,
        chi_penalty_weight: float = 1,
    ) -> None:
        self.and_penalty_weight = and_penalty_weight
        self.chi_penalty_weight = chi_penalty_weight
        self.coeffs: dict[Pair, float] = {}

    @staticmethod
    def _pair(left: Var, right: Var) -> Pair:
        return (left, right) if left <= right else (right, left)

    def add_qubo_term(self, left: Var, right: Var, coeff: float) -> None:
        if coeff == 0:
            return
        key = self._pair(left, right)
        new_value = self.coeffs.get(key, 0) + coeff
        if new_value:
            self.coeffs[key] = new_value
        else:
            self.coeffs.pop(key, None)

    def add_linear_square(
        self,
        terms: Iterable[Term],
        *,
        constant: int = 0,
        weight: int = 1,
    ) -> None:
        linear: dict[Var, int] = {}
        for var, coeff in terms:
            if coeff:
                linear[var] = linear.get(var, 0) + coeff

        items = [(var, coeff) for var, coeff in linear.items() if coeff]
        for var, coeff in items:
            self.add_qubo_term(
                var,
                var,
                weight * (coeff * coeff + 2 * constant * coeff),
            )
        for i, (left, left_coeff) in enumerate(items):
            for right, right_coeff in items[i + 1 :]:
                self.add_qubo_term(
                    left,
                    right,
                    weight * 2 * left_coeff * right_coeff,
                )

    def add_and_constraint(self, left: Var, right: Var, product: Var) -> None:
        weight = self.and_penalty_weight
        self.add_qubo_term(left, right, weight)
        self.add_qubo_term(product, left, -2 * weight)
        self.add_qubo_term(product, right, -2 * weight)
        self.add_qubo_term(product, product, 3 * weight)

    def add_optimized_chi_constraint(
        self,
        a: Var,
        b: Var,
        c: Var,
        y: Var,
        slack: Var,
    ) -> None:
        weight = self.chi_penalty_weight
        linear_terms = {a: 1, c: 1, y: 1, slack: 8}
        quadratic_terms = {
            (a, b): 2,
            (a, c): -2,
            (a, y): 2,
            (a, slack): -6,
            (b, c): -1,
            (b, y): 2,
            (b, slack): -4,
            (c, y): -2,
            (c, slack): 4,
            (y, slack): -6,
        }
        for var, coeff in linear_terms.items():
            self.add_qubo_term(var, var, weight * coeff)
        for (left, right), coeff in quadratic_terms.items():
            self.add_qubo_term(left, right, weight * coeff)


class Toy332QUBOBuilder:
    X_DIM = 3
    Y_DIM = 3
    W = 2
    STATE_SIZE = X_DIM * Y_DIM * W

    RHO_OFFSETS = [
        [0, 36, 3],
        [1, 44, 10],
        [62, 6, 43],
    ]

    def __init__(
        self,
        *,
        case: str,
        message_bits: int = 4,
        rounds: int = 2,
        rate_bits: int = 14,
        and_penalty_weight: int = 6,
        chi_penalty_weight: float = 1,
        xor_penalty_weight: int = 1,
        final_hash_bits: int | None = None,
        prune_final_nonhash: bool = True,
    ) -> None:
        if case not in CASE_LABELS:
            raise ValueError(f"unknown case: {case}")
        if not 1 <= rate_bits <= self.STATE_SIZE:
            raise ValueError(f"rate_bits must be between 1 and {self.STATE_SIZE}")
        if message_bits > rate_bits - 3:
            raise ValueError("SHA3 single-block padding needs positions m, m+1, and m+2 inside the rate block")

        self.case = case
        self.message_bits = message_bits
        self.rounds = rounds
        self.rate_bits = rate_bits
        self.final_hash_bits = final_hash_bits
        self.prune_final_nonhash = prune_final_nonhash
        self.xor_penalty_weight = xor_penalty_weight
        self.qubo = SparseQUBO(
            and_penalty_weight=and_penalty_weight,
            chi_penalty_weight=chi_penalty_weight,
        )
        self.and_counter = 0
        self.chi_slack_counter = 0
        self.k_counter = 0
        self.final_state: list[Var] = []

    @classmethod
    def idx(cls, x: int, y: int, z: int) -> int:
        return x + cls.X_DIM * y + cls.X_DIM * cls.Y_DIM * z

    @staticmethod
    def message_var(index: int) -> Var:
        return f"m_{index}"

    @staticmethod
    def state_var(prefix: str, round_index: int, index: int) -> Var:
        return f"{prefix}{round_index}_{index}"

    def new_and_var(self) -> Var:
        var = f"and_{self.and_counter}"
        self.and_counter += 1
        return var

    def new_chi_slack_var(self) -> Var:
        var = f"s_chi_{self.chi_slack_counter}"
        self.chi_slack_counter += 1
        return var

    def new_k_var(self) -> Var:
        var = f"k_{self.k_counter}"
        self.k_counter += 1
        return var

    def cube_like_state_aliases(self, state: list[StateBit]) -> list[StateBit]:
        if self.case != "cube_like":
            return state

        aliased = list(state)
        for z in range(self.W):
            source = self.idx(0, 1, z)
            target = self.idx(0, 2, z)
            aliased[target] = aliased[source]
        return aliased

    def initial_state(self) -> list[StateBit]:
        state: list[StateBit] = [None] * self.STATE_SIZE
        for i in range(self.message_bits):
            state[i] = self.message_var(i)

        start = self.message_bits
        state[start] = None
        state[start + 1] = 1
        state[start + 2] = 1
        state[self.rate_bits - 1] = 1
        return self.cube_like_state_aliases(state)

    def output_state(self, round_index: int) -> list[Var]:
        state = [
            self.state_var("s", round_index + 1, i)
            for i in range(self.STATE_SIZE)
        ]
        return [var for var in self.cube_like_state_aliases(state) if var is not None]

    @staticmethod
    def _xor_simplify(
        variables: Iterable[StateBit],
        constant: int = 0,
    ) -> tuple[list[Var], int]:
        parity: dict[Var, int] = {}
        const = constant & 1
        for var in variables:
            if var is None:
                continue
            if isinstance(var, int):
                const ^= var & 1
                continue
            parity[var] = parity.get(var, 0) ^ 1
        simplified = sorted(var for var, odd in parity.items() if odd)
        return simplified, const

    @staticmethod
    def _slack_weights(max_value: int) -> list[int]:
        weights: list[int] = []
        value = 1
        while sum(weights) < max_value:
            weights.append(value)
            value *= 2
        return weights

    def add_xor_zero_constraint(
        self,
        variables: Iterable[StateBit],
        *,
        constant: int = 0,
    ) -> None:
        vars_clean, const = self._xor_simplify(variables, constant)
        n_vars = len(vars_clean)

        if n_vars == 0:
            if const:
                raise ValueError("encountered impossible constant XOR constraint")
            return
        if n_vars == 1:
            var = vars_clean[0]
            self.qubo.add_qubo_term(var, var, self.xor_penalty_weight if const == 0 else -self.xor_penalty_weight)
            return
        if n_vars == 2 and const == 0:
            left, right = vars_clean
            self.qubo.add_linear_square(
                [(left, 1), (right, -1)],
                weight=self.xor_penalty_weight,
            )
            return
        if n_vars == 2 and const == 1:
            left, right = vars_clean
            self.qubo.add_linear_square(
                [(left, 1), (right, 1)],
                constant=-1,
                weight=self.xor_penalty_weight,
            )
            return

        max_k = (n_vars + const) // 2
        slack_terms = [
            (self.new_k_var(), -2 * weight)
            for weight in self._slack_weights(max_k)
        ]
        self.qubo.add_linear_square(
            [(var, 1) for var in vars_clean] + slack_terms,
            constant=const,
            weight=self.xor_penalty_weight,
        )

    def add_theta(self, source_state: list[StateBit], round_index: int) -> list[Var]:
        c = [
            [f"c{round_index}_{x}_{z}" for z in range(self.W)]
            for x in range(self.X_DIM)
        ]
        d = [
            [f"d{round_index}_{x}_{z}" for z in range(self.W)]
            for x in range(self.X_DIM)
        ]
        theta_state = [
            self.state_var("t", round_index, i)
            for i in range(self.STATE_SIZE)
        ]

        for x in range(self.X_DIM):
            for z in range(self.W):
                column_bits = [
                    source_state[self.idx(x, y, z)]
                    for y in range(self.Y_DIM)
                ]
                self.add_xor_zero_constraint([*column_bits, c[x][z]])

        for x in range(self.X_DIM):
            for z in range(self.W):
                self.add_xor_zero_constraint(
                    [
                        c[(x - 1) % self.X_DIM][z],
                        c[(x + 1) % self.X_DIM][(z - 1) % self.W],
                        d[x][z],
                    ]
                )

        for x in range(self.X_DIM):
            for y in range(self.Y_DIM):
                for z in range(self.W):
                    i = self.idx(x, y, z)
                    self.add_xor_zero_constraint([source_state[i], d[x][z], theta_state[i]])

        return theta_state

    def apply_rho_pi(self, theta_state: list[Var]) -> list[Var]:
        routed: list[Var | None] = [None] * self.STATE_SIZE
        for x in range(self.X_DIM):
            for y in range(self.Y_DIM):
                offset = self.RHO_OFFSETS[x][y] % self.W
                dest_x = y
                dest_y = (2 * x + 3 * y) % self.Y_DIM
                for z in range(self.W):
                    dest_z = (z + offset) % self.W
                    routed[self.idx(dest_x, dest_y, dest_z)] = theta_state[self.idx(x, y, z)]
        if any(var is None for var in routed):
            raise AssertionError("rho/pi routing left unset positions")
        return [var for var in routed if var is not None]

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

        if b1 == b2:
            self.add_xor_zero_constraint([out, b0])
            return
        if self.case == "chi_opt":
            slack = self.new_chi_slack_var()
            self.qubo.add_optimized_chi_constraint(b0, b1, b2, out, slack)
            return

        product = self.new_and_var()
        self.qubo.add_and_constraint(b1, b2, product)
        self.add_xor_zero_constraint([out, b0, b2, product])

    def add_chi(self, chi_input: list[Var], output_state: list[Var]) -> None:
        self.add_chi_for_indices(
            chi_input,
            output_state,
            range(self.STATE_SIZE),
        )

    def add_chi_for_indices(
        self,
        chi_input: list[Var],
        output_state: list[Var],
        output_indices: Iterable[int],
    ) -> None:
        for index in output_indices:
            z = index // (self.X_DIM * self.Y_DIM)
            remainder = index % (self.X_DIM * self.Y_DIM)
            y = remainder // self.X_DIM
            x = remainder % self.X_DIM
            self.add_chi_bit(chi_input, output_state, x, y, z)

    def final_round_output_indices(self) -> range:
        if not self.prune_final_nonhash or self.final_hash_bits is None:
            return range(self.STATE_SIZE)
        return range(self.final_hash_bits)

    def build(self) -> tuple[dict[Pair, int], dict[str, object]]:
        state: list[StateBit] = self.initial_state()
        for round_index in range(self.rounds):
            theta_state = self.add_theta(state, round_index)
            chi_input = self.apply_rho_pi(theta_state)
            next_state = self.output_state(round_index)
            if round_index == self.rounds - 1:
                self.add_chi_for_indices(
                    chi_input,
                    next_state,
                    self.final_round_output_indices(),
                )
            else:
                self.add_chi(chi_input, next_state)
            state = next_state

        self.final_state = [var for var in state if isinstance(var, str)]
        metadata: dict[str, object] = {
            "case": CASE_LABELS[self.case],
            "case_key": self.case,
            "message_bits": self.message_bits,
            "hash_nodes": self.final_state,
            "rounds": self.rounds,
            "rate_bits": self.rate_bits,
            "state_bits": self.STATE_SIZE,
            "and_penalty_weight": self.qubo.and_penalty_weight,
            "chi_penalty_weight": self.qubo.chi_penalty_weight,
            "xor_penalty_weight": self.xor_penalty_weight,
            "and_variables_created": self.and_counter,
            "chi_slack_variables_created": self.chi_slack_counter,
            "k_variables_created": self.k_counter,
            "prune_final_nonhash": self.prune_final_nonhash,
            "final_chi_constraints_emitted": len(list(self.final_round_output_indices())),
        }
        return dict(self.qubo.coeffs), metadata


def apply_cube_like_alias_to_bits(state: list[int]) -> list[int]:
    out = list(state)
    for z in range(Toy332QUBOBuilder.W):
        source = Toy332QUBOBuilder.idx(0, 1, z)
        target = Toy332QUBOBuilder.idx(0, 2, z)
        out[target] = out[source]
    return out


def forward_hash_bits(
    message: list[int],
    *,
    case: str = "baseline",
    hash_bits: int = 4,
    rounds: int = 2,
    rate_bits: int = 14,
) -> list[int]:
    if len(message) > rate_bits - 3:
        raise ValueError("SHA3 single-block padding needs positions m, m+1, and m+2 inside the rate block")

    x_dim = Toy332QUBOBuilder.X_DIM
    y_dim = Toy332QUBOBuilder.Y_DIM
    w = Toy332QUBOBuilder.W
    state_size = Toy332QUBOBuilder.STATE_SIZE
    idx = Toy332QUBOBuilder.idx

    state = [0] * state_size
    for i, bit in enumerate(message):
        state[i] = bit & 1
    state[len(message)] = 0
    state[len(message) + 1] = 1
    state[len(message) + 2] = 1
    state[rate_bits - 1] = 1

    if case == "cube_like":
        state = apply_cube_like_alias_to_bits(state)

    for _ in range(rounds):
        c = [[0] * w for _ in range(x_dim)]
        for x in range(x_dim):
            for z in range(w):
                value = 0
                for y in range(y_dim):
                    value ^= state[idx(x, y, z)]
                c[x][z] = value

        d = [[0] * w for _ in range(x_dim)]
        for x in range(x_dim):
            for z in range(w):
                d[x][z] = c[(x - 1) % x_dim][z] ^ c[(x + 1) % x_dim][(z - 1) % w]

        theta = [0] * state_size
        for x in range(x_dim):
            for y in range(y_dim):
                for z in range(w):
                    theta[idx(x, y, z)] = state[idx(x, y, z)] ^ d[x][z]

        routed = [0] * state_size
        for x in range(x_dim):
            for y in range(y_dim):
                offset = Toy332QUBOBuilder.RHO_OFFSETS[x][y] % w
                dest_x = y
                dest_y = (2 * x + 3 * y) % y_dim
                for z in range(w):
                    dest_z = (z + offset) % w
                    routed[idx(dest_x, dest_y, dest_z)] = theta[idx(x, y, z)]

        chi = [0] * state_size
        for x in range(x_dim):
            for y in range(y_dim):
                for z in range(w):
                    chi[idx(x, y, z)] = (
                        routed[idx(x, y, z)]
                        ^ ((routed[idx((x + 1) % x_dim, y, z)] ^ 1) & routed[idx((x + 2) % x_dim, y, z)])
                    )

        state = apply_cube_like_alias_to_bits(chi) if case == "cube_like" else chi

    return state[:hash_bits]


def qubo_active_variables(qubo: dict[Pair, int]) -> set[Var]:
    variables: set[Var] = set()
    for left, right in qubo:
        variables.add(left)
        variables.add(right)
    return variables


def add_qubo_term(qubo: dict[Pair, float], left: Var, right: Var, bias: float) -> None:
    if bias == 0:
        return
    key = (left, right) if left <= right else (right, left)
    new_value = qubo.get(key, 0.0) + bias
    if new_value:
        qubo[key] = new_value
    else:
        qubo.pop(key, None)


def fix_variables(
    qubo: dict[Pair, int],
    fixed_values: dict[Var, int],
) -> tuple[dict[Pair, float], float]:
    reduced: dict[Pair, float] = {}
    offset = 0.0
    for (left, right), bias in qubo.items():
        left_fixed = left in fixed_values
        right_fixed = right in fixed_values

        if left_fixed and right_fixed:
            offset += bias * fixed_values[left] * fixed_values[right]
        elif left_fixed:
            add_qubo_term(reduced, right, right, bias * fixed_values[left])
        elif right_fixed:
            add_qubo_term(reduced, left, left, bias * fixed_values[right])
        else:
            add_qubo_term(reduced, left, right, float(bias))
    return reduced, offset


def max_abs_qubo_coefficient(qubo: dict[Pair, float]) -> float:
    return max((abs(bias) for bias in qubo.values()), default=0.0)


def normalize_qubo_coefficients(
    qubo: dict[Pair, float],
    offset: float,
) -> tuple[dict[Pair, float], float, float]:
    divisor = max_abs_qubo_coefficient(qubo)
    if divisor == 0:
        return dict(qubo), offset, 1.0
    normalized = {pair: bias / divisor for pair, bias in qubo.items()}
    return normalized, offset / divisor, divisor


def build_hash_fixed_qubo(
    case: str,
    target_hash: list[int],
    *,
    message_bits: int,
    hash_bits: int,
    rounds: int,
    rate_bits: int,
    and_penalty_weight: int,
    chi_penalty_weight: float,
    xor_penalty_weight: int,
    prune_final_nonhash: bool,
    normalize_coefficients: bool,
) -> tuple[dict[Pair, float], dict[str, object]]:
    builder = Toy332QUBOBuilder(
        case=case,
        message_bits=message_bits,
        rounds=rounds,
        rate_bits=rate_bits,
        and_penalty_weight=and_penalty_weight,
        chi_penalty_weight=chi_penalty_weight,
        xor_penalty_weight=xor_penalty_weight,
        final_hash_bits=hash_bits,
        prune_final_nonhash=prune_final_nonhash,
    )
    qubo, metadata = builder.build()
    hash_nodes = metadata["hash_nodes"][:hash_bits]

    fixed: dict[Var, int] = {}
    for node, bit in zip(hash_nodes, target_hash):
        if node in fixed and fixed[node] != bit:
            raise ValueError(f"conflicting fixed hash bit for node {node}")
        fixed[node] = bit

    reduced, offset = fix_variables(qubo, fixed)
    max_abs_before_normalization = max_abs_qubo_coefficient(reduced)
    coeff_normalization_divisor = 1.0
    if normalize_coefficients:
        reduced, offset, coeff_normalization_divisor = normalize_qubo_coefficients(
            reduced,
            offset,
        )
    max_abs_after_normalization = max_abs_qubo_coefficient(reduced)

    metadata = dict(metadata)
    metadata.update(
        {
            "hash_bits": hash_bits,
            "target_hash": bits_to_str(target_hash),
            "fixed_hash_nodes": len(fixed),
            "fixed_offset": offset,
            "coefficients_normalized": normalize_coefficients,
            "coeff_normalization_divisor": coeff_normalization_divisor,
            "max_abs_coefficient_before_normalization": max_abs_before_normalization,
            "max_abs_coefficient_after_normalization": max_abs_after_normalization,
            "original_variables": len(qubo_active_variables(qubo)),
            "reduced_variables": len(qubo_active_variables(reduced)),
            "original_terms": len(qubo),
            "reduced_terms": len(reduced),
        }
    )
    return reduced, metadata


def sample_with_neal(
    qubo: dict[Pair, float],
    *,
    reads: int,
    sweeps: int,
    seed: int,
    beta_start: float | None,
    beta_end: float | None,
) -> tuple[dict[str, int], float]:
    sampler = neal.SimulatedAnnealingSampler()
    kwargs: dict[str, object] = {
        "num_reads": reads,
        "num_sweeps": sweeps,
        "seed": seed,
    }
    if beta_start is not None and beta_end is not None:
        kwargs["beta_range"] = [beta_start, beta_end]
    sampleset = sampler.sample_qubo(qubo, **kwargs)
    best = sampleset.first
    return dict(best.sample), float(best.energy)


@dataclass(frozen=True)
class BenchmarkRow:
    trial: int
    target_message_bits: int
    search_message_bits: int
    case_key: str
    case: str
    target_case: str
    target_message: str
    target_hash: str
    candidate_message: str
    candidate_hash: str
    preimage_success: bool
    exact_target_message_match: bool
    reduced_energy: float
    total_energy_with_offset: float
    original_variables: int
    reduced_variables: int
    original_terms: int
    reduced_terms: int
    fixed_hash_nodes: int
    prune_final_nonhash: bool
    final_chi_constraints_emitted: int
    coefficients_normalized: bool
    coeff_normalization_divisor: float
    max_abs_coefficient_before_normalization: float
    max_abs_coefficient_after_normalization: float
    elapsed_seconds: float
    reads: int
    sweeps: int
    sample_seed: int

@dataclass(frozen=True)
class SummaryRow:
    search_message_bits: int
    case_key: str
    case: str
    trials: int
    success_rate: float
    exact_match_rate: float
    mean_total_energy: float
    min_total_energy: float
    mean_reduced_variables: float
    mean_reduced_terms: float
    mean_reduced_density: float
    mean_elapsed_seconds: float


def bits_to_str(bits: Iterable[int]) -> str:
    return "".join(str(int(bit)) for bit in bits)


def make_sample_seed(base_seed: int, trial: int, message_bits: int, case_index: int) -> int:
    return base_seed + 100_003 * trial + 1_009 * message_bits + 97 * case_index


def qubo_density(variable_count: int, term_count: int) -> float:
    possible_terms = variable_count * (variable_count + 1) / 2
    if possible_terms == 0:
        return 0.0
    return term_count / possible_terms


def run_one(
    *,
    trial: int,
    case_key: str,
    case_index: int,
    search_message_bits: int,
    target_message: list[int],
    target_hash: list[int],
    args: argparse.Namespace,
) -> BenchmarkRow:
    sample_seed = make_sample_seed(args.seed, trial, search_message_bits, case_index)
    start = time.perf_counter()

    qubo, metadata = build_hash_fixed_qubo(
        case_key,
        target_hash,
        message_bits=search_message_bits,
        hash_bits=args.hash_bits,
        rounds=args.rounds,
        rate_bits=args.rate_bits,
        and_penalty_weight=args.and_penalty_weight,
        chi_penalty_weight=args.chi_penalty_weight,
        xor_penalty_weight=args.xor_penalty_weight,
        prune_final_nonhash=args.prune_final_nonhash,
        normalize_coefficients=args.normalize_coefficients,
    )
    sample, reduced_energy = sample_with_neal(
        qubo,
        reads=args.reads,
        sweeps=args.sweeps,
        seed=sample_seed,
        beta_start=args.beta_start,
        beta_end=args.beta_end,
    )
    elapsed = time.perf_counter() - start

    candidate = [int(sample.get(f"m_{i}", 0)) for i in range(search_message_bits)]
    candidate_hash = forward_hash_bits(
        candidate,
        case=args.target_case,
        hash_bits=args.hash_bits,
        rounds=args.rounds,
        rate_bits=args.rate_bits,
    )
    exact_match = (
        search_message_bits == len(target_message)
        and candidate == target_message
    )

    return BenchmarkRow(
        trial=trial,
        target_message_bits=len(target_message),
        search_message_bits=search_message_bits,
        case_key=case_key,
        case=str(metadata["case"]),
        target_case=args.target_case,
        target_message=bits_to_str(target_message),
        target_hash=bits_to_str(target_hash),
        candidate_message=bits_to_str(candidate),
        candidate_hash=bits_to_str(candidate_hash),
        preimage_success=candidate_hash == target_hash,
        exact_target_message_match=exact_match,
        reduced_energy=reduced_energy,
        total_energy_with_offset=reduced_energy + float(metadata["fixed_offset"]),
        original_variables=int(metadata["original_variables"]),
        reduced_variables=int(metadata["reduced_variables"]),
        original_terms=int(metadata["original_terms"]),
        reduced_terms=int(metadata["reduced_terms"]),
        fixed_hash_nodes=int(metadata["fixed_hash_nodes"]),
        prune_final_nonhash=bool(metadata["prune_final_nonhash"]),
        final_chi_constraints_emitted=int(metadata["final_chi_constraints_emitted"]),
        coefficients_normalized=bool(metadata["coefficients_normalized"]),
        coeff_normalization_divisor=float(metadata["coeff_normalization_divisor"]),
        max_abs_coefficient_before_normalization=float(metadata["max_abs_coefficient_before_normalization"]),
        max_abs_coefficient_after_normalization=float(metadata["max_abs_coefficient_after_normalization"]),
        elapsed_seconds=elapsed,
        reads=args.reads,
        sweeps=args.sweeps,
        sample_seed=sample_seed,
    )


def summarize(rows: list[BenchmarkRow]) -> list[SummaryRow]:
    groups: dict[tuple[int, str], list[BenchmarkRow]] = {}
    for row in rows:
        groups.setdefault((row.search_message_bits, row.case_key), []).append(row)

    summary: list[SummaryRow] = []
    for (message_bits, case_key), group in sorted(groups.items()):
        summary.append(
            SummaryRow(
                search_message_bits=message_bits,
                case_key=case_key,
                case=group[0].case,
                trials=len(group),
                success_rate=statistics.mean(1.0 if row.preimage_success else 0.0 for row in group),
                exact_match_rate=statistics.mean(1.0 if row.exact_target_message_match else 0.0 for row in group),
                mean_total_energy=statistics.mean(row.total_energy_with_offset for row in group),
                min_total_energy=min(row.total_energy_with_offset for row in group),
                mean_reduced_variables=statistics.mean(row.reduced_variables for row in group),
                mean_reduced_terms=statistics.mean(row.reduced_terms for row in group),
                mean_reduced_density=statistics.mean(
                    qubo_density(row.reduced_variables, row.reduced_terms)
                    for row in group
                ),
                mean_elapsed_seconds=statistics.mean(row.elapsed_seconds for row in group),
            )
        )
    return summary


def write_csv(path: Path, rows: list[object], fieldnames: list[str]) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(asdict(row))


def plot_summary(summary: list[SummaryRow], out_prefix: Path, title: str, subtitle: str) -> list[Path]:
    if not summary:
        return []

    os.environ.setdefault("MPLCONFIGDIR", str(out_prefix.parent / ".matplotlib-cache"))
    try:
        import matplotlib.pyplot as plt
    except Exception as exc:
        print(f"Skipping plot because matplotlib could not be imported: {exc}")
        return []

    by_case: dict[str, list[SummaryRow]] = {}
    for row in summary:
        by_case.setdefault(row.case_key, []).append(row)

    styles = {
        "baseline": {"marker": "o", "color": "#2563eb"},
        "chi_opt": {"marker": "D", "color": "#d97706"},
    }
    panels = [
        ("Preimage success rate", "success_rate", "Rate"),
        ("Reduced variables", "mean_reduced_variables", "Count"),
        ("QUBO density", "mean_reduced_density", "Density"),
    ]

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.8), dpi=160)
    fig.suptitle(title, fontsize=16, fontweight="bold")

    for ax, (panel_title, attr, ylabel) in zip(axes, panels):
        for case_key, case_rows in by_case.items():
            case_rows = sorted(case_rows, key=lambda row: row.search_message_bits)
            style = styles.get(case_key, {"marker": "o"})
            ax.plot(
                [row.search_message_bits for row in case_rows],
                [getattr(row, attr) for row in case_rows],
                label=case_rows[0].case,
                linewidth=2,
                markersize=5,
                **style,
            )
        ax.set_title(panel_title)
        ax.set_xlabel("Search message bits")
        ax.set_ylabel(ylabel)
        ax.grid(True, alpha=0.3)
        ax.legend()

    fig.text(0.5, 0.02, subtitle, ha="center", fontsize=10)
    fig.tight_layout(rect=[0, 0.04, 1, 0.94])

    png_path = out_prefix.with_suffix(".png")
    svg_path = out_prefix.with_suffix(".svg")
    fig.savefig(png_path)
    fig.savefig(svg_path)
    plt.close(fig)
    return [png_path, svg_path]


def output_prefix(args: argparse.Namespace) -> Path:
    out_dir = Path(args.out_dir).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    if args.out_prefix:
        return out_dir / args.out_prefix
    stem = (
        f"toy332_rate{args.rate_bits}_len{args.message_start}_{args.message_end}"
        f"_targetm{args.target_message_bits}_hash{args.hash_bits}"
        f"_trials{args.trials}_reads{args.reads}_sweeps{args.sweeps}"
    )
    if not args.prune_final_nonhash:
        stem += "_fullfinal"
    if args.normalize_coefficients:
        stem += "_normcoeff"
    if "chi_opt" in args.cases:
        stem += f"_chipen{args.chi_penalty_weight:g}"
    return out_dir / stem


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--rate-bits", type=int, default=14)
    parser.add_argument("--rounds", type=int, default=2)
    parser.add_argument("--target-message-bits", type=int, default=4)
    parser.add_argument("--hash-bits", type=int, default=4)
    parser.add_argument("--message-start", type=int, default=4)
    parser.add_argument(
        "--message-end",
        type=int,
        default=None,
        help="default: rate_bits - 3",
    )
    parser.add_argument("--message-step", type=int, default=1)
    parser.add_argument("--trials", type=int, default=10)
    parser.add_argument("--reads", type=int, default=10000)
    parser.add_argument("--sweeps", type=int, default=200000)
    parser.add_argument("--seed", type=int, default=20260710)
    parser.add_argument("--and-penalty-weight", type=int, default=6)
    parser.add_argument(
        "--chi-penalty-weight",
        type=float,
        default=1,
        help="weight for the compact truth-table chi constraint; default leaves chi-opt unscaled",
    )
    parser.add_argument("--xor-penalty-weight", type=int, default=1)
    parser.add_argument(
        "--normalize-coefficients",
        action="store_true",
        help="divide each reduced QUBO and its offset by max abs coefficient so all coefficient magnitudes are <= 1",
    )
    parser.add_argument("--beta-start", type=float, default=None)
    parser.add_argument("--beta-end", type=float, default=None)
    parser.add_argument(
        "--cases",
        nargs="+",
        default=DEFAULT_CASES,
        choices=DEFAULT_CASES,
    )
    parser.add_argument(
        "--target-case",
        default="baseline",
        choices=DEFAULT_CASES,
        help="forward model used to generate and verify the target hash",
    )
    parser.add_argument(
        "--no-prune-final-nonhash",
        dest="prune_final_nonhash",
        action="store_false",
        help="keep all final-round output constraints instead of pruning non-hash outputs",
    )
    parser.add_argument(
        "--out-dir",
        default=str(SCRIPT_DIR.parents[1] / "data" / "classic" / "raw" / "new_runs" / "qubo_base"),
        help="directory for CSV/JSON/plot outputs",
    )
    parser.add_argument(
        "--out-prefix",
        default=None,
        help="optional output filename prefix without extension",
    )
    parser.set_defaults(prune_final_nonhash=True)
    return parser.parse_args()


def validate_args(args: argparse.Namespace) -> None:
    if args.rate_bits < 1 or args.rate_bits > Toy332QUBOBuilder.STATE_SIZE:
        raise ValueError(f"rate_bits must be between 1 and {Toy332QUBOBuilder.STATE_SIZE} for the 3x3x2 state")

    max_message_bits = args.rate_bits - 3
    if args.message_end is None:
        args.message_end = max_message_bits

    if args.target_message_bits > max_message_bits:
        raise ValueError("target-message-bits is too large for SHA3 single-block padding")
    if args.message_start < 1 or args.message_end < args.message_start:
        raise ValueError("invalid message length sweep range")
    if args.message_step < 1:
        raise ValueError("message-step must be positive")
    if args.message_end > max_message_bits:
        raise ValueError(
            f"message-end={args.message_end} is too large; with rate={args.rate_bits}, "
            f"single-block padding allows at most {max_message_bits} message bits"
        )
    if args.hash_bits < 1 or args.hash_bits > Toy332QUBOBuilder.STATE_SIZE:
        raise ValueError(f"hash_bits must be between 1 and {Toy332QUBOBuilder.STATE_SIZE}")
    if args.trials < 1:
        raise ValueError("trials must be positive")
    if args.reads < 1 or args.sweeps < 1:
        raise ValueError("reads and sweeps must be positive")
    if args.and_penalty_weight <= 0 or args.chi_penalty_weight <= 0 or args.xor_penalty_weight <= 0:
        raise ValueError("penalty weights must be positive")


def main() -> None:
    args = parse_args()
    validate_args(args)

    prefix = output_prefix(args)
    rng = random.Random(args.seed)
    message_lengths = list(range(args.message_start, args.message_end + 1, args.message_step))
    
    max_workers = max(1, multiprocessing.cpu_count() // 2)

    print("Toy 3x3x2 rate=14 Heavy Overnight SA Benchmark")
    print(f"  CPU Cores           : {max_workers} (Multiprocessing Enabled)")
    print(f"  target message bits : {args.target_message_bits}")
    print(f"  target hash bits    : {args.hash_bits}")
    print(f"  search message bits : {message_lengths[0]}..{message_lengths[-1]}")
    print(f"  cases               : {', '.join(args.cases)}")
    print(f"  and/chi/xor weights : {args.and_penalty_weight}/{args.chi_penalty_weight:g}/{args.xor_penalty_weight}")
    print(f"  trials              : {args.trials}")
    print(f"  reads/sweeps        : {args.reads}/{args.sweeps}")
    print(f"  normalize coeffs    : {args.normalize_coefficients}")
    print(f"  (Note: Output prints dynamically as cores finish their tasks)\n")

    tasks = []
    for trial in range(1, args.trials + 1):
        target_message = [rng.randrange(2) for _ in range(args.target_message_bits)]
        target_hash = forward_hash_bits(
            target_message,
            case=args.target_case,
            hash_bits=args.hash_bits,
            rounds=args.rounds,
            rate_bits=args.rate_bits,
        )
        for search_message_bits in message_lengths:
            for case_index, case_key in enumerate(args.cases):
                tasks.append(
                    dict(
                        trial=trial,
                        case_key=case_key,
                        case_index=case_index,
                        search_message_bits=search_message_bits,
                        target_message=target_message,
                        target_hash=target_hash,
                        args=args,
                    )
                )

    rows: list[BenchmarkRow] = []
    total_tasks = len(tasks)
    completed_tasks = 0

    start_time = time.time()
    with concurrent.futures.ProcessPoolExecutor(max_workers=max_workers) as executor:
        futures = {executor.submit(run_one, **kwargs): kwargs for kwargs in tasks}

        for future in concurrent.futures.as_completed(futures):
            row = future.result()
            rows.append(row)
            completed_tasks += 1
            
            status = "OK" if row.preimage_success else "MISS"
            print(f"[{completed_tasks:03d}/{total_tasks:03d}] Trial {row.trial:02d} | m={row.search_message_bits:2d} | {CASE_LABELS[row.case_key][:8]:<8} | {status} (E={row.total_energy_with_offset:6.1f}, {row.elapsed_seconds:5.1f}s)")

    total_time = time.time() - start_time
    print(f"\n-> All {total_tasks} tasks completed in {total_time:.1f} seconds.\n")

    summary = summarize(rows)
    rows_csv = prefix.with_suffix(".csv")
    summary_csv = prefix.with_name(prefix.name + "_summary").with_suffix(".csv")
    json_path = prefix.with_suffix(".json")

    write_csv(rows_csv, rows, list(BenchmarkRow.__dataclass_fields__))
    write_csv(summary_csv, summary, list(SummaryRow.__dataclass_fields__))

    payload = {
        "config": {
            "state": "3x3x2",
            "state_bits": Toy332QUBOBuilder.STATE_SIZE,
            "rate_bits": args.rate_bits,
            "rounds": args.rounds,
            "target_message_bits": args.target_message_bits,
            "hash_bits": args.hash_bits,
            "message_lengths": message_lengths,
            "trials": args.trials,
            "cases": args.cases,
            "target_case": args.target_case,
            "reads": args.reads,
            "sweeps": args.sweeps,
            "seed": args.seed,
            "and_penalty_weight": args.and_penalty_weight,
            "chi_penalty_weight": args.chi_penalty_weight,
            "xor_penalty_weight": args.xor_penalty_weight,
            "normalize_coefficients": args.normalize_coefficients,
            "beta_start": args.beta_start,
            "beta_end": args.beta_end,
            "prune_final_nonhash": args.prune_final_nonhash,
            "max_message_bits_for_single_block_padding": args.rate_bits - 3,
        },
        "summary": [asdict(row) for row in summary],
        "rows": [asdict(row) for row in rows],
    }
    with json_path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2)

    subtitle_text = f"Toy Keccak-like 3x3x2, rate={args.rate_bits}, rounds={args.rounds}, {args.hash_bits}-bit target hash from random {args.target_message_bits}-bit messages."
    plot_paths = plot_summary(
        summary,
        prefix,
        f"Toy 3x3x2 Neal SA preimage benchmark: rate={args.rate_bits}",
        subtitle_text
    )

    print("Data Saved:")
    print(f"  {rows_csv}")
    print(f"  {summary_csv}")
    print(f"  {json_path}")
    for path in plot_paths:
        print(f"  {path}")


if __name__ == "__main__":
    main()
