#!/usr/bin/env python3
"""Reusable minor-embedding utilities and diagnostics for Keccak QUBOs.

The standalone command-line experiment in this module originated with the
3 x 3 x 2 toy Keccak model. The main experiment also imports its generic
logical-graph, target-topology, minor-embedding, and embedding-metric helpers
for the 5 x 5 x w models.
"""

from __future__ import annotations

import argparse
import csv
import inspect
import importlib.util
import json
import math
import random
import statistics
import sys
import time
import types
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Iterable


SCRIPT_DIR = Path(__file__).resolve().parent
BASE_SCRIPT = SCRIPT_DIR / "qubo_base.py"


def load_benchmark_module():
    """Load the existing builder even in environments where neal is absent."""
    if "neal" not in sys.modules:
        try:
            import neal  # noqa: F401
        except ModuleNotFoundError:
            missing_neal = types.ModuleType("neal")

            class MissingNealSampler:
                def __init__(self, *args: object, **kwargs: object) -> None:
                    raise ModuleNotFoundError(
                        "The 'neal' package is required only for SA sampling. "
                        "This embedding script can build QUBOs without it."
                    )

            missing_neal.SimulatedAnnealingSampler = MissingNealSampler
            sys.modules["neal"] = missing_neal

    spec = importlib.util.spec_from_file_location("_keccak_qubo_base", BASE_SCRIPT)
    if spec is None or spec.loader is None:
        raise ImportError(f"Could not load {BASE_SCRIPT}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


bench = load_benchmark_module()

Var = str
Pair = tuple[Var, Var]


@dataclass(frozen=True)
class EmbeddingRow:
    trial: int
    target_message_bits: int
    search_message_bits: int
    case_key: str
    case: str
    target_case: str
    target_message: str
    target_hash: str
    target_graph: str
    embedding_found: bool
    embedding_attempts: int
    embedding_seconds: float
    logical_variables: int
    logical_couplers: int
    qubo_terms: int
    qubo_density: float
    source_edge_density: float
    source_max_degree: int
    source_mean_degree: float
    target_nodes: int
    target_edges: int
    physical_qubits: int | None
    chain_count: int | None
    chain_length_min: int | None
    chain_length_mean: float | None
    chain_length_median: float | None
    chain_length_p90: float | None
    chain_length_p95: float | None
    chain_length_max: int | None
    chain_length_stdev: float | None
    nontrivial_chain_fraction: float | None
    embedding_expansion: float | None
    internal_chain_edges: int | None
    inter_chain_couplers_min: int | None
    inter_chain_couplers_mean: float | None
    inter_chain_couplers_max: int | None
    inter_chain_couplers_zero: int | None
    coefficients_normalized: bool
    coeff_normalization_divisor: float
    max_abs_coefficient_before_normalization: float
    max_abs_coefficient_after_normalization: float
    qpu_sampled: bool
    qpu_num_reads: int | None
    chain_break_fraction_mean: float | None
    chain_break_fraction_max: float | None
    chain_break_fraction_zero_rate: float | None
    qpu_best_energy: float | None
    error: str


@dataclass(frozen=True)
class EmbeddingSummaryRow:
    search_message_bits: int
    case_key: str
    case: str
    rows: int
    embedding_success_rate: float
    mean_logical_variables: float | None
    mean_logical_couplers: float | None
    mean_physical_qubits: float | None
    mean_chain_length: float | None
    mean_chain_length_max: float | None
    mean_embedding_expansion: float | None
    mean_inter_chain_couplers_min: float | None
    mean_chain_break_fraction: float | None


def require_module(module_name: str, install_hint: str):
    try:
        return __import__(module_name)
    except ModuleNotFoundError as exc:
        raise SystemExit(
            f"Missing Python package '{module_name}'.\n"
            f"Install the D-Wave Ocean packages first, for example:\n"
            f"  {install_hint}"
        ) from exc


def edge_key(left: Any, right: Any) -> frozenset[Any]:
    return frozenset((left, right))


def adjacency_from_edges(nodes: Iterable[Any], edges: Iterable[tuple[Any, Any]]) -> dict[Any, set[Any]]:
    adjacency = {node: set() for node in nodes}
    for left, right in edges:
        if left == right:
            continue
        adjacency.setdefault(left, set()).add(right)
        adjacency.setdefault(right, set()).add(left)
    return adjacency


def qubo_variables(qubo: dict[Pair, float]) -> set[Var]:
    variables: set[Var] = set()
    for left, right in qubo:
        variables.add(left)
        variables.add(right)
    return variables


def qubo_couplers(qubo: dict[Pair, float]) -> list[Pair]:
    return [(left, right) for left, right in qubo if left != right]


def qubo_density(variable_count: int, term_count: int) -> float:
    possible_terms = variable_count * (variable_count + 1) / 2
    return 0.0 if possible_terms == 0 else term_count / possible_terms


def edge_density(variable_count: int, edge_count: int) -> float:
    possible_edges = variable_count * (variable_count - 1) / 2
    return 0.0 if possible_edges == 0 else edge_count / possible_edges


def source_graph_stats(qubo: dict[Pair, float]) -> dict[str, Any]:
    nodes = sorted(qubo_variables(qubo))
    edges = sorted(qubo_couplers(qubo))
    adjacency = adjacency_from_edges(nodes, edges)
    degrees = [len(adjacency[node]) for node in nodes]
    return {
        "nodes": nodes,
        "edges": edges,
        "adjacency": adjacency,
        "logical_variables": len(nodes),
        "logical_couplers": len(edges),
        "qubo_terms": len(qubo),
        "qubo_density": qubo_density(len(nodes), len(qubo)),
        "source_edge_density": edge_density(len(nodes), len(edges)),
        "source_max_degree": max(degrees, default=0),
        "source_mean_degree": statistics.mean(degrees) if degrees else 0.0,
    }


def make_dwave_networkx_graph(constructor: Any, *args: Any):
    """Call dwave_networkx graph constructors across Ocean API versions."""
    parameters = inspect.signature(constructor).parameters
    kwargs: dict[str, Any] = {}
    if "nice_coordinates" in parameters:
        kwargs["nice_coordinates"] = False
    elif "coordinates" in parameters:
        kwargs["coordinates"] = False
    return constructor(*args, **kwargs)


def percentile(values: list[int], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    if len(ordered) == 1:
        return float(ordered[0])
    rank = (len(ordered) - 1) * pct
    lower = math.floor(rank)
    upper = math.ceil(rank)
    if lower == upper:
        return float(ordered[lower])
    weight = rank - lower
    return ordered[lower] * (1 - weight) + ordered[upper] * weight


def target_graph_from_args(args: argparse.Namespace) -> tuple[str, list[Any], list[tuple[Any, Any]], Any | None]:
    if args.target == "qpu":
        try:
            from dwave.system import DWaveSampler
        except ModuleNotFoundError as exc:
            raise SystemExit(
                "Missing dwave-system. Install Ocean first, then configure a D-Wave token.\n"
                "  python3 -m pip install dwave-ocean-sdk"
            ) from exc

        sampler_kwargs: dict[str, Any] = {}
        if args.solver:
            sampler_kwargs["solver"] = args.solver
        sampler = DWaveSampler(**sampler_kwargs)
        solver_name = getattr(getattr(sampler, "solver", None), "name", None)
        target_name = f"qpu:{solver_name or args.solver or 'default'}"
        return target_name, list(sampler.nodelist), list(sampler.edgelist), sampler

    dnx = require_module("dwave_networkx", "python3 -m pip install dwave-ocean-sdk")
    if args.target == "pegasus":
        pegasus_size = args.pegasus_size or 16
        graph = make_dwave_networkx_graph(dnx.pegasus_graph, pegasus_size)
        target_name = f"pegasus_m{pegasus_size}"
    elif args.target == "zephyr":
        if not hasattr(dnx, "zephyr_graph"):
            raise SystemExit("Your dwave_networkx version does not provide zephyr_graph().")
        zephyr_size = args.zephyr_size or 15
        graph = make_dwave_networkx_graph(dnx.zephyr_graph, zephyr_size)
        target_name = f"zephyr_m{zephyr_size}"
    elif args.target == "chimera":
        graph = dnx.chimera_graph(args.chimera_m, args.chimera_n, args.chimera_t)
        target_name = f"chimera_{args.chimera_m}x{args.chimera_n}x{args.chimera_t}"
    else:
        raise ValueError(f"unknown target graph: {args.target}")

    return target_name, list(graph.nodes), list(graph.edges), None


def embedding_metrics(
    embedding: dict[Var, list[Any]],
    source_edges: list[Pair],
    target_adjacency: dict[Any, set[Any]],
    target_edge_set: set[frozenset[Any]],
) -> dict[str, Any]:
    chain_lengths = [len(chain) for chain in embedding.values()]
    physical_nodes = {node for chain in embedding.values() for node in chain}
    internal_chain_edges = 0

    for chain in embedding.values():
        chain_set = set(chain)
        for node in chain:
            internal_chain_edges += sum(1 for nbr in target_adjacency.get(node, ()) if nbr in chain_set)
    internal_chain_edges //= 2

    inter_counts: list[int] = []
    for left, right in source_edges:
        count = 0
        for phys_left in embedding[left]:
            for phys_right in embedding[right]:
                if edge_key(phys_left, phys_right) in target_edge_set:
                    count += 1
        inter_counts.append(count)

    return {
        "physical_qubits": len(physical_nodes),
        "chain_count": len(chain_lengths),
        "chain_length_min": min(chain_lengths, default=0),
        "chain_length_mean": statistics.mean(chain_lengths) if chain_lengths else 0.0,
        "chain_length_median": statistics.median(chain_lengths) if chain_lengths else 0.0,
        "chain_length_p90": percentile(chain_lengths, 0.90),
        "chain_length_p95": percentile(chain_lengths, 0.95),
        "chain_length_max": max(chain_lengths, default=0),
        "chain_length_stdev": statistics.pstdev(chain_lengths) if len(chain_lengths) > 1 else 0.0,
        "nontrivial_chain_fraction": (
            statistics.mean(1.0 if length > 1 else 0.0 for length in chain_lengths)
            if chain_lengths
            else 0.0
        ),
        "embedding_expansion": len(physical_nodes) / len(chain_lengths) if chain_lengths else 0.0,
        "internal_chain_edges": internal_chain_edges,
        "inter_chain_couplers_min": min(inter_counts, default=0),
        "inter_chain_couplers_mean": statistics.mean(inter_counts) if inter_counts else 0.0,
        "inter_chain_couplers_max": max(inter_counts, default=0),
        "inter_chain_couplers_zero": sum(1 for count in inter_counts if count == 0),
    }


def embedding_sort_key(metrics: dict[str, Any]) -> tuple[float, float, float, float]:
    return (
        float(metrics["chain_length_max"]),
        float(metrics["chain_length_mean"]),
        float(metrics["physical_qubits"]),
        -float(metrics["inter_chain_couplers_min"]),
    )


def find_best_embedding(
    source_nodes: list[Var],
    source_edges: list[Pair],
    target_nodes: list[Any],
    target_edges: list[tuple[Any, Any]],
    target_adjacency: dict[Any, set[Any]],
    target_edge_set: set[frozenset[Any]],
    *,
    repeats: int,
    timeout: int,
    seed: int,
) -> tuple[dict[Var, list[Any]] | None, dict[str, Any] | None, float, str]:
    minorminer = require_module("minorminer", "python3 -m pip install dwave-ocean-sdk")
    best_embedding: dict[Var, list[Any]] | None = None
    best_metrics: dict[str, Any] | None = None
    errors: list[str] = []
    start = time.perf_counter()

    for attempt in range(repeats):
        try:
            embedding = minorminer.find_embedding(
                source_edges,
                target_edges,
                random_seed=seed + 7919 * attempt,
                timeout=timeout,
            )
        except Exception as exc:  # minorminer exceptions are not always specific
            errors.append(f"attempt {attempt + 1}: {exc}")
            continue

        if not embedding:
            errors.append(f"attempt {attempt + 1}: no embedding")
            continue

        used_target_nodes = {
            target_node
            for chain in embedding.values()
            for target_node in chain
        }
        free_target_nodes = iter(
            target_node
            for target_node in target_nodes
            if target_node not in used_target_nodes
        )
        for source_node in source_nodes:
            if source_node in embedding:
                continue
            try:
                embedding[source_node] = [next(free_target_nodes)]
            except StopIteration:
                errors.append(f"attempt {attempt + 1}: no free target node for isolated variable {source_node}")
                embedding = {}
                break
        if not embedding:
            continue

        metrics = embedding_metrics(embedding, source_edges, target_adjacency, target_edge_set)
        if best_metrics is None or embedding_sort_key(metrics) < embedding_sort_key(best_metrics):
            best_embedding = {str(var): list(chain) for var, chain in embedding.items()}
            best_metrics = metrics

    elapsed = time.perf_counter() - start
    return best_embedding, best_metrics, elapsed, "; ".join(errors)


def sample_qpu_if_requested(
    *,
    args: argparse.Namespace,
    sampler: Any | None,
    qubo: dict[Pair, float],
    embedding: dict[Var, list[Any]] | None,
) -> dict[str, Any]:
    if not args.sample_qpu:
        return {
            "qpu_sampled": False,
            "qpu_num_reads": None,
            "chain_break_fraction_mean": None,
            "chain_break_fraction_max": None,
            "chain_break_fraction_zero_rate": None,
            "qpu_best_energy": None,
        }
    if args.target != "qpu" or sampler is None:
        raise ValueError("--sample-qpu requires --target qpu")
    if embedding is None:
        raise ValueError("cannot sample QPU without an embedding")

    try:
        from dwave.system import FixedEmbeddingComposite
    except ModuleNotFoundError as exc:
        raise SystemExit("Missing dwave-system. Install with: python3 -m pip install dwave-ocean-sdk") from exc

    sample_kwargs: dict[str, Any] = {"num_reads": args.qpu_reads}
    if args.chain_strength is not None:
        sample_kwargs["chain_strength"] = args.chain_strength
    if args.annealing_time is not None:
        sample_kwargs["annealing_time"] = args.annealing_time
    sample_kwargs["auto_scale"] = args.auto_scale

    sampleset = FixedEmbeddingComposite(sampler, embedding=embedding).sample_qubo(qubo, **sample_kwargs)
    chain_break_values: list[float] = []
    dtype_names = getattr(sampleset.record, "dtype", None)
    names = getattr(dtype_names, "names", None) or ()
    if "chain_break_fraction" in names:
        chain_break_values = [float(value) for value in sampleset.record.chain_break_fraction]

    return {
        "qpu_sampled": True,
        "qpu_num_reads": args.qpu_reads,
        "chain_break_fraction_mean": (
            statistics.mean(chain_break_values) if chain_break_values else None
        ),
        "chain_break_fraction_max": max(chain_break_values) if chain_break_values else None,
        "chain_break_fraction_zero_rate": (
            statistics.mean(1.0 if value == 0 else 0.0 for value in chain_break_values)
            if chain_break_values
            else None
        ),
        "qpu_best_energy": float(sampleset.first.energy),
    }


def empty_embedding_metrics() -> dict[str, Any]:
    return {
        "physical_qubits": None,
        "chain_count": None,
        "chain_length_min": None,
        "chain_length_mean": None,
        "chain_length_median": None,
        "chain_length_p90": None,
        "chain_length_p95": None,
        "chain_length_max": None,
        "chain_length_stdev": None,
        "nontrivial_chain_fraction": None,
        "embedding_expansion": None,
        "internal_chain_edges": None,
        "inter_chain_couplers_min": None,
        "inter_chain_couplers_mean": None,
        "inter_chain_couplers_max": None,
        "inter_chain_couplers_zero": None,
    }


def run_one(
    *,
    trial: int,
    case_key: str,
    case_index: int,
    search_message_bits: int,
    target_message: list[int],
    target_hash: list[int],
    args: argparse.Namespace,
    target_name: str,
    target_nodes: list[Any],
    target_edges: list[tuple[Any, Any]],
    target_adjacency: dict[Any, set[Any]],
    target_edge_set: set[frozenset[Any]],
    sampler: Any | None,
) -> tuple[EmbeddingRow, dict[str, list[Any]] | None]:
    seed = args.seed + 100_003 * trial + 1_009 * search_message_bits + 97 * case_index

    qubo, metadata = bench.build_hash_fixed_qubo(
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
    graph_stats = source_graph_stats(qubo)
    embedding, metrics, elapsed, errors = find_best_embedding(
        graph_stats["nodes"],
        graph_stats["edges"],
        target_nodes,
        target_edges,
        target_adjacency,
        target_edge_set,
        repeats=args.embedding_repeats,
        timeout=args.embedding_timeout,
        seed=seed,
    )

    if metrics is None:
        metrics = empty_embedding_metrics()
        qpu_metrics = {
            "qpu_sampled": False,
            "qpu_num_reads": None,
            "chain_break_fraction_mean": None,
            "chain_break_fraction_max": None,
            "chain_break_fraction_zero_rate": None,
            "qpu_best_energy": None,
        }
        if args.sample_qpu:
            errors = (errors + "; " if errors else "") + "embedding not found; QPU sampling skipped"
    else:
        qpu_metrics = sample_qpu_if_requested(args=args, sampler=sampler, qubo=qubo, embedding=embedding)

    row = EmbeddingRow(
        trial=trial,
        target_message_bits=len(target_message),
        search_message_bits=search_message_bits,
        case_key=case_key,
        case=str(metadata["case"]),
        target_case=args.target_case,
        target_message=bench.bits_to_str(target_message),
        target_hash=bench.bits_to_str(target_hash),
        target_graph=target_name,
        embedding_found=embedding is not None,
        embedding_attempts=args.embedding_repeats,
        embedding_seconds=elapsed,
        logical_variables=int(graph_stats["logical_variables"]),
        logical_couplers=int(graph_stats["logical_couplers"]),
        qubo_terms=int(graph_stats["qubo_terms"]),
        qubo_density=float(graph_stats["qubo_density"]),
        source_edge_density=float(graph_stats["source_edge_density"]),
        source_max_degree=int(graph_stats["source_max_degree"]),
        source_mean_degree=float(graph_stats["source_mean_degree"]),
        target_nodes=len(target_nodes),
        target_edges=len(target_edges),
        coefficients_normalized=bool(metadata["coefficients_normalized"]),
        coeff_normalization_divisor=float(metadata["coeff_normalization_divisor"]),
        max_abs_coefficient_before_normalization=float(metadata["max_abs_coefficient_before_normalization"]),
        max_abs_coefficient_after_normalization=float(metadata["max_abs_coefficient_after_normalization"]),
        qpu_sampled=bool(qpu_metrics["qpu_sampled"]),
        qpu_num_reads=qpu_metrics["qpu_num_reads"],
        chain_break_fraction_mean=qpu_metrics["chain_break_fraction_mean"],
        chain_break_fraction_max=qpu_metrics["chain_break_fraction_max"],
        chain_break_fraction_zero_rate=qpu_metrics["chain_break_fraction_zero_rate"],
        qpu_best_energy=qpu_metrics["qpu_best_energy"],
        error=errors,
        **metrics,
    )
    return row, embedding


def mean_optional(values: Iterable[float | int | None]) -> float | None:
    cleaned = [float(value) for value in values if value is not None]
    return statistics.mean(cleaned) if cleaned else None


def summarize(rows: list[EmbeddingRow]) -> list[EmbeddingSummaryRow]:
    groups: dict[tuple[int, str], list[EmbeddingRow]] = {}
    for row in rows:
        groups.setdefault((row.search_message_bits, row.case_key), []).append(row)

    summary: list[EmbeddingSummaryRow] = []
    for (message_bits, case_key), group in sorted(groups.items()):
        successful = [row for row in group if row.embedding_found]
        summary.append(
            EmbeddingSummaryRow(
                search_message_bits=message_bits,
                case_key=case_key,
                case=group[0].case,
                rows=len(group),
                embedding_success_rate=statistics.mean(1.0 if row.embedding_found else 0.0 for row in group),
                mean_logical_variables=mean_optional(row.logical_variables for row in successful),
                mean_logical_couplers=mean_optional(row.logical_couplers for row in successful),
                mean_physical_qubits=mean_optional(row.physical_qubits for row in successful),
                mean_chain_length=mean_optional(row.chain_length_mean for row in successful),
                mean_chain_length_max=mean_optional(row.chain_length_max for row in successful),
                mean_embedding_expansion=mean_optional(row.embedding_expansion for row in successful),
                mean_inter_chain_couplers_min=mean_optional(row.inter_chain_couplers_min for row in successful),
                mean_chain_break_fraction=mean_optional(row.chain_break_fraction_mean for row in successful),
            )
        )
    return summary


def write_csv(path: Path, rows: list[Any], fieldnames: list[str]) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(asdict(row))


def plot_summary(summary: list[EmbeddingSummaryRow], out_prefix: Path, title: str) -> list[Path]:
    try:
        import matplotlib.pyplot as plt
    except Exception as exc:
        print(f"Skipping plot because matplotlib could not be imported: {exc}")
        return []

    by_case: dict[str, list[EmbeddingSummaryRow]] = {}
    for row in summary:
        by_case.setdefault(row.case_key, []).append(row)

    panels = [
        ("Physical qubits", "mean_physical_qubits", "Physical qubits"),
        ("Mean chain length", "mean_chain_length", "Chain length"),
        ("Embedding expansion", "mean_embedding_expansion", "Physical / logical variables"),
    ]

    styles = {
        "baseline": {"marker": "o", "color": "#2563eb"},
        "chi_opt": {"marker": "D", "color": "#d97706"},
    }

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.8), dpi=160)
    fig.suptitle(title, fontsize=14, fontweight="bold")
    for ax, (panel_title, attr, ylabel) in zip(axes, panels):
        for case_key, case_rows in by_case.items():
            case_rows = sorted(case_rows, key=lambda row: row.search_message_bits)
            xs = [row.search_message_bits for row in case_rows]
            ys = [getattr(row, attr) for row in case_rows]
            style = styles.get(case_key, {})
            ax.plot(
                xs,
                ys,
                label=case_rows[0].case,
                linewidth=2,
                markersize=5,
                **style,
            )
            if attr == "mean_chain_length":
                max_ys = [row.mean_chain_length_max for row in case_rows]
                ax.plot(
                    xs,
                    max_ys,
                    label=f"{case_rows[0].case} max",
                    linewidth=1.7,
                    linestyle="--",
                    alpha=0.7,
                    color=style.get("color"),
                )
        ax.set_title(panel_title)
        ax.set_xlabel("Search message bits")
        ax.set_ylabel(ylabel)
        ax.grid(True, alpha=0.3)
        ax.legend()
    fig.tight_layout(rect=[0, 0, 1, 0.94])

    png_path = out_prefix.with_name(out_prefix.name + "_embedding_trends").with_suffix(".png")
    svg_path = out_prefix.with_name(out_prefix.name + "_embedding_trends").with_suffix(".svg")
    fig.savefig(png_path)
    fig.savefig(svg_path)
    plt.close(fig)

    paths = [png_path, svg_path]
    if any(row.mean_chain_break_fraction is not None for row in summary):
        fig, ax = plt.subplots(figsize=(6.8, 4.4), dpi=160)
        fig.suptitle(f"{title}: QPU chain breaks", fontsize=13, fontweight="bold")
        for case_key, case_rows in by_case.items():
            case_rows = sorted(case_rows, key=lambda row: row.search_message_bits)
            xs = [
                row.search_message_bits
                for row in case_rows
                if row.mean_chain_break_fraction is not None
            ]
            ys = [
                row.mean_chain_break_fraction
                for row in case_rows
                if row.mean_chain_break_fraction is not None
            ]
            if xs:
                ax.plot(
                    xs,
                    ys,
                    label=case_rows[0].case,
                    linewidth=2,
                    markersize=5,
                    **styles.get(case_key, {}),
                )
        ax.set_xlabel("Search message bits")
        ax.set_ylabel("Mean chain break fraction")
        ax.grid(True, alpha=0.3)
        ax.legend()
        fig.tight_layout(rect=[0, 0, 1, 0.92])
        cb_png_path = out_prefix.with_name(out_prefix.name + "_chain_breaks").with_suffix(".png")
        cb_svg_path = out_prefix.with_name(out_prefix.name + "_chain_breaks").with_suffix(".svg")
        fig.savefig(cb_png_path)
        fig.savefig(cb_svg_path)
        plt.close(fig)
        paths.extend([cb_png_path, cb_svg_path])

    return paths


def output_prefix(args: argparse.Namespace, target_name: str) -> Path:
    out_dir = Path(args.out_dir).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    if args.out_prefix:
        return out_dir / args.out_prefix
    safe_target = target_name.replace(":", "_").replace("/", "_")
    stem = (
        f"toy332_embedding_rate{args.rate_bits}_len{args.message_start}_{args.message_end}"
        f"_targetm{args.target_message_bits}_hash{args.hash_bits}"
        f"_trials{args.trials}_{safe_target}"
    )
    if args.normalize_coefficients:
        stem += "_normcoeff"
    if "chi_opt" in args.cases:
        stem += f"_chipen{args.chi_penalty_weight:g}"
    return out_dir / stem


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Minor-embedding diagnostics for 3x3x2 toy Keccak QUBOs.")
    parser.add_argument("--rate-bits", type=int, default=14)
    parser.add_argument("--rounds", type=int, default=2)
    parser.add_argument("--target-message-bits", type=int, default=4)
    parser.add_argument("--hash-bits", "--hash-len", dest="hash_bits", type=int, default=4)
    parser.add_argument("--message-start", type=int, default=4)
    parser.add_argument("--message-end", type=int, default=None, help="default: rate_bits - 3")
    parser.add_argument("--message-step", type=int, default=1)
    parser.add_argument("--trials", "--trial", dest="trials", type=int, default=1)
    parser.add_argument("--seed", type=int, default=20260710)
    parser.add_argument("--and-penalty-weight", type=int, default=6)
    parser.add_argument("--chi-penalty-weight", type=float, default=1)
    parser.add_argument("--xor-penalty-weight", type=int, default=1)
    parser.add_argument("--normalize-coefficients", action="store_true")
    parser.add_argument("--cases", nargs="+", default=bench.DEFAULT_CASES, choices=bench.DEFAULT_CASES)
    parser.add_argument("--target-case", default="baseline", choices=bench.DEFAULT_CASES)
    parser.add_argument("--no-prune-final-nonhash", dest="prune_final_nonhash", action="store_false")

    parser.add_argument(
        "--target",
        choices=["pegasus", "zephyr", "chimera", "qpu"],
        default="pegasus",
        help="embedding target graph; use qpu to pull the live solver topology",
    )
    parser.add_argument("--pegasus-size", type=int, default=None, help="Pegasus m value; default: 16")
    parser.add_argument("--zephyr-size", type=int, default=None, help="Zephyr m value; default: 15")
    parser.add_argument("--chimera-m", type=int, default=16)
    parser.add_argument("--chimera-n", type=int, default=16)
    parser.add_argument("--chimera-t", type=int, default=4)
    parser.add_argument("--solver", default=None, help="D-Wave solver name/filter when --target qpu is used")
    parser.add_argument("--embedding-repeats", type=int, default=5)
    parser.add_argument("--embedding-timeout", type=int, default=10, help="seconds per minorminer attempt")
    parser.add_argument("--save-embeddings", action="store_true", help="include full logical-to-physical chains in JSON")

    parser.add_argument("--sample-qpu", action="store_true", help="run the embedded QUBO on the selected QPU and record chain breaks")
    parser.add_argument("--qpu-reads", type=int, default=100)
    parser.add_argument("--chain-strength", type=float, default=None)
    parser.add_argument("--annealing-time", type=float, default=None)
    parser.add_argument("--auto-scale", dest="auto_scale", action="store_true", default=True)
    parser.add_argument("--no-auto-scale", dest="auto_scale", action="store_false")

    parser.add_argument("--out-dir", default=str(SCRIPT_DIR.parents[1] / "data" / "classic" / "raw" / "new_runs" / "embedding_utils"))
    parser.add_argument("--out-prefix", default=None)
    parser.set_defaults(prune_final_nonhash=True)
    args = parser.parse_args()

    target_was_explicit = any(
        arg == "--target" or arg.startswith("--target=")
        for arg in sys.argv[1:]
    )
    size_targets_requested = [
        name
        for name, was_requested in [
            ("pegasus", args.pegasus_size is not None),
            ("zephyr", args.zephyr_size is not None),
            ("chimera", any(
                arg == "--chimera-m" or arg.startswith("--chimera-m=")
                or arg == "--chimera-n" or arg.startswith("--chimera-n=")
                or arg == "--chimera-t" or arg.startswith("--chimera-t=")
                for arg in sys.argv[1:]
            )),
        ]
        if was_requested
    ]
    if not target_was_explicit and len(size_targets_requested) == 1:
        args.target = size_targets_requested[0]
        args.target_inferred_from_size = True
    else:
        args.target_inferred_from_size = False

    return args


def validate_args(args: argparse.Namespace) -> None:
    if args.rate_bits < 1 or args.rate_bits > bench.Toy332QUBOBuilder.STATE_SIZE:
        raise ValueError(f"rate-bits must be between 1 and {bench.Toy332QUBOBuilder.STATE_SIZE}")
    if args.message_end is None:
        args.message_end = args.rate_bits - 3
    if args.message_start < 1 or args.message_end < args.message_start:
        raise ValueError("invalid message length range")
    if args.message_step < 1:
        raise ValueError("message-step must be positive")
    if args.message_end > args.rate_bits - 3:
        raise ValueError(
            f"message-end={args.message_end} is too large; rate={args.rate_bits} allows at most {args.rate_bits - 3}"
        )
    if args.target_message_bits > args.rate_bits - 3:
        raise ValueError("target-message-bits is too large for single-block padding")
    if args.hash_bits < 1 or args.hash_bits > bench.Toy332QUBOBuilder.STATE_SIZE:
        raise ValueError("hash-bits/hash-len out of range")
    if args.trials < 1:
        raise ValueError("trials must be positive")
    if args.embedding_repeats < 1 or args.embedding_timeout < 1:
        raise ValueError("embedding-repeats and embedding-timeout must be positive")
    if args.sample_qpu and args.target != "qpu":
        raise ValueError("--sample-qpu requires --target qpu")
    if args.qpu_reads < 1:
        raise ValueError("qpu-reads must be positive")


def main() -> None:
    args = parse_args()
    validate_args(args)

    target_name, target_nodes, target_edges, sampler = target_graph_from_args(args)
    target_adjacency = adjacency_from_edges(target_nodes, target_edges)
    target_edge_set = {edge_key(left, right) for left, right in target_edges}
    prefix = output_prefix(args, target_name)

    message_lengths = list(range(args.message_start, args.message_end + 1, args.message_step))
    rng = random.Random(args.seed)

    print("Toy 3x3x2 QUBO minor-embedding diagnostics")
    print(f"  target graph        : {target_name}")
    if getattr(args, "target_inferred_from_size", False):
        print(f"  target selection    : inferred from --{args.target}-size")
    print(f"  target size         : {len(target_nodes)} nodes, {len(target_edges)} edges")
    print(f"  message bits        : {message_lengths[0]}..{message_lengths[-1]}")
    print(f"  target/hash bits    : {args.target_message_bits}/{args.hash_bits}")
    print(f"  cases               : {', '.join(args.cases)}")
    print(f"  embedding repeats   : {args.embedding_repeats}")
    print(f"  timeout per attempt : {args.embedding_timeout}s")
    print(f"  QPU sampling        : {args.sample_qpu}")
    print()

    rows: list[EmbeddingRow] = []
    saved_embeddings: list[dict[str, Any]] = []
    total_tasks = args.trials * len(message_lengths) * len(args.cases)
    completed = 0

    for trial in range(1, args.trials + 1):
        target_message = [rng.randrange(2) for _ in range(args.target_message_bits)]
        target_hash = bench.forward_hash_bits(
            target_message,
            case=args.target_case,
            hash_bits=args.hash_bits,
            rounds=args.rounds,
            rate_bits=args.rate_bits,
        )
        for search_message_bits in message_lengths:
            for case_index, case_key in enumerate(args.cases):
                row, embedding = run_one(
                    trial=trial,
                    case_key=case_key,
                    case_index=case_index,
                    search_message_bits=search_message_bits,
                    target_message=target_message,
                    target_hash=target_hash,
                    args=args,
                    target_name=target_name,
                    target_nodes=target_nodes,
                    target_edges=target_edges,
                    target_adjacency=target_adjacency,
                    target_edge_set=target_edge_set,
                    sampler=sampler,
                )
                rows.append(row)
                completed += 1
                status = "EMBED" if row.embedding_found else "MISS"
                chain = "n/a" if row.chain_length_max is None else f"max_chain={row.chain_length_max}"
                qubits = "n/a" if row.physical_qubits is None else f"phys={row.physical_qubits}"
                reason = ""
                if not row.embedding_found and row.error:
                    reason = f" | {row.error.split(';')[0][:100]}"
                print(
                    f"[{completed:03d}/{total_tasks:03d}] "
                    f"Trial {trial:02d} | m={search_message_bits:2d} | "
                    f"{bench.CASE_LABELS[case_key][:8]:<8} | {status} | {qubits}, {chain}, {row.embedding_seconds:.2f}s"
                    f"{reason}"
                )
                if args.save_embeddings and embedding is not None:
                    saved_embeddings.append(
                        {
                            "trial": trial,
                            "search_message_bits": search_message_bits,
                            "case_key": case_key,
                            "embedding": embedding,
                        }
                    )

    summary = summarize(rows)
    rows_csv = prefix.with_suffix(".csv")
    summary_csv = prefix.with_name(prefix.name + "_summary").with_suffix(".csv")
    json_path = prefix.with_suffix(".json")

    write_csv(rows_csv, rows, list(EmbeddingRow.__dataclass_fields__))
    write_csv(summary_csv, summary, list(EmbeddingSummaryRow.__dataclass_fields__))

    payload: dict[str, Any] = {
        "config": {
            "state": "3x3x2",
            "state_bits": bench.Toy332QUBOBuilder.STATE_SIZE,
            "rate_bits": args.rate_bits,
            "rounds": args.rounds,
            "target_message_bits": args.target_message_bits,
            "hash_bits": args.hash_bits,
            "message_lengths": message_lengths,
            "trials": args.trials,
            "cases": args.cases,
            "target_case": args.target_case,
            "target_graph": target_name,
            "target_nodes": len(target_nodes),
            "target_edges": len(target_edges),
            "embedding_repeats": args.embedding_repeats,
            "embedding_timeout": args.embedding_timeout,
            "normalize_coefficients": args.normalize_coefficients,
            "and_penalty_weight": args.and_penalty_weight,
            "chi_penalty_weight": args.chi_penalty_weight,
            "xor_penalty_weight": args.xor_penalty_weight,
            "sample_qpu": args.sample_qpu,
            "qpu_reads": args.qpu_reads if args.sample_qpu else None,
        },
        "summary": [asdict(row) for row in summary],
        "rows": [asdict(row) for row in rows],
    }
    if args.save_embeddings:
        payload["embeddings"] = saved_embeddings
    with json_path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2)

    plot_paths = plot_summary(
        summary,
        prefix,
        f"Toy 3x3x2 QUBO minor embedding on {target_name}",
    )

    print("\nData Saved:")
    print(f"  {rows_csv}")
    print(f"  {summary_csv}")
    print(f"  {json_path}")
    for path in plot_paths:
        print(f"  {path}")


if __name__ == "__main__":
    main()
