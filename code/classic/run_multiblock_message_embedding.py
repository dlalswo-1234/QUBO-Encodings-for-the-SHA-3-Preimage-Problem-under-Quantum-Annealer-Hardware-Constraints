#!/usr/bin/env python3
"""Hybrid versus first-only on Z16 at four message lengths (no QPU access).

Place this file next to theta_pattern_compare.py and the existing classic
encoders. Defaults: (w,R)=(1,2),(2,2); m=4w,17w-4,21w,38w; five distinct
reachable digests per condition; ten searches per formulation and digest;
60 seconds per search; four worker processes. R is rounds PER BLOCK.

All theta/chi penalties are imported unchanged. The sponge wrapper adds
explicit absorption XORs, repeats the final R Keccak rounds in each block,
and prunes only the last permutation's non-digest outputs. First-only uses
compact theta exactly once, at the beginning of the entire sponge.

Re-run the same command to resume. --prepare-only builds and validates the
manifest and QUBOs without calling minorminer. No existing output is erased.
"""
from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import importlib.metadata
import itertools
import json
import multiprocessing
import os
import platform
import random
import signal
import sys
import time
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from contextlib import contextmanager
from functools import lru_cache
from pathlib import Path

import theta_pattern_compare as theta

FORMULATIONS = ("hybrid", "first_only")
DEFAULT_OUT = Path(__file__).resolve().parents[2] / "data" / "classic" / "raw" / "new_runs" / "Z16_multiblock_message_R2"


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def digest(value):
    return hashlib.sha256(canonical(value).encode()).hexdigest()


def derived_seed(*parts):
    return int(digest(parts)[:8], 16) & 0x7fffffff


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f".{os.getpid()}.tmp")
    try:
        if path.name.endswith(".gz"):
            with gzip.open(tmp, "wt", encoding="utf-8") as stream:
                stream.write(canonical(value) + "\n")
        else:
            tmp.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n",
                           encoding="utf-8")
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def read_json(path):
    path = Path(path)
    if path.name.endswith(".gz"):
        with gzip.open(path, "rt", encoding="utf-8") as stream:
            return json.load(stream)
    return json.loads(path.read_text(encoding="utf-8"))


@contextmanager
def output_lock(out):
    """OS-managed lock, automatically released even after an unclean exit."""
    out.mkdir(parents=True, exist_ok=True)
    with (out / ".run.lock").open("a+b") as stream:
        stream.seek(0, 2)
        if stream.tell() == 0:
            stream.write(b"0")
            stream.flush()
        stream.seek(0)
        try:
            if os.name == "nt":
                import msvcrt
                msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(stream.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            raise RuntimeError(f"Another process is using {out}") from exc
        try:
            yield
        finally:
            stream.seek(0)
            if os.name == "nt":
                msvcrt.locking(stream.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                fcntl.flock(stream.fileno(), fcntl.LOCK_UN)


def padded_blocks(message, rate):
    # SHA-3 domain suffix 01 followed by pad10*1: four required bits.
    zeros = (-len(message) - 4) % rate
    padded = list(message) + [0, 1, 1] + [0] * zeros + [1]
    return [padded[i:i + rate] for i in range(0, len(padded), rate)]


@lru_cache(maxsize=None)
def builders(w):
    return (theta.builder_for_formulation(w, "decomposed"),
            theta.builder_for_formulation(w, "pattern_flat_delta"))


def forward_hash(message, w, rounds):
    cls, _ = builders(w)
    state = [0] * (25 * w)
    order = cls.keccak_bit_indices()
    indices = theta.runner.selected_round_indices(w, rounds, "last", None)
    for block in padded_blocks(message, 17 * w):
        for position, bit in zip(order, block):
            state[position] ^= bit
        for ri in indices:
            state = theta.runner.apply_keccak_round(
                state, builder_class=cls, round_index=ri, iota_enabled=True)
    return [state[i] for i in order[:4 * w]]


def build_sponge(w, rounds, message_bits, formulation, target=None):
    """Return the actual QUBO and digest nodes; no global preprocessing."""
    if formulation not in (*FORMULATIONS, "fully_compact"):
        raise ValueError(formulation)
    conv, comp = builders(w)
    # The native initializer requires a single-block message size. Input
    # construction is performed below instead; its message size stays zero.
    b = comp(case="chi_opt", message_bits=0, rounds=rounds, rate_bits=17*w,
             final_hash_bits=4*w, prune_final_nonhash=True, iota_enabled=True,
             round_schedule="last", and_penalty_weight=6,
             chi_penalty_weight=1, xor_penalty_weight=1)
    blocks = padded_blocks([b.message_var(i) for i in range(message_bits)], 17*w)
    order = b.keccak_bit_indices()
    state = [None] * (25*w)
    slot = 0
    compact_slots = []
    for block_index, block in enumerate(blocks):
        for position, incoming in zip(order, block):
            current = state[position]
            if current is None:
                state[position] = None if incoming == 0 else incoming
            elif incoming != 0:
                out = f"abs_{block_index}_{position}"
                with b.qubo_category("absorption"):
                    b.add_xor_zero_constraint([current, incoming, out])
                state[position] = out
        for local_round, ri in enumerate(b.keccak_round_indices):
            compact = formulation == "fully_compact" or (formulation == "first_only" and slot == 0)
            if compact:
                compact_slots.append(slot)
            t = (comp if compact else conv).add_theta(b, state, slot)
            b._active_round_slot = slot
            b._active_round_constant = theta.runner.round_constant(ri, w)
            routed = b.apply_rho_pi(t)
            next_state = b.output_state(slot)
            if block_index == len(blocks)-1 and local_round == rounds-1:
                b.add_chi_for_indices(routed, next_state, b.final_round_output_indices())
            else:
                b.add_chi(routed, next_state)
            state = next_state
            slot += 1
    qubo = dict(b.qubo.coeffs)
    hash_nodes = [state[i] for i in order[:4*w]]
    offset = 0.0
    if target is not None:
        if len(target) != 4*w or any(bit not in (0, 1) for bit in target):
            raise ValueError("Target must contain 4w binary bits")
        qubo, offset = theta.runner.bench.fix_variables(qubo, dict(zip(hash_nodes, target)))
    qubo = {pair: bias for pair, bias in qubo.items() if bias != 0}
    metadata = dict(blocks=len(blocks), theta_count=slot, compact_theta_slots=compact_slots,
                    round_indices_per_block=list(b.keccak_round_indices), hash_nodes=hash_nodes)
    return qubo, offset, metadata


def condition_specs(cases):
    return [dict(condition=f"w{w}_R{r}_m{m}", w=w, rounds_per_block=r,
                 message_bits=m, hash_bits=4*w, blocks=(m+4+17*w-1)//(17*w),
                 length_group=group)
            for w, r in cases for group, m in
            [("short", 4*w), ("long_single", 17*w-4),
             ("two_blocks", 21*w), ("three_blocks", 38*w)]]


def target_records(condition, count, seed):
    w, r, m = condition["w"], condition["rounds_per_block"], condition["message_bits"]
    if count > min(2**m, 2**(4*w)):
        raise ValueError("Too many distinct targets requested")
    rng = random.Random(derived_seed(seed, "targets", w, r, m))
    records, seen = [], set()
    for draw in range(100000):
        message = [rng.randrange(2) for _ in range(m)]
        target = "".join(map(str, forward_hash(message, w, r)))
        if target in seen:
            continue
        seen.add(target)
        records.append(dict(target_id=len(records), target_hash=target,
                            target_message="".join(map(str, message)), generation_draw=draw))
        if len(records) == count:
            return records
    raise RuntimeError(f"Could not find {count} distinct reachable hashes for {condition['condition']}")


def source_hashes():
    modules = [theta, theta.runner, theta.runner.hw, theta.runner.bench, theta.runner.embed]
    paths = [Path(__file__).resolve()] + [Path(m.__file__).resolve() for m in modules]
    return {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}


def prepare(out, args):
    versions = {name: importlib.metadata.version(name)
                for name in ("minorminer", "dwave-networkx", "networkx", "numpy")}
    topologies = theta.runner.topology_graphs(("zephyr",), pegasus_size=16, zephyr_size=16)
    nodes, edges, _, _ = topologies["zephyr_m16"]
    nodes = sorted(map(int, nodes))
    edges = sorted(tuple(sorted(map(int, edge))) for edge in edges)
    graph = dict(nodes=nodes, edges=[list(e) for e in edges])
    conditions = condition_specs(args.cases)
    spec = dict(protocol_version=1, conditions=conditions, targets=args.targets,
                attempts=args.attempts, timeout_seconds=args.timeout, seed=args.seed,
                formulations=list(FORMULATIONS), topology="Z16", topology_hash=digest(graph),
                round_schedule="last_per_block", padding="SHA3_suffix_01_pad10star1",
                selection="min_physical_qubits_then_max_chain_then_mean_chain_then_attempt",
                source_sha256=source_hashes(), package_versions=versions,
                coefficients_normalized=False,
                normalization_note="Embedding uses nonzero graph support; coefficients are saved unscaled.",
                minorminer_options="existing find_best_embedding(repeats=1); other parameters use library defaults")
    run_id = digest(spec)
    config = dict(run_id=run_id, specification=spec)
    config_path = out / "config.json"
    if config_path.exists():
        if read_json(config_path) != config:
            raise RuntimeError("Output configuration, source code, or package versions differ. Use a new --out-dir.")
    elif any(p.name != ".run.lock" for p in out.iterdir()):
        raise RuntimeError("Output directory is nonempty without a matching config.json. Use a new --out-dir.")
    else:
        atomic_json(config_path, config)
    atomic_json(out / "topology.json.gz", graph)
    instances, jobs, targets = [], [], []
    for condition in conditions:
        records = target_records(condition, args.targets, args.seed)
        targets.append(dict(**condition, targets=records))
        for record in records:
            for form in FORMULATIONS:
                key = f"{condition['condition']}_t{record['target_id']}_{form}"
                qubo, offset, metadata = build_sponge(
                    condition['w'], condition['rounds_per_block'], condition['message_bits'],
                    form, list(map(int, record['target_hash'])))
                stats = theta.runner.embed.source_graph_stats(qubo)
                if stats['logical_variables'] >= len(nodes):
                    raise RuntimeError(f"{key} exceeds the protocol's node-count search limit")
                triples = [[a, b, value] for (a, b), value in sorted(qubo.items())]
                source_graph = dict(nodes=stats['nodes'], edges=[list(e) for e in stats['edges']])
                model = dict(**source_graph, qubo=triples, target_fix_offset=offset,
                             metadata=metadata, model_hash=digest([triples, offset]),
                             graph_hash=digest(source_graph))
                model_path = out / "models" / (key + ".json.gz")
                if model_path.exists():
                    if read_json(model_path) != model:
                        raise RuntimeError(f"Saved model changed: {key}")
                else:
                    atomic_json(model_path, model)
                instance = dict(**condition, **record, formulation=form, instance=key,
                                logical_variables=stats['logical_variables'],
                                logical_couplers=stats['logical_couplers'],
                                graph_hash=model['graph_hash'], model_hash=model['model_hash'])
                instances.append(instance)
                for attempt in range(1, args.attempts+1):
                    # Deliberately exclude formulation: paired schedules share search seeds.
                    search_seed = derived_seed(args.seed, "embedding", condition['condition'],
                                               record['target_id'], attempt)
                    jobs.append(dict(instance=key, attempt=attempt, search_seed=search_seed,
                                     timeout=args.timeout, job_id=f"{key}_a{attempt:02d}"))
    manifest = dict(run_id=run_id, conditions=targets, instances=instances, jobs=jobs)
    manifest_path = out / "manifest.json"
    if manifest_path.exists() and read_json(manifest_path) != manifest:
        raise RuntimeError("Saved target/job manifest differs from the reconstructed manifest")
    atomic_json(manifest_path, manifest)
    return manifest


_WORKER = {}


def initialize_worker(out, run_id):
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    out = Path(out)
    graph = read_json(out / "topology.json.gz")
    adjacency = theta.runner.embed.adjacency_from_edges(graph['nodes'], graph['edges'])
    _WORKER.update(out=out, run_id=run_id, nodes=graph['nodes'], edges=graph['edges'],
                   adjacency=adjacency, edge_set={frozenset(e) for e in graph['edges']})


@lru_cache(maxsize=80)
def load_model(path):
    return read_json(path)


def validate_embedding(embedding, model, adjacency):
    if set(embedding) != set(model['nodes']):
        raise ValueError("Embedding does not cover exactly the logical variables")
    used = set()
    for chain in embedding.values():
        chain_set = set(chain)
        if not chain_set or len(chain_set) != len(chain) or used & chain_set:
            raise ValueError("Empty, overlapping, or repeated chain nodes")
        if not chain_set <= adjacency.keys():
            raise ValueError("Chain includes a node outside the target graph")
        reached, stack = {chain[0]}, [chain[0]]
        while stack:
            for node in (adjacency[stack.pop()] & chain_set) - reached:
                reached.add(node)
                stack.append(node)
        if reached != chain_set:
            raise ValueError("Disconnected chain")
        used.update(chain_set)
    for left, right in model['edges']:
        right_chain = set(embedding[right])
        if not any(adjacency[node] & right_chain for node in embedding[left]):
            raise ValueError("Missing logical interaction in the embedding")


def run_attempt(job):
    out = _WORKER['out']
    model = load_model(str(out / "models" / (job['instance'] + ".json.gz")))
    row = dict(**job, run_id=_WORKER['run_id'], graph_hash=model['graph_hash'], worker_pid=os.getpid(),
               status="error", physical_qubits=None, chain_length_max=None,
               chain_length_mean=None, embedding_seconds=None, error="", embedding_path="")
    started = time.perf_counter()
    try:
        embedding, metrics, elapsed, error = theta.runner.embed.find_best_embedding(
            model['nodes'], model['edges'], _WORKER['nodes'], _WORKER['edges'],
            _WORKER['adjacency'], _WORKER['edge_set'], repeats=1,
            timeout=job['timeout'], seed=job['search_seed'])
        row['embedding_seconds'] = elapsed
        if embedding is None:
            row['status'] = "no_embedding" if error == "attempt 1: no embedding" else "error"
            row['error'] = error
        else:
            validate_embedding(embedding, model, _WORKER['adjacency'])
            row.update(status="success", **{k: metrics[k] for k in
                       ('physical_qubits', 'chain_length_max', 'chain_length_mean')})
            row['embedding_path'] = f"embeddings/{job['job_id']}.json.gz"
            atomic_json(out / row['embedding_path'], embedding)
    except Exception as exc:
        row.update(error=f"{type(exc).__name__}: {exc}",
                   embedding_seconds=time.perf_counter()-started)
    # This per-attempt JSON is the commit record. Embedding is saved first.
    atomic_json(out / "attempts" / (job['job_id'] + ".json"), row)
    return row


def completed_results(out, manifest):
    results = {}
    instances = {i['instance']: i for i in manifest['instances']}
    for job in manifest['jobs']:
        path = out / "attempts" / (job['job_id'] + ".json")
        if not path.exists():
            continue
        row = read_json(path)
        if row['run_id'] != manifest['run_id'] or any(row[k] != v for k, v in job.items()):
            raise RuntimeError(f"Checkpoint mismatch: {path}")
        if row['graph_hash'] != instances[job['instance']]['graph_hash']:
            raise RuntimeError(f"Checkpoint graph mismatch: {path}")
        if row['status'] == 'success' and not (out / row['embedding_path']).is_file():
            raise RuntimeError(f"Saved embedding is missing: {path}")
        results[job['job_id']] = row
    return results


def write_csv(path, rows, fields):
    tmp = path.with_name(path.name + ".tmp")
    with tmp.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    os.replace(tmp, path)


def write_reports(out, manifest):
    results = completed_results(out, manifest)
    instances = {i['instance']: i for i in manifest['instances']}
    attempts = [{**instances[r['instance']], **r}
                for _, r in sorted(results.items())]
    selected = []
    for key, instance in instances.items():
        rows = [r for r in results.values() if r['instance'] == key]
        successful = [r for r in rows if r['status'] == 'success']
        best = min(successful, key=lambda r: (r['physical_qubits'], r['chain_length_max'],
                   r['chain_length_mean'], r['attempt'])) if successful else None
        selected.append(dict(**instance, successful_searches=len(successful),
                             completed_searches=sum(r['status'] != 'error' for r in rows),
                             error_searches=sum(r['status'] == 'error' for r in rows),
                             selected_attempt=best['attempt'] if best else None,
                             physical_qubits=best['physical_qubits'] if best else None,
                             chain_length_max=best['chain_length_max'] if best else None,
                             embedding_path=best['embedding_path'] if best else ""))
    paired, summary = [], []
    for condition in manifest['conditions']:
        rows = [r for r in selected if r['condition'] == condition['condition']]
        pair_rows = []
        for target in condition['targets']:
            forms = {r['formulation']: r for r in rows if r['target_id'] == target['target_id']}
            base, first = forms['hybrid'], forms['first_only']
            pair = dict(condition=condition['condition'], target_id=target['target_id'],
                        target_hash=target['target_hash'],
                        common_success=base['physical_qubits'] is not None and first['physical_qubits'] is not None)
            for metric in ['logical_variables', 'logical_couplers', 'physical_qubits', 'chain_length_max']:
                a, b = base[metric], first[metric]
                pair['hybrid_' + metric], pair['first_only_' + metric] = a, b
                pair['delta_' + metric + '_pct'] = 100*(b-a)/a if a and b is not None else None
            pair_rows.append(pair)
        paired.extend(pair_rows)
        item = {k: v for k, v in condition.items() if k != 'targets'}
        item['targets'] = len(condition['targets'])
        item['common_successes'] = sum(p['common_success'] for p in pair_rows)
        planned = len([j for j in manifest['jobs'] if j['instance'] in {r['instance'] for r in rows}]) // 2
        item['planned_searches_per_formulation'] = planned
        item['complete'] = all(sum(r['completed_searches'] for r in rows if r['formulation'] == f) == planned
                               for f in FORMULATIONS)
        for form in FORMULATIONS:
            fr = [r for r in rows if r['formulation'] == form]
            item[form + '_successful_instances'] = sum(r['physical_qubits'] is not None for r in fr)
            for metric in ('successful_searches', 'completed_searches', 'error_searches'):
                item[form + '_' + metric] = sum(r[metric] for r in fr)
        for metric in ['physical_qubits', 'chain_length_max']:
            values = [p['delta_' + metric + '_pct'] for p in pair_rows if p['common_success']]
            for name, q in [('median', .5), ('q1', .25), ('q3', .75)]:
                item[f'delta_{metric}_pct_{name}'] = theta.runner.embed.percentile(values, q) if values else None
        summary.append(item)
    attempt_fields = ['condition','w','rounds_per_block','message_bits','blocks','target_id','target_hash',
                      'formulation','attempt','search_seed','status','logical_variables','logical_couplers',
                      'physical_qubits','chain_length_max','chain_length_mean','embedding_seconds',
                      'error','embedding_path','graph_hash','run_id','worker_pid']
    for name, rows, fields in [('attempts.csv', attempts, attempt_fields),
                               ('selected_embeddings.csv', selected, list(selected[0])),
                               ('paired_resources.csv', paired, list(paired[0])),
                               ('summary.csv', summary, list(summary[0]))]:
        write_csv(out / name, rows, fields)
    return results


def execute(out, manifest, workers):
    results = write_reports(out, manifest)
    pending = [j for j in manifest['jobs'] if j['job_id'] not in results
               or results[j['job_id']]['status'] == 'error']
    total = len(manifest['jobs'])
    print(f"Completed {total-len(pending)}/{total}; pending {len(pending)}; workers={workers}", flush=True)
    if not pending:
        return 0
    executor = ProcessPoolExecutor(max_workers=workers,
        mp_context=multiprocessing.get_context('spawn'), initializer=initialize_worker,
        initargs=(str(out), manifest['run_id']))
    interrupted = False
    try:
        remaining = iter(pending)
        futures = {executor.submit(run_attempt, j) for j in itertools.islice(remaining, workers)}
        done_count = total-len(pending)
        while futures:
            done, futures = wait(futures, return_when=FIRST_COMPLETED)
            for future in done:
                row = future.result()
                done_count += 1
                print(f"[{done_count}/{total}] {row['job_id']} {row['status']} "
                      f"Nphys={row['physical_qubits']} Lmax={row['chain_length_max']}", flush=True)
                if row['status'] == 'error':
                    raise RuntimeError(f"Search error (not counted as an embedding failure): {row['error']}")
                next_job = next(remaining, None)
                if next_job:
                    futures.add(executor.submit(run_attempt, next_job))
            if done_count % 20 == 0:
                write_reports(out, manifest)
    except KeyboardInterrupt:
        interrupted = True
        print("Stopping after active searches finish and save. Repeat the same command to resume.", flush=True)
    finally:
        executor.shutdown(wait=True, cancel_futures=True)
        write_reports(out, manifest)
    return 130 if interrupted else 0


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--cases', nargs='+', default=['1:2', '2:2'], metavar='W:R')
    parser.add_argument('--targets', type=int, default=5)
    parser.add_argument('--attempts', type=int, default=10)
    parser.add_argument('--timeout', type=int, default=60, help='seconds per minorminer call')
    parser.add_argument('--workers', type=int, default=4, help='parallel search processes (default: 4)')
    parser.add_argument('--seed', type=int, default=20261204)
    parser.add_argument('--out-dir', type=Path, default=DEFAULT_OUT)
    parser.add_argument('--prepare-only', action='store_true', help='save inputs/reports; do not run embedding searches')
    args = parser.parse_args(argv)
    try:
        args.cases = [tuple(map(int, token.split(':'))) for token in args.cases]
        if any(len(pair) != 2 for pair in args.cases) or len(set(args.cases)) != len(args.cases):
            raise ValueError('Cases must be unique W:R pairs')
        for w, rounds in args.cases:
            if w not in (1, 2, 4) or not 2 <= rounds <= 12 + 2*(w.bit_length()-1):
                raise ValueError('This campaign supports w=1,2,4 and 2 <= R <= the full round count')
        if min(args.targets, args.attempts, args.timeout, args.workers) < 1:
            raise ValueError('targets, attempts, timeout, and workers must be positive')
    except ValueError as exc:
        parser.error(str(exc))
    return args


def main(argv=None):
    args = parse_args(argv)
    # Fail before creating an output directory if the Ocean environment is missing.
    import minorminer  # noqa: F401
    import dwave_networkx  # noqa: F401
    out = args.out_dir.expanduser().resolve()
    with output_lock(out):
        manifest = prepare(out, args)
        session = dict(started_unix=time.time(), python=sys.version, executable=sys.executable,
                       platform=platform.platform(), workers=args.workers,
                       prepare_only=args.prepare_only, run_id=manifest['run_id'])
        atomic_json(out / 'sessions' / f'{time.time_ns()}_{os.getpid()}.json', session)
        print(f"Prepared {len(manifest['conditions'])} conditions, {len(manifest['instances'])} "
              f"QUBOs, {len(manifest['jobs'])} searches. Output: {out}", flush=True)
        if args.prepare_only:
            write_reports(out, manifest)
            print('Prepare-only: no embedding searches executed.', flush=True)
            return 0
        return execute(out, manifest, args.workers)


if __name__ == '__main__':
    multiprocessing.freeze_support()
    try:
        raise SystemExit(main())
    except (RuntimeError, ValueError, ImportError, importlib.metadata.PackageNotFoundError) as exc:
        print(f'ERROR: {exc}', file=sys.stderr)
        raise SystemExit(1)
