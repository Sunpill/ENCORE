#!/usr/bin/env python3
"""Monte Carlo estimate of how often a PBC batch cannot be placed in its buckets.

Written for the artifact release; it is not part of any measured pipeline. It re-implements the model that
Supplement C.9 describes; it is NOT the script that wrote experiments/placement_audit/results/pbc_delta_sim.log
(that script is experiments/placement_audit/src/pbc_delta_sim.py and reproduces the log exactly). Standard library
only; deterministic for a given seed.

Model (default): a batch of B distinct indices, m = ceil(1.5 B) buckets, every index has three bucket choices drawn
independently and uniformly from the m buckets (coinciding choices count once). The batch is placed if a maximum
bipartite matching gives every index its own bucket among its choices; otherwise it fails (the protocol then drops
the unplaced indices and still queries every bucket).
With --hash N the choices are instead the public hash family of the measured layouts (SplitMix64 of the record id
xor three fixed seeds, mod m, as in experiments/placement_audit/src/pbc_layout_audit.py) applied to B distinct record
ids drawn uniformly from range(N): random queries under one fixed public layout.

The matching is Kuhn's algorithm: indices are inserted one at a time, each by one augmenting-path search. A batch is
placeable exactly when every insertion succeeds, so the first failed insertion ends the trial.

usage: python tools/smoke/pbc_placement_simulation.py [--trials T] [--batches 10,32,128] [--seed S] [--hash N]
"""
import argparse
import math
import random
import sys
import time
from pathlib import Path

MASK = (1 << 64) - 1
SEEDS = (0x9E3779B97F4A7C15, 0xC2B2AE3D27D4EB4F, 0x165667B19E3779F9)


def splitmix64(x):
    x = (x + SEEDS[0]) & MASK
    x = ((x ^ (x >> 30)) * 0xBF58476D1CE4E5B9) & MASK
    x = ((x ^ (x >> 27)) * 0x94D049BB133111EB) & MASK
    return x ^ (x >> 31)


def placeable(choices, m):
    """True if every index of the batch gets a distinct bucket among its choices."""
    owner = [-1] * m             # bucket -> index
    match = [-1] * len(choices)  # index -> bucket
    for v, mine in enumerate(choices):
        free = next((b for b in mine if owner[b] < 0), -1)
        if free >= 0:            # most insertions find a free bucket at once
            owner[free], match[v] = v, free
            continue
        parent, queue, seen, found, head = {}, [v], {v}, -1, 0   # breadth-first search for an augmenting path
        while head < len(queue) and found < 0:
            u = queue[head]
            head += 1
            for b in choices[u]:
                if b in parent:
                    continue
                parent[b] = u
                w = owner[b]
                if w < 0:
                    found = b
                    break
                if w not in seen:
                    seen.add(w)
                    queue.append(w)
        if found < 0:
            return False
        b = found
        while b >= 0:            # flip the path: every index on it moves to the next bucket
            u = parent[b]
            b_prev = match[u]
            owner[b], match[u] = u, b
            b = b_prev
    return True


def upper_95(k, n):
    """Exact one-sided 95% upper confidence bound on the failure probability (Clopper-Pearson)."""
    if k == 0:
        return 1 - 0.05 ** (1 / n)
    if k == n:
        return 1.0

    def cdf(p):
        lp, lq = math.log(p), math.log1p(-p)
        base = math.lgamma(n + 1)
        return sum(math.exp(base - math.lgamma(i + 1) - math.lgamma(n - i + 1) + i * lp + (n - i) * lq) for i in range(k + 1))
    lo, hi = k / n, 1.0
    for _ in range(80):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if cdf(mid) > 0.05 else (lo, mid)
    return hi


def simulate(batch, trials, seed, records=None):
    m = math.ceil(1.5 * batch)
    rng = random.Random(seed * 1000 + batch)
    rand = rng.random
    fails = 0
    for _ in range(trials):
        if records is None:
            choices = [(int(rand() * m), int(rand() * m), int(rand() * m)) for _ in range(batch)]
        else:
            choices = [tuple(splitmix64(r ^ s) % m for s in SEEDS) for r in rng.sample(range(records), batch)]
        fails += not placeable(choices, m)
    return m, fails


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--trials", type=int, default=200_000, help="trials per batch size (default 200,000: about a minute)")
    ap.add_argument("--batches", default="10,32,128", help="comma-separated batch sizes B")
    ap.add_argument("--seed", type=int, default=20260923)
    ap.add_argument("--hash", type=int, default=None, metavar="N",
                    help="use the public SplitMix64 hash family on B distinct record ids from range(N)")
    args = ap.parse_args()
    mode = "uniform random choices" if args.hash is None else f"public hash family, record ids from range({args.hash})"
    print(f"PBC placement simulation: {mode}, three choices, ceil(1.5 B) buckets, maximum matching, seed {args.seed}")
    for batch in map(int, args.batches.split(",")):
        start = time.time()
        m, fails = simulate(batch, args.trials, args.seed, args.hash)
        print(f"B={batch:4d} buckets={m:4d} trials={args.trials} failures={fails} frequency={fails / args.trials:.3e} "
              f"(one-sided 95% upper {upper_95(fails, args.trials):.1e}) [{time.time() - start:.0f}s]", flush=True)
    log = Path(__file__).resolve().parents[2] / "experiments/placement_audit/results/pbc_delta_sim.log"
    if log.exists():
        print("\nthe stored log of the run behind Supplement C.9 (a different implementation):")
        sys.stdout.write(log.read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
