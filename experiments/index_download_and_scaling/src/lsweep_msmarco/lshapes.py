"""InsPIRe cluster-round message sizes for MS MARCO SAQ2 at L = 4,096, 16,384 and 65,536 over lbuild.py's p grid,
by measure_shapes.py's method: the fullest PBC bucket of the L padded cluster records, random bytes of the exact record
width c*244+4, the same actor binary and dim0 rule. Per-search cluster round = buckets * (request + response).
Each case runs the real server; with ~0.1 GB buckets that is ~15 min, so only representative shapes are run
(env CASES="L:p,L:p,..."); lagg.py checks the size rule on them and applies it to the rest.
usage: lshapes.py OUTDIR        env RLIMIT_AS_GB, SERVER_CPUS, CLIENT_CPUS, CASES
"""
import json
import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, '/encore/runs/comm_allcorpora_1103/src')
import measure_shapes as ms  # noqa: E402

N, ENTRY = 8841823, 244
GRID = {4096: [64, 128, 256, 512], 16384: [64, 128, 256, 512, 1024], 65536: [64, 128, 256, 512, 1024, 2048, 4096]}


def main():
    out = Path(sys.argv[1])
    out.mkdir(parents=True, exist_ok=True)
    proof = json.loads((ms.OLD / 'client_cost_v2/compile_preflight_v1/COMPLETE.json').read_text())
    binary = Path(proof['binary'])
    assert proof['status'] == 'PASS' and ms.sha(binary) == proof['binary_sha256']
    done = set()
    if (out / 'SHAPES.jsonl').exists():
        done = {json.loads(l)['name'] for l in (out / 'SHAPES.jsonl').read_text().splitlines()}
    rng = np.random.default_rng(20261104)
    cases = [tuple(map(int, c.split(':'))) for c in os.environ['CASES'].split(',')] if os.environ.get('CASES') else \
        [(L, p) for L, grid in GRID.items() for p in grid]
    for L, p in cases:
        cap = (3 * N + 2 * L - 1) // (2 * L)
        width = cap * ENTRY + 4
        name = f'msmarco_L{L}_saq2_p{p}'
        if name in done:
            continue
        buckets, ids, sizes = ms.fullest(L, p)
        records = [rng.integers(0, 256, width, dtype=np.uint8).tobytes() for _ in ids]
        row = ms.measure(out, name, records, width, dict(corpus='msmarco', stage='cluster', bits=2, L=L, batch=p,
                         buckets=buckets, bucket_sizes=sizes, capacity=cap, entry_bytes=ENTRY, content='random'), binary)
        print(json.dumps(dict(name=name, buckets=buckets, records=row['records'], width=width, dim0=row['dim0'],
                              request=row['request'], key=row['key'], response=row['response'],
                              cluster_round_MiB=buckets * (row['request'] + row['response']) / 2**20)), flush=True)
        del records
    (out / 'DONE').write_text('done\n')


if __name__ == '__main__':
    main()
