"""Chunk bookkeeping for the encode workers. Run --clean only when no worker of this corpus is alive."""
import argparse
import json
from pathlib import Path
import shutil
import sys

import numpy as np

RUNS = ['r1', 'r2', 'r3']


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--root', type=Path, required=True)
    p.add_argument('--clean', action='store_true')
    p.add_argument('--complete', action='store_true')
    args = p.parse_args()
    n_chunks = len(np.load(args.root / 'chunk_offsets.npy')) - 1

    def done(c):
        return all((args.root / r / 'index' / 'chunks' / f'{c:06d}' / 'WORKER_DONE.json').exists() for r in RUNS)

    finished = [c for c in range(n_chunks) if done(c)]
    report = dict(chunks=n_chunks, finished=len(finished))
    if args.clean:
        removed = 0
        for claim in sorted((args.root / 'claims').glob('*')) if (args.root / 'claims').exists() else []:
            if not done(int(claim.name)):
                claim.unlink()
                removed += 1
        partial = 0
        for r in RUNS:
            for temp in (args.root / r / 'index' / 'chunks').glob('.tmp_*'):
                shutil.rmtree(temp)
                partial += 1
        report.update(stale_claims_removed=removed, partial_directories_removed=partial)
    print(json.dumps(report), flush=True)
    if args.complete:
        sys.exit(0 if len(finished) == n_chunks else 1)


if __name__ == '__main__':
    main()
