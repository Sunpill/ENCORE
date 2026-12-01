"""Correctness gate for the released RAGtime Piano backend.

The client's own verification is commented out (client_new.go around line 1053), so this builds a
database whose contents we know, asks for a list of indices, and checks every recovered entry
against the source. It also records the epoch budget the client computes for that database size.

Usage:
  python ragtime_gate.py make   <dir> <n> <k>   # write db, input list and expectations
  python ragtime_gate.py verify <dir>           # parse the client log and compare
"""
import json, random, sys
from pathlib import Path

SEP = chr(31)
RECORD_CHARS = 64


def record_text(i):
    return ('idx%06d:' % i) + ('%048d' % (i * 7919 % 10 ** 48))[:RECORD_CHARS - 11]


def make(directory, n, k):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / 'db.txt').open('w', encoding='ascii') as f:
        for i in range(n):
            f.write(record_text(i) + SEP)
    rng = random.Random(20260923)
    wanted = sorted(rng.sample(range(n), k))
    # The file name must not contain "top_k_results" or "pir_input": that keeps the client on the
    # path where centroid_indices are used directly as record indices.
    (directory / 'gate_list.json').write_text(json.dumps({
        'top_k': k, 'distances': [0.0] * k, 'centroid_indices': wanted,
        'min_distance': 0, 'max_distance': 0, 'mean_distance': 0}))
    (directory / 'expected.json').write_text(json.dumps(
        {str(i): record_text(i) for i in wanted}, indent=1))
    import math
    print(json.dumps(dict(n=n, k=k, db_bytes=(directory / 'db.txt').stat().st_size,
                          epoch_query_budget=int(math.sqrt(n) * math.log(n)),
                          entry_bytes=8192, padded_db_bytes=n * 8192), indent=1))


def verify(directory):
    directory = Path(directory)
    expected = json.loads((directory / 'expected.json').read_text())
    log = (directory / 'client.log').read_text(encoding='utf-8', errors='replace')
    seen, mismatch = {}, []
    marker = 'Final query result at index '
    for line in log.splitlines():
        at = line.find(marker)
        if at < 0:
            continue
        rest = line[at + len(marker):]
        index, _, value = rest.partition(': ')
        seen[index.strip()] = value
    for index, text in expected.items():
        if index not in seen:
            mismatch.append((index, 'MISSING', ''))
            continue
        got = seen[index][:len(text)]
        if got != text:
            mismatch.append((index, text, got))
    result = dict(requested=len(expected), recovered=len(seen),
                  matched=len(expected) - len(mismatch), mismatches=mismatch[:10],
                  extra_indices=sorted(set(seen) - set(expected))[:10])
    (directory / 'GATE.json').write_text(json.dumps(result, indent=1))
    print(json.dumps({k: v for k, v in result.items() if k != 'mismatches'}, indent=1))
    if mismatch:
        print('first mismatches:', json.dumps(mismatch[:3], indent=1))
    return 0 if not mismatch and len(seen) >= len(expected) else 1


if __name__ == '__main__':
    if sys.argv[1] == 'make':
        make(sys.argv[2], int(sys.argv[3]), int(sys.argv[4]))
    else:
        sys.exit(verify(sys.argv[2]))
