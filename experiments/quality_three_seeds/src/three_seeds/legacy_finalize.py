"""Gate one corpus's regenerated legacy FP16 input: every chunk present and sha256-equal to the
published manifest. Writes COMPLETE.json in the format kmeans_seed.py asserts.
usage: legacy_finalize.py DATASET DIR [--quiet]      exit 0 = PASS, 3 = incomplete, 4 = mismatch
"""
import hashlib
import json
import sys
from pathlib import Path

Q = Path('/encore/runs/campaign_0915/quality')
CHUNK = 25000


def sha(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(8 << 20), b''):
            h.update(block)
    return h.hexdigest()


def main():
    ds, d = sys.argv[1], Path(sys.argv[2])
    quiet = '--quiet' in sys.argv
    man = json.loads((Q / ds / 'input_manifest.json').read_text())
    n_ch, n = len(man['chunks']), man['N']
    missing, mismatch, batches, rows = [], [], {}, 0
    for c in range(n_ch):
        path, marker = d / f'emb_{c:06d}.npy', d / f'done_{c:06d}'
        if not path.exists() or not marker.exists():
            missing.append(c)
            continue
        info = json.loads(marker.read_text())
        batches[str(c)] = info['batch']
        rows += info['rows']
    status = 'PASS' if not missing else 'INCOMPLETE'
    result = dict(dataset=ds, N=n, chunks=n_ch, rows=rows, missing=len(missing),
                  first_missing=missing[:8], batch_sizes_used=sorted(set(batches.values())),
                  batch_per_chunk=batches, verified='per-chunk sha256 == input_manifest.json at write time')
    if status == 'PASS':
        # independent re-verification of every stored file, not just the write-time check
        for c in range(n_ch):
            if sha(d / f'emb_{c:06d}.npy') != man['chunks'][c]['sha256']:
                mismatch.append(c)
        if mismatch:
            status, result['mismatch'] = 'MISMATCH', mismatch
        else:
            assert rows == n, (rows, n)
            result['reverified_all_chunks'] = True
    result['status'] = status
    result['identical_chunks'] = n_ch - len(missing) - len(mismatch)
    (d / 'COMPLETE.json').write_text(json.dumps(result, indent=1))
    if not quiet:
        print(json.dumps({k: v for k, v in result.items() if k != 'batch_per_chunk'}))
    sys.exit(0 if status == 'PASS' else (4 if mismatch else 3))


if __name__ == '__main__':
    main()
