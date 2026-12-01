"""Delete the large intermediates of this job and write HASHES.txt. usage: finalize.py [--delete]"""
import hashlib
import json
import os
import sys
import time
from pathlib import Path

R = Path('/encore/runs/quality_seeds_0930')
DELETE_GLOBS = ['work/builds/*/*/prepared/assignment_*.npy', 'work/builds/*/*/prepared/qcells.npy',
                'work/builds/*/*/prepared/exact_candidates.json', 'work/builds/*/*/saq_candidates.json',
                'work/builds/*/*/codecs/*.packed.bin', 'work/gate_saq/*/*.packed.bin', 'work/gate_saq/*/*.parameters.bin']
HASH_GLOBS = ['RECORD_ko.md', 'results/**/*.json', 'results/**/*.md', 'results/**/*.gz', 'results/**/*.sqlite', 'src/*',
              'bin/BUILD.json', 'bin/saq_aligned_seed', 'bin/saq_aligned_seed.cpp', 'work/kmeans/*/KMEANS.json',
              'work/builds/*/*/prepared/prepared.done.json', 'work/builds/*/*/prepared/assignment_stats.json',
              'work/builds/*/*/codec_search.done.json', 'work/legacy_fp16/nq/COMPLETE.json', 'work/legacy_fp16/nq/CHUNKS.jsonl',
              'work/queues/*.json', 'work/queues/*.jsonl', 'work/mappings/*.json', 'work/plans/*.json', 'registry/*.md']


def sha(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(8 << 20), b''):
            h.update(block)
    return h.hexdigest()


def main():
    deleted, freed = [], 0
    if '--delete' in sys.argv:
        for pattern in DELETE_GLOBS:
            for path in sorted(R.glob(pattern)):
                if path.is_file():
                    freed += path.stat().st_size
                    deleted.append(str(path.relative_to(R)))
                    path.unlink()
        (R / 'DELETED_INTERMEDIATES.json').write_text(json.dumps(dict(files=deleted, bytes=freed, time=time.time()), indent=1))
    lines = []
    for pattern in HASH_GLOBS:
        for path in sorted(R.glob(pattern)):
            if path.is_file() and path.name != 'HASHES.txt':
                lines.append(f'{sha(path)}  {path.relative_to(R)}')
    (R / 'HASHES.txt').write_text('\n'.join(lines) + '\n')
    total = sum(f.stat().st_size for f in R.rglob('*') if f.is_file() and not f.is_symlink())
    print(json.dumps(dict(hashed=len(lines), deleted=len(deleted), freed_bytes=freed, directory_bytes=total)))


if __name__ == '__main__':
    main()
