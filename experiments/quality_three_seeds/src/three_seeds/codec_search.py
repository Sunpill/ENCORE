"""SAQ encoding and first-stage search for one build, as run_study.py / r32_bitsweep.py do it.

encode : bin/saq_aligned_seed (copy of protocol_aligned/saq_aligned; srand seed from COURIER_SAQ_SEED,
         20260915 + s - 1), arguments as in the campaign: encode PREPARED N 768 4096 POLICY BITS PREFIX
search : the campaign's frozen search binary, unchanged (quality_source_1789487068/search, sha256 ff431647...)
Codecs : strict_cap1.5 SAQ1, strict_cap1.5 SAQ2 at every p of the published grid; raw (nearest centroid,
         no capacity) SAQ2 at p = 64 and 128 for the unbounded control.
The packed code file is deleted after its searches; its sha256 and the parameters stay.
usage: codec_search.py BUILD_DIR SYSTEM_SEED
"""
import csv
import hashlib
import json
import math
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

R = Path('/encore/runs/quality_seeds_0930')
SRC = Path('/encore/runs/eval_0916/quality_source_1789487068')
LIB = '/encore/runs/campaign_0915/codec_deps/usr/lib/x86_64-linux-gnu'
GRID = [1, 4, 16, 32, 64, 100, 128, 256, 512]
PLAN = [('strict_cap1.5', '1', GRID), ('strict_cap1.5', '2', GRID), ('raw', '2', [64, 128])]
FLOOR = 80 << 30
SEARCH_SHA = 'ff4316475194d4f56687840d88d8191631230a99a0c978b13157a9fba6616f9b'


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(8 << 20), b''):
            h.update(block)
    return h.hexdigest()


def save(path, value):
    path = Path(path)
    tmp = path.with_name(path.name + '.tmp')
    tmp.write_text(json.dumps(value, indent=1, ensure_ascii=False), encoding='utf-8')
    tmp.replace(path)


def main():
    build, s = Path(sys.argv[1]), int(sys.argv[2])
    prepared = build / 'prepared'
    meta = json.loads((prepared / 'prepared.done.json').read_text())
    if (build / 'codec_search.done.json').exists():
        print('already done')
        return
    assert sha(SRC / 'search') == SEARCH_SHA
    encoder = R / 'bin/saq_aligned_seed'
    saq_seed = 20260915 + s - 1
    env = dict(os.environ, LD_LIBRARY_PATH=LIB, COURIER_SAQ_SEED=str(saq_seed), OMP_NUM_THREADS='4')
    codecs, cands = build / 'codecs', build / 'candidate_files'
    for d in (codecs, cands):
        shutil.rmtree(d, ignore_errors=True)
        d.mkdir()
    qids = json.loads((prepared / 'query_ids.json').read_text())
    ids = json.loads((prepared / 'doc_ids.json').read_text())
    probes = np.load(prepared / 'qcells.npy')
    n, nq = meta['N'], meta['NQ']
    configs, inventory, log = [], {}, (build / 'codec_search.log').open('w')

    def run(label, command):
        assert shutil.disk_usage(build).free > FLOOR, 'free space below the 80 GiB floor'
        t0 = time.time()
        p = subprocess.run([str(v) for v in command], env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        tail = [line for line in p.stdout.splitlines() if not line.startswith(('encoded ', 'queried '))]
        log.write(json.dumps(dict(label=label, code=p.returncode, seconds=time.time() - t0, output=tail[-20:])) + '\n')
        log.flush()
        if p.returncode:
            raise RuntimeError(f'{label} exit {p.returncode}: {tail[-5:]}')
        return tail

    for policy, bits, grid in PLAN:
        prefix = codecs / f'{policy}__saq_b{bits}'
        out = run(f'encode_{policy}_b{bits}', [encoder, 'encode', prepared, n, 768, 4096, policy, bits, prefix])
        assert f'saq_srand_seed {saq_seed}' in out, out
        info = json.loads(Path(str(prefix) + '.codec.json').read_text())
        assert info['serialized_all_bytes_equal'] and info['packed_roundtrip_mismatches'] == 0
        assert info['reloaded_estimator_max_error'] <= 1e-5 and info['N'] == n
        info.update(policy=policy, bits=bits, saq_srand_seed=saq_seed,
                    packed_sha256=sha(str(prefix) + '.packed.bin'),
                    parameters_sha256=sha(str(prefix) + '.parameters.bin'),
                    packed_file_bytes=Path(str(prefix) + '.packed.bin').stat().st_size)
        inventory[f'{policy}__saq_b{bits}'] = info
        assignment = np.fromfile(prepared / f'assignment_{policy}.u32', dtype=np.uint32)
        for p in grid:
            name = f'{policy}__saq_b{bits}__p{p}'
            target = cands / name
            run(name, [SRC / 'search', prepared, n, nq, policy, prefix, prepared / 'probes.u32', p, target])
            sm = json.loads(Path(str(target) + '.search.json').read_text())
            assert sm['failure_count'] == 0 and sm['all_wire_IDs_checked'] == n
            routed, estimate = {q: [] for q in qids}, {q: [] for q in qids}
            prior = {q: math.inf for q in qids}
            with Path(str(target) + '.candidates.tsv').open() as f:
                for row in csv.DictReader(f, delimiter='\t'):
                    qi, di = int(row['query_row']), int(row['document_row'])
                    value = float(row['cosine_estimate'])
                    q = qids[qi]
                    assert math.isfinite(value) and value <= prior[q] + 1e-7
                    assert assignment[di] in probes[qi, :p]
                    prior[q] = value
                    routed[q].append(ids[di])
                    estimate[q].append(value)
            assert all(len(v) == len(set(v)) <= 256 for v in routed.values())
            configs.append(dict(name=name, policy=policy, selector='saq_b' + bits, p=p, routed=routed,
                                candidate_file_sha256=sha(Path(str(target) + '.candidates.tsv')),
                                boundary_ties=sum(v['boundary_distance_tie'] for v in sm['queries']),
                                total_scored_pool_records=sm['total_scored_pool_records']))
            Path(str(target) + '.candidates.tsv').unlink()
        Path(str(prefix) + '.packed.bin').unlink()
    save(build / 'saq_candidates.json', dict(qids=qids, configs=configs))
    save(build / 'codec_search.done.json', dict(
        build=str(build), system_seed=s, saq_srand_seed=saq_seed, encoder=str(encoder), encoder_sha256=sha(encoder),
        search=str(SRC / 'search'), search_sha256=SEARCH_SHA, codecs=inventory, configs=[c['name'] for c in configs],
        saq_candidates_sha256=sha(build / 'saq_candidates.json'), finished=time.time()))
    print(json.dumps(dict(build=str(build), configs=len(configs), saq_seed=saq_seed)), flush=True)


if __name__ == '__main__':
    main()
