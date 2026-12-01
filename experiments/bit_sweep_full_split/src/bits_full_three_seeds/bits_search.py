"""SAQ bit-width sweep codecs (0.5, 1.5, 3, 4 bits) and first-stage search for one seed build.

Same encoder, search binary, checks and candidate parsing as quality_seeds_0930/src/codec_search.py;
only the codec plan differs (the four extra bit widths of supplementary Table S2, at the corpus's selected p).
SAQ1 and SAQ2 at the selected p already exist in that job's saq_candidates.json.
usage: bits_search.py DATASET TAG SYSTEM_SEED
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

SEEDS = Path('/encore/runs/quality_seeds_0930')
R = Path('/encore/runs/bits_full_1029')
SRC = Path('/encore/runs/eval_0916/quality_source_1789487068')
LIB = '/encore/runs/campaign_0915/codec_deps/usr/lib/x86_64-linux-gnu'
SELECTED_P = {'nq': 128, 'hotpotqa': 128, 'msmarco': 64, 'fever': 128, 'climate-fever': 64, 'dbpedia': 128}
BITS = ['0.5', '1.5', '3', '4']
FLOOR = 12 << 30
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
    ds, tag, s = sys.argv[1], sys.argv[2], int(sys.argv[3])
    prepared = SEEDS / 'work/builds' / ds / tag / 'prepared'
    out = R / 'work/bits' / ds / tag
    if (out / 'bits_search.done.json').exists():
        print('already done')
        return
    out.mkdir(parents=True, exist_ok=True)
    meta = json.loads((prepared / 'prepared.done.json').read_text())
    assert sha(SRC / 'search') == SEARCH_SHA
    encoder = SEEDS / 'bin/saq_aligned_seed'
    saq_seed = 20260915 + s - 1
    env = dict(os.environ, LD_LIBRARY_PATH=LIB, COURIER_SAQ_SEED=str(saq_seed), OMP_NUM_THREADS='4')
    codecs, cands = out / 'codecs', out / 'candidate_files'
    for d in (codecs, cands):
        shutil.rmtree(d, ignore_errors=True)
        d.mkdir()
    qids = json.loads((prepared / 'query_ids.json').read_text())
    ids = json.loads((prepared / 'doc_ids.json').read_text())
    n, nq = meta['N'], meta['NQ']
    probes = np.fromfile(prepared / 'probes.u32', dtype=np.uint32).reshape(nq, -1)
    p = SELECTED_P[ds]
    assignment = np.fromfile(prepared / 'assignment_strict_cap1.5.u32', dtype=np.uint32)
    configs, inventory, log = [], {}, (out / 'bits_search.log').open('w')

    def run(label, command):
        while shutil.disk_usage(out).free < FLOOR:
            time.sleep(60)
        t0 = time.time()
        r = subprocess.run([str(v) for v in command], env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        tail = [line for line in r.stdout.splitlines() if not line.startswith(('encoded ', 'queried '))]
        log.write(json.dumps(dict(label=label, code=r.returncode, seconds=time.time() - t0, output=tail[-20:])) + '\n')
        log.flush()
        if r.returncode:
            raise RuntimeError(f'{label} exit {r.returncode}: {tail[-5:]}')
        return tail

    for bits in BITS:
        prefix = codecs / f'strict_cap1.5__saq_b{bits}'
        res = run(f'encode_b{bits}', [encoder, 'encode', prepared, n, 768, 4096, 'strict_cap1.5', bits, prefix])
        assert f'saq_srand_seed {saq_seed}' in res, res
        info = json.loads(Path(str(prefix) + '.codec.json').read_text())
        assert info['serialized_all_bytes_equal'] and info['packed_roundtrip_mismatches'] == 0
        assert info['reloaded_estimator_max_error'] <= 1e-5 and info['N'] == n
        info.update(policy='strict_cap1.5', bits=bits, saq_srand_seed=saq_seed,
                    packed_sha256=sha(str(prefix) + '.packed.bin'), parameters_sha256=sha(str(prefix) + '.parameters.bin'))
        inventory[f'saq_b{bits}'] = info
        name = f'strict_cap1.5__saq_b{bits}__p{p}'
        target = cands / name
        run(name, [SRC / 'search', prepared, n, nq, 'strict_cap1.5', prefix, prepared / 'probes.u32', p, target])
        sm = json.loads(Path(str(target) + '.search.json').read_text())
        assert sm['failure_count'] == 0 and sm['all_wire_IDs_checked'] == n
        routed, prior = {q: [] for q in qids}, {q: math.inf for q in qids}
        with Path(str(target) + '.candidates.tsv').open() as f:
            for row in csv.DictReader(f, delimiter='\t'):
                qi, di = int(row['query_row']), int(row['document_row'])
                value = float(row['cosine_estimate'])
                q = qids[qi]
                assert math.isfinite(value) and value <= prior[q] + 1e-7
                assert assignment[di] in probes[qi, :p]
                prior[q] = value
                routed[q].append(ids[di])
        assert all(len(v) == len(set(v)) <= 256 for v in routed.values())
        configs.append(dict(name=name, policy='strict_cap1.5', selector='saq_b' + bits, p=p, routed=routed,
                            candidate_file_sha256=sha(Path(str(target) + '.candidates.tsv'))))
        Path(str(target) + '.candidates.tsv').unlink()
        Path(str(prefix) + '.packed.bin').unlink()
    save(out / 'saq_candidates_bits.json', dict(qids=qids, configs=configs))
    save(out / 'bits_search.done.json', dict(dataset=ds, tag=tag, system_seed=s, saq_srand_seed=saq_seed,
                                             encoder_sha256=sha(encoder), search_sha256=SEARCH_SHA, codecs=inventory,
                                             configs=[c['name'] for c in configs], finished=time.time()))
    print(json.dumps(dict(dataset=ds, tag=tag, configs=len(configs))), flush=True)


if __name__ == '__main__':
    main()
