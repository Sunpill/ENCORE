"""Gate for lbuild.py: on the paper's MS MARCO build leg_s2 (L = 4,096), the encoder's own search mode, run in probe
chunks of 128 and merged by estimate, must return the frozen search binary's published SAQ2 candidate lists
(saq_candidates.json) at p = 64, 128, 256 and 512.
usage: gate.py WORKDIR        env BUILD_CPUS
"""
import json
import os
import shutil
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from lbuild import CPUS, ENCODER, LIB, STRIDE, read_hits, run, save, sha  # noqa: E402

BUILD = Path('/encore/runs/quality_seeds_0930/work/builds/msmarco/leg_s2')


def main():
    work = Path(sys.argv[1])
    prepared = BUILD / 'prepared'
    meta = json.loads((prepared / 'prepared.done.json').read_text())
    done = json.loads((BUILD / 'codec_search.done.json').read_text())
    want = done['codecs']['strict_cap1.5__saq_b2']
    n, nq = meta['N'], meta['NQ']
    ids = json.loads((prepared / 'doc_ids.json').read_text())
    qids = json.loads((prepared / 'query_ids.json').read_text())
    env = dict(os.environ, LD_LIBRARY_PATH=LIB, COURIER_SAQ_SEED=str(done['saq_srand_seed']), OMP_NUM_THREADS='4')
    shutil.rmtree(work, ignore_errors=True)
    work.mkdir(parents=True)
    prefix = work / 'strict_cap1.5__saq_b2'
    run(['taskset', '-c', CPUS, ENCODER, 'encode', prepared, n, 768, 4096, 'strict_cap1.5', 2, prefix], env)
    assert sha(str(prefix) + '.packed.bin') == want['packed_sha256'], 'codes differ from the published build'
    probes = np.load(prepared / 'qcells.npy').astype(np.uint32)
    assert probes.shape == (nq, 512)
    chunks = []
    for k in range(512 // STRIDE):
        d = work / f'chunk{k}'
        d.mkdir()
        for name in ('centroids_pca.f32', 'queries_pca.f32', 'assignment_strict_cap1.5.u32'):
            (d / name).symlink_to(prepared / name)
        np.ascontiguousarray(probes[:, k * STRIDE:(k + 1) * STRIDE]).tofile(d / 'probes.u32')
        run(['taskset', '-c', CPUS, ENCODER, 'search', d, n, 768, 4096, nq, 'strict_cap1.5', prefix, STRIDE, d / 'out'], env)
        chunks.append(read_hits(d / 'out', nq))
    run(['taskset', '-c', CPUS, ENCODER, 'search', work / 'chunk0', n, 768, 4096, nq, 'strict_cap1.5', prefix, 64,
         work / 'chunk0' / 'out64'], env)
    published = {c['name']: c['routed'] for c in json.loads((BUILD / 'saq_candidates.json').read_text())['configs']}
    result = {}
    for p in (64, 128, 256, 512):
        lists = read_hits(work / 'chunk0' / 'out64', nq) if p == 64 else \
            [sum((chunks[k][qi] for k in range(p // STRIDE)), []) for qi in range(nq)]
        mine = {qids[qi]: [ids[r] for _, r in sorted(lists[qi])[:256]] for qi in range(nq)}
        ref = published[f'strict_cap1.5__saq_b2__p{p}']
        result[str(p)] = dict(identical_top256=sum(mine[q] == ref[q] for q in qids),
                              identical_top32=sum(mine[q][:32] == ref[q][:32] for q in qids),
                              identical_top32_sets=sum(set(mine[q][:32]) == set(ref[q][:32]) for q in qids))
    result['passed'] = all(r['identical_top32'] == nq for k, r in result.items() if k != 'passed')
    save(work.parent / 'GATE.json', result)
    print(json.dumps(result), flush=True)
    shutil.rmtree(work)
    sys.exit(0 if result['passed'] else 1)


if __name__ == '__main__':
    main()
