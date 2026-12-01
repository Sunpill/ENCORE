"""R=32 bit sweep at p in {64,128} for one corpus.

Reuses the frozen quality_source (search binary, score.py, verify_results.py),
the campaign's prepared inputs and codecs, and every existing CE score cache.
New work: search cells for bits x p, one scoring pass (all R_VALUES), one audit.
"""
import argparse
import csv
import json
import math
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

SRC = Path('/encore/runs/eval_0916/quality_source_1789487068')
sys.path.insert(0, str(SRC))
from common import ENVIRONMENTS, QUALITY, R_VALUES, save, sha, source_identity  # noqa: E402

CAMPAIGN = Path('/encore/runs/eval_0916/quality_campaign_1789487160')
FOLLOWUP = Path('/encore/runs/efficient_followup_0917')
ARM = {'nq': 'fresh_nq', 'hotpotqa': 'fresh_hotpotqa', 'msmarco': 'fresh_msmarco', 'fever': 'fresh_fever',
       'climate-fever': 'fresh_climate-fever', 'dbpedia': 'fresh_dbpedia'}  # fresh_fp32 arms, as data.json sources
BITS = [0.5, 1.5, 2, 3, 4]   # saq_b1 at every p already sits in the campaign's A1 arm
PS = [64, 128]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('dataset')
    ap.add_argument('output', type=Path)
    ap.add_argument('--gpu', required=True)
    ap.add_argument('--cores', required=True)
    a = ap.parse_args()
    out = a.output
    out.mkdir(parents=True, exist_ok=False)
    arm = CAMPAIGN / ARM[a.dataset]
    prepared = arm / 'sweep_prepared'
    assert (prepared / 'prepared.done.json').exists(), prepared
    assert (SRC / 'search').exists() and (prepared / 'probes.u32').exists()
    meta = json.loads((prepared / 'prepared.done.json').read_text())
    save(out / 'IDENTITY.json', dict(**source_identity(), dataset=a.dataset, campaign_arm=str(arm), prepared=str(prepared),
                                      bits=BITS, probes=PS, R_values=list(R_VALUES), gpu=a.gpu, cores=a.cores,
                                      purpose='R=32 bit sweep at p in {64,128}; reuses campaign codecs, prepared inputs and CE caches'))
    py = str(ENVIRONMENTS / 'plir_encbench/bin/python')
    ce_py = str(ENVIRONMENTS / 'ce_eval/bin/python')
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=a.gpu, OMP_NUM_THREADS='4', RAYON_NUM_THREADS='4',
               OPENBLAS_NUM_THREADS='4', MKL_NUM_THREADS='4')
    # The search binary links libglog from the plir_encbench environment; give it that
    # loader path only, so the CE scorer keeps the untouched ce_eval environment.
    search_lib = os.environ.get('SEARCH_LD_LIBRARY_PATH', str(ENVIRONMENTS / 'plir_encbench/lib'))
    assert any(Path(d).joinpath('libglog.so.1').exists() for d in search_lib.split(':')), search_lib
    search_env = dict(env, LD_LIBRARY_PATH=search_lib + (':' + env['LD_LIBRARY_PATH'] if env.get('LD_LIBRARY_PATH') else ''))

    def run(label, command, environment=None):
        assert shutil.disk_usage(out).free > (5 << 30), 'Disk headroom below 5 GiB'
        with (out / (label + '.log')).open('w') as log:
            p = subprocess.Popen(['taskset', '-c', a.cores] + [str(x) for x in command],
                                 stdout=log, stderr=subprocess.STDOUT, env=environment or env)
            state = dict(phase=label, pid=os.getpid(), child_pid=p.pid, started=time.time(),
                         command=list(map(str, command)))
            save(out / 'STATUS.json', state)
            code = p.wait()
        state.update(exit_code=code, finished=time.time())
        with (out / 'commands.jsonl').open('a') as f:
            f.write(json.dumps(state) + '\n')
        if code:
            save(out / 'FAILURE.json', state)
            raise RuntimeError(f'{label} exit {code}')

    import numpy as np
    qids = json.loads((prepared / 'query_ids.json').read_text())
    ids = json.loads((prepared / 'doc_ids.json').read_text())
    assignment = np.fromfile(prepared / 'assignment_strict_cap1.5.u32', dtype=np.uint32)
    probes = np.load(prepared / 'qcells.npy')
    cand_dir = out / 'candidate_files'
    cand_dir.mkdir()

    def codec(bits):
        tag = f'{bits:g}'
        prefix = arm / 'codecs' / f'strict_cap1.5__saq_b{tag}'
        for suffix in ['.packed.bin', '.parameters.bin', '.codec.json']:
            assert Path(str(prefix) + suffix).exists(), str(prefix) + suffix
        return prefix, json.loads((arm / 'codecs' / f'b{tag}_INVENTORY.json').read_text())

    def search(bits, p):
        tag = f'{bits:g}'
        prefix, info = codec(bits)
        name = f'strict_cap1.5__saq_b{tag}__p{p}'
        target = cand_dir / name
        run(name, [SRC / 'search', prepared, meta['N'], meta['NQ'], 'strict_cap1.5', prefix, prepared / 'probes.u32', p, target],
            environment=search_env)
        sm = json.loads(Path(str(target) + '.search.json').read_text())
        assert sm['failure_count'] == 0 and sm['all_wire_IDs_checked'] == meta['N']
        routed = {q: [] for q in qids}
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
        assert all(len(v) == len(set(v)) <= 256 for v in routed.values())
        return dict(name=name, policy='strict_cap1.5', selector='saq_b' + tag, p=p, routed=routed, codec=info,
                    candidate_file_sha256=sha(Path(str(target) + '.candidates.tsv')))

    configs = [search(b, p) for p in PS for b in BITS]
    cands = out / 'R32_candidates.json'
    save(cands, dict(qids=qids, configs=configs))

    caches = []
    for path in [arm / 'A1/scores.sqlite', arm / 'A2/scores.sqlite',
                 FOLLOWUP / 'quality' / a.dataset / 'quality/scores.sqlite',
                 QUALITY / 'protocol_aligned/datasets' / a.dataset / 'core/scores/scores.sqlite',
                 QUALITY / 'protocol_aligned/datasets' / a.dataset / 'followup/scores/scores.sqlite',
                 QUALITY / 'probe_extension_run_20260915_180302' / a.dataset / 'scores/scores.sqlite']:
        if path.exists():
            caches.extend(['--extra-cache', path])
    run('R32', [ce_py, '-u', SRC / 'score.py', prepared, cands, out / 'R32', *caches])
    run('R32_audit', [py, SRC / 'verify_results.py', prepared, cands, out / 'R32'])
    save(out / 'COMPLETE.json', dict(status='PASS', dataset=a.dataset, cells=len(configs), finished=time.time(),
                                      results_sha256=sha(out / 'R32/results.json'),
                                      verified_sha256=sha(out / 'R32/VERIFIED.json')))
    save(out / 'STATUS.json', dict(phase='complete', updated=time.time()))


if __name__ == '__main__':
    main()
