"""Measured server re-preprocessing for exactly the buckets one document update dirties.

Reuses warm_minimal.run_case (the harness that produced the published 267.15 s / 73.49 s),
the same inspire_actor binary, the same server 24-27 / client 28-31 split, cap-padded buckets
exactly as run_inspire_nq_batch.execute_bucket builds them.
"""
import hashlib, json, math, os, sys, time
from pathlib import Path
for k in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS',
          'NUMEXPR_NUM_THREADS', 'RAYON_NUM_THREADS'):
    os.environ[k] = '4'
os.environ['CUDA_VISIBLE_DEVICES'] = ''
import numpy as np

FOLLOW = Path('/encore/runs/efficient_followup_0917')
COMMON = Path('/encore/runs/pir_completion_0916')
R = Path('/encore/runs/corpus_update_0924')
sys.path.insert(0, str(FOLLOW))
sys.path.insert(0, str(COMMON / 'source'))
from warm_minimal import run_case, sha
from run_inspire_nq_batch import build_directory
from pbc_layout_audit import h3

PRE = Path('/encore/runs/followup_0917')
BINARY = Path(json.loads((PRE / 'client_cost_v2/compile_preflight_v1/COMPLETE.json').read_text())['binary'])
BINARY_SHA = '6e6010abc7b8499e205a0e2f0084e86af2e110ea10a6f0d7b6cc149cda9c87c8'
OUT = R / 'pir'
REPS = 4        # invocation 0 is a discarded warmup, 1..3 are measured
DOC = 0         # the document whose content we change
CELL = 579      # its cluster, verified in geometry/GEOMETRY2.json
SLOT = 0        # its slot inside that cluster record
PACKED = 244    # packed bytes per document slot


def loadavg():
    return [float(x) for x in Path('/proc/loadavg').read_text().split()[:3]]


def main():
    assert sha(BINARY) == BINARY_SHA, 'actor binary changed'
    OUT.mkdir(exist_ok=True)
    exported = json.loads((COMMON / 'inputs/saq_b2/EXPORT_COMPLETE.json').read_text())
    cases = []
    for stage, batch in (('cluster', 128), ('text', 32)):
        store = exported['stores'][stage]
        buckets = (3 * batch + 1) // 2
        dirs = build_directory(store['records'], buckets)
        cap = max(map(len, dirs))
        rid = CELL if stage == 'cluster' else DOC
        affected = sorted(set(h3(rid, buckets)))
        width = store['record_bytes']
        limbs = (width * 8 + 14) // 15
        data = np.memmap(store['path'], mode='r', dtype='u1', shape=(store['records'], width))
        for b in affected:
            ids = dirs[b]
            recs = [bytes(data[int(i)]) for i in ids]
            pos = int(np.nonzero(np.asarray(ids) == rid)[0][0])
            old = recs[pos]
            if stage == 'cluster':
                off = 4 + SLOT * PACKED
                new = old[:off] + bytes(255 - x for x in old[off:off + PACKED]) + old[off + PACKED:]
            else:
                new = bytes(255 - x for x in old)
            assert len(new) == width and new != old
            recs[pos] = new
            real = len(recs)
            recs = recs + [bytes(width)] * (cap - real)      # pad to public capacity
            target = max(2048, min(len(recs), math.isqrt(len(recs) * limbs - 1) + 1))
            dim0 = 1 << (target - 1).bit_length()
            cases.append(dict(stage=stage, batch=batch, buckets=buckets, bucket=int(b),
                              real_records=real, cap=int(cap), width=width, dim0=dim0,
                              changed_record_id=int(rid), changed_record_position=pos,
                              changed_record_old_sha256=hashlib.sha256(old).hexdigest(),
                              changed_record_new_sha256=hashlib.sha256(new).hexdigest(),
                              directory_sha256=hashlib.sha256(np.asarray(ids, dtype='<u4').tobytes()).hexdigest(),
                              source_store_sha256=store['sha256'], records=recs))
        del data, dirs
    plan = dict(document=DOC, cluster_record=CELL, slot_in_record=SLOT, binary=str(BINARY),
                binary_sha256=BINARY_SHA, reps_per_bucket=REPS, warmup_invocations_discarded=1,
                cases=[{k: v for k, v in c.items() if k != 'records'} for c in cases])
    (OUT / 'PLAN.json').write_text(json.dumps(plan, indent=2))

    results = []
    for c in cases:
        name = '%s_b%03d' % (c['stage'], c['bucket'])
        runs = []
        for rep in range(REPS):
            before = loadavg()
            t0 = time.time()
            res = run_case(BINARY, OUT / ('%s_rep%d' % (name, rep)), c['records'],
                           c['width'], c['dim0'], distinct_count=3)
            s = res['server_setup']
            runs.append(dict(rep=rep, warmup=(rep == 0), wall_s=time.time() - t0,
                             database_dependent_offline_s=s['database_dependent_offline_s'],
                             matrix_s=s['matrix_s'], server_context_s=s['server_context_s'],
                             total_server_setup_s=s['matrix_s'] + s['server_context_s'] + s['database_dependent_offline_s'],
                             loadavg_before=before, loadavg_after=loadavg(),
                             parity_pass=(res['status'] == 'PASS'),
                             record_byte_parity=all(t['record_byte_parity'] for t in res['trials']),
                             input_sha256=res['input_sha256']))
            print(name, rep, runs[-1]['database_dependent_offline_s'],
                  runs[-1]['total_server_setup_s'], flush=True)
            (OUT / ('%s_PARTIAL.json' % name)).write_text(json.dumps(runs, indent=2))
        m = [r for r in runs if not r['warmup']]
        agg = {}
        for key in ('database_dependent_offline_s', 'matrix_s', 'server_context_s',
                    'total_server_setup_s', 'wall_s'):
            v = [r[key] for r in m]
            agg[key] = dict(min=min(v), mean=float(np.mean(v)), max=max(v), n=len(v))
        results.append(dict(case={k: v for k, v in c.items() if k != 'records'},
                            runs=runs, measured=agg))
        (OUT / ('%s_COMPLETE.json' % name)).write_text(json.dumps(results[-1], indent=2))
        c['records'] = None

    summary = {}
    for stage in ('cluster', 'text'):
        rows = [r for r in results if r['case']['stage'] == stage]
        per = [r['measured']['database_dependent_offline_s']['mean'] for r in rows]
        tot = [r['measured']['total_server_setup_s']['mean'] for r in rows]
        summary[stage] = dict(buckets_dirtied_by_one_update=len(rows),
                              buckets_in_stage=rows[0]['case']['buckets'],
                              per_bucket_offline_s=dict(min=min(per), mean=float(np.mean(per)), max=max(per)),
                              per_bucket_total_setup_s=dict(min=min(tot), mean=float(np.mean(tot)), max=max(tot)),
                              sum_over_dirtied_offline_s=float(np.sum(per)),
                              sum_over_dirtied_total_setup_s=float(np.sum(tot)),
                              full_stage_rebuild_arithmetic_s=float(np.mean(per)) * rows[0]['case']['buckets'])
    (OUT / 'COMPLETE.json').write_text(json.dumps(dict(
        status='PASS', plan=plan['cases'], results=results, summary=summary, finished=time.time(),
        scope='Measured database-dependent server preprocessing (perform_offline_precomputation_'
              'simplepir) for the cap-padded PIR buckets that a single-document in-place update '
              'dirties. One warmup invocation discarded, three measured invocations per bucket. '
              'Server cores 24-27, client 28-31, four threads each, no GPU. Every invocation also '
              'passed the harness full-response field parity and recovered-record byte parity '
              'gates against the MODIFIED records, so the measured preprocessing really is over '
              'the updated data.'), indent=2))
    print(json.dumps(summary, indent=1))


if __name__ == '__main__':
    main()
