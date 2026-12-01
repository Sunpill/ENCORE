"""Bucket occupancy histogram + when does an INSERTION raise the public capacity cap?"""
import json, os, sys
from pathlib import Path
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'): os.environ[k]='4'
os.environ['CUDA_VISIBLE_DEVICES']=''
import numpy as np
COMMON = Path('/encore/runs/pir_completion_0916')
sys.path.insert(0, str(COMMON/'source'))
from pbc_layout_audit import h3
from run_inspire_nq_batch import build_directory
OUT = Path('/encore/runs/corpus_update_0924/geometry')
PREP = Path('/encore/runs/eval_0916/quality_campaign_1789487160/fresh_nq/fp32_prepared')
exported = json.loads((COMMON/'inputs/saq_b2/EXPORT_COMPLETE.json').read_text())

rep = {}
for name, stage, batch in [('cluster_p128','cluster',128), ('text_R32','text',32)]:
    store = exported['stores'][stage]
    n, buckets = store['records'], (3*batch+1)//2
    sizes = np.array([len(d) for d in build_directory(n, buckets)])
    cap = int(sizes.max())
    at_cap = int((sizes == cap).sum())
    rep[name] = dict(buckets=buckets, records=n, cap=cap, buckets_at_cap=at_cap,
        second_highest=int(np.sort(sizes)[-2]), occupancy_sorted_desc=sizes[np.argsort(-sizes)].tolist(),
        prob_one_insertion_raises_cap_if_3_distinct=3.0*at_cap/buckets,
        note=('One new record id lands in 3 distinct buckets. cap rises iff one of them is '
              'currently at cap. If cap rises every bucket of that stage changes padded size '
              'and must be re-preprocessed.'))

# Empirical: append record ids N, N+1, ... and watch cap
for name, stage, batch, steps in [('cluster_p128','cluster',128,256), ('text_R32','text',32,256)]:
    store = exported['stores'][stage]
    n, buckets = store['records'], (3*batch+1)//2
    sizes = np.array([len(d) for d in build_directory(n, buckets)], dtype=np.int64)
    cap = int(sizes.max()); rises = 0; caps=[cap]
    for r in range(n, n+steps):
        for b in set(h3(r, buckets)):
            sizes[b] += 1
        newcap = int(sizes.max())
        if newcap > cap: rises += 1; cap = newcap
        caps.append(cap)
    rep[name]['empirical_insertions'] = steps
    rep[name]['empirical_cap_rises'] = rises
    rep[name]['empirical_cap_after'] = cap
    rep[name]['empirical_fraction_of_insertions_that_rebuild_whole_stage'] = rises/steps

# cluster record layout: where does one document live inside its cluster record?
assign = np.load(PREP/'assignment_strict_cap1.5.npy').astype(np.int64)
order = np.load(PREP/'member_order_strict_cap1.5.npy')
bounds = np.load(PREP/'member_boundaries_strict_cap1.5.npy')
cluster = np.memmap(exported['stores']['cluster']['path'], dtype=np.uint8, mode='r',
                    shape=(4096, exported['stores']['cluster']['record_bytes']))
head = {str(c): int(np.frombuffer(bytes(cluster[c][:4]), dtype='<u4')[0]) for c in (0,1,579,2552)}
cell0 = int(assign[0])
members = order[bounds[cell0]:bounds[cell0+1]]
rep['record_layout'] = dict(capacity=exported['capacity'],
    packed_record_bytes=exported['packed_record_bytes'],
    header_u32_first_four_cells=head,
    cell_sizes_for_those={str(c): int(bounds[c+1]-bounds[c]) for c in (0,1,579,2552)},
    doc0_cell=cell0, doc0_slot=int(np.nonzero(members == 0)[0][0]),
    check_4_plus_cap_times_width=4 + exported['capacity']*exported['packed_record_bytes'],
    record_bytes=exported['stores']['cluster']['record_bytes'])
(OUT/'GEOMETRY2.json').write_text(json.dumps(rep, indent=2))
for k,v in rep.items():
    print(k, json.dumps({kk:vv for kk,vv in v.items() if kk!='occupancy_sorted_desc'}, indent=1) if isinstance(v,dict) else v)
