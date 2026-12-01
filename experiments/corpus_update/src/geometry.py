"""Blast radius of one document update, derived from the actual PBC code. Read-only."""
import hashlib, json, os, sys, time
from collections import Counter
from pathlib import Path
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[k] = '4'
os.environ['CUDA_VISIBLE_DEVICES'] = ''
import numpy as np

COMMON = Path('/encore/runs/pir_completion_0916')
sys.path.insert(0, str(COMMON/'source'))
from pbc_layout_audit import h3, vector_hashes           # the deployed hash family
from run_inspire_nq_batch import build_directory          # the deployed directory builder

OUT = Path('/encore/runs/corpus_update_0924/geometry')
PREP = Path('/encore/runs/eval_0916/quality_campaign_1789487160/fresh_nq/fp32_prepared')
MANIFEST = COMMON/'inputs/saq_b2/EXPORT_COMPLETE.json'


def sha(path):
    d = hashlib.sha256()
    with open(path,'rb') as f:
        for b in iter(lambda: f.read(1<<22), b''): d.update(b)
    return d.hexdigest()


def degree_hist(records, buckets):
    """|distinct h3(r)| over all record ids -- this is the per-record blast radius."""
    hist = Counter()
    for start in range(0, records, 1<<20):
        ids = np.arange(start, min(records, start+(1<<20)), dtype=np.uint64)
        a,b,c = vector_hashes(ids, buckets)
        deg = 1 + (b!=a) + ((c!=a)&(c!=b))
        u,cnt = np.unique(deg, return_counts=True)
        hist.update({int(x):int(y) for x,y in zip(u,cnt)})
    return dict(sorted(hist.items()))


def main():
    t0 = time.time()
    exported = json.loads(MANIFEST.read_text())
    report = {'manifest': str(MANIFEST), 'manifest_sha256': sha(MANIFEST),
              'stores': {k: {kk: vv for kk, vv in v.items() if kk != 'path'} | {'path': v['path']}
                         for k, v in exported['stores'].items()},
              'layout': {k: exported[k] for k in ('layout','documents','cells','capacity',
                                                  'packed_record_bytes','policy')}}
    geo = {}
    for name, stage, batch in [('cluster_p128','cluster',128), ('text_R32','text',32),
                               ('cluster_p256','cluster',256), ('text_R256','text',256)]:
        store = exported['stores'][stage]
        n, buckets = store['records'], (3*batch+1)//2
        dirs = build_directory(n, buckets)
        sizes = np.array([len(d) for d in dirs])
        cap = int(sizes.max())
        top = int(np.argmax(sizes))
        geo[name] = dict(stage=stage, batch=batch, buckets=buckets, records=n,
            record_bytes=store['record_bytes'], cap=cap, max_bucket=top,
            min_bucket_records=int(sizes.min()), mean_bucket_records=float(sizes.mean()),
            total_copies=int(sizes.sum()), padding_slots=int(buckets*cap - sizes.sum()),
            padded_store_bytes=int(buckets*cap*store['record_bytes']),
            per_record_degree_histogram=degree_hist(n, buckets))
        del dirs
        print(name, geo[name]['buckets'], 'cap', cap, 'maxbucket', top, flush=True)
    report['pbc_geometry'] = geo

    # ---- a concrete single-document update -------------------------------------------
    assign = np.load(PREP/'assignment_strict_cap1.5.npy')
    assert assign.shape == (exported['documents'],), assign.shape
    bounds = np.load(PREP/'member_boundaries_strict_cap1.5.npy')
    sizes = np.diff(bounds).astype(np.int64)
    assert sizes.sum() == exported['documents'] and len(sizes) == exported['cells']
    cap_c = exported['capacity']
    free = cap_c - sizes
    report['cluster_occupancy'] = dict(
        L=int(len(sizes)), N=int(sizes.sum()), capacity=int(cap_c),
        min=int(sizes.min()), max=int(sizes.max()), mean=float(sizes.mean()),
        total_free_slots=int(free.sum()),
        cells_completely_full=int((free==0).sum()),
        cells_with_free_lt_10=int((free<10).sum()),
        free_percentiles={str(p): float(np.percentile(free, p))
                          for p in (0,1,5,10,25,50,75,90,95,99,100)},
        free_histogram_edges=[0,1,2,5,10,20,50,100,200,500,982],
        free_histogram=np.histogram(free, bins=[0,1,2,5,10,20,50,100,200,500,983])[0].tolist(),
        size_percentiles={str(p): float(np.percentile(sizes,p))
                          for p in (0,1,5,25,50,75,95,99,100)},
        assignment_stats_json=json.loads((PREP/'assignment_stats.json').read_text()))
    np.save(OUT/'free_slots_strict_cap1p5.npy', free.astype(np.int32))
    np.save(OUT/'cluster_sizes_strict_cap1p5.npy', sizes.astype(np.int32))

    # pick documents to update: median-size cluster, fullest cluster, and doc 0
    picks = {}
    order = np.argsort(sizes)
    for label, cell in [('doc_in_median_cell', int(order[len(order)//2])),
                        ('doc_in_fullest_cell', int(order[-1])),
                        ('doc_in_emptiest_cell', int(order[0]))]:
        members = np.nonzero(assign == cell)[0]
        picks[label] = dict(cell=cell, cell_size=int(sizes[cell]),
            example_doc_index=int(members[0]), n_members=int(len(members)))
    picks['doc_0'] = dict(cell=int(assign[0]), cell_size=int(sizes[int(assign[0])]),
                          example_doc_index=0)
    for label, p in picks.items():
        cell = p['cell']; doc = p['example_doc_index']
        p['cluster_record_id'] = cell
        p['cluster_buckets_p128'] = sorted(set(h3(cell, 192)))
        p['cluster_buckets_p256'] = sorted(set(h3(cell, 384)))
        p['text_record_id'] = doc
        p['text_buckets_R32'] = sorted(set(h3(doc, 48)))
        p['text_buckets_R256'] = sorted(set(h3(doc, 384)))
        p['blast_radius_p128_R32_buckets'] = len(p['cluster_buckets_p128']) + len(p['text_buckets_R32'])
    report['update_targets'] = picks
    report['elapsed_s'] = time.time()-t0
    report['scope'] = ('Public PBC geometry and NQ cluster occupancy only. No PIR, no crypto, '
                       'no model inference, no re-encoding. Derived from the deployed '
                       'pbc_layout_audit.h3 and run_inspire_nq_batch.build_directory.')
    (OUT/'GEOMETRY.json').write_text(json.dumps(report, indent=2))
    print(json.dumps({k:v for k,v in report.items() if k!='pbc_geometry'}, indent=1)[:4000])


if __name__ == '__main__':
    main()
