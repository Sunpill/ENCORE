"""Regenerate the ColBERTv2 NQ reference table from primary data (no hand-typed geometry).

Stage-1 bucket counts for nprobe 1/2/4/8 come from the surviving public page directories
(inputs/native_b{1,2}/page_directory.npz). nprobe 1/2/4 reproduce the recorded fixed_page_batch
exactly, which is what licenses the nprobe=8 row. Per-bucket byte lengths are the measured
warm_v3 / colbert_r256_0923 values, reused only where dim0 and record width are identical.
"""
import json, math, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, '/encore/runs/pir_completion_0916/source')
from run_inspire_nq_batch import build_directory
from parallel_pir import public_dim0

MIB = 1 << 20
OUT = Path('../results/colbertv2_reference.json')
# measured per-bucket lengths, min==mean==max
CLUSTER = dict(request=311296, response=221184)          # dim0 2048, record 65536
TEXT = dict(request=557056, response=12288)              # dim0 32768, record 2048
DOC = {(2048, 1): dict(request=311296, response=24576),  # R=8192
       (2048, 2): dict(request=311296, response=36864),
       (16384, 1): dict(request=425984, response=24576),  # R=256
       (16384, 2): dict(request=425984, response=36864),
       # R=32: dim0 32768. request measured today on the LateOn 1-bit document store (48 buckets,
       # 164,995 records) and on the shared text store; the ColBERTv2 store has the same record
       # count and the same record width, so the public shape is the same one.
       (32768, 1): dict(request=557056, response=24576),
       (32768, 2): dict(request=557056, response=36864)}
rows, checks = [], []
for nb in (1, 2):
    m = json.load(open('/encore/runs/pir_completion_0916/inputs/native_b%d/EXPORT_COMPLETE.json' % nb))
    d = np.load(m['page_directory'])
    counts = d['cell_token_counts'].astype(np.int64)
    pc = d['cell_page_counts'].astype(np.int64)
    cap, cells, qlen, N = m['page_capacity'], m['cells'], 32, m['documents']
    assert int(pc.sum()) == m['page_count']
    assert np.array_equal(pc, (counts + cap - 1) // cap)
    recorded = {s['nprobe']: s['fixed_page_batch'] for s in m['public_page_shapes']}
    text_b = math.ceil(1.5 * 10)
    td = build_directory(N, text_b); ti = max(range(len(td)), key=lambda i: len(td[i]))
    assert public_dim0(len(td[ti]), 2048) == 32768
    text_mib = text_b * (TEXT['request'] + TEXT['response']) / MIB
    for p in (1, 2, 4, 8):
        upper = min(qlen * p, cells)
        batch = int(np.sort(pc)[-upper:].sum())
        if p in recorded:
            checks.append(dict(nbits=nb, nprobe=p, recomputed_batch=batch,
                               recorded_batch=recorded[p], equal=batch == recorded[p]))
        cb = math.ceil(1.5 * batch)
        cd = build_directory(m['page_count'], cb); ci = max(range(len(cd)), key=lambda i: len(cd[i]))
        cdim0 = public_dim0(len(cd[ci]), m['page_bytes'])
        assert cdim0 == 2048, (nb, p, cdim0)
        cluster_mib = cb * (CLUSTER['request'] + CLUSTER['response']) / MIB
        for R in (8192, 256, 32):
            db = math.ceil(1.5 * R)
            dd = build_directory(N, db); di = max(range(len(dd)), key=lambda i: len(dd[i]))
            w = m['stores']['document']['record_bytes']
            ddim0 = public_dim0(len(dd[di]), w)
            shape = DOC[(ddim0, nb)]
            doc_mib = db * (shape['request'] + shape['response']) / MIB
            rows.append(dict(nbits=nb, nprobe=p, candidates=R,
                             fixed_page_batch=batch, cluster_buckets=cb,
                             cluster_bucket_records=len(cd[ci]), cluster_dim0=cdim0,
                             document_buckets=db, document_bucket_records=len(dd[di]),
                             document_dim0=ddim0, document_record_bytes=w,
                             text_buckets=text_b,
                             cluster_mib=cluster_mib, document_mib=doc_mib, text_mib=text_mib,
                             total_mib=cluster_mib + doc_mib + text_mib,
                             published=(p == 2 and R in (8192, 256))))
for c in checks:
    assert c['equal'], c
pub = {(r['nbits'], r['candidates']): r['total_mib'] for r in rows if r['nprobe'] == 2}
expect = {(1, 8192): 4283.87, (2, 8192): 4638.11, (1, 256): 512.87, (2, 256): 727.61}
recon = {f'b{k[0]}_R{k[1]}': dict(recomputed=round(pub[k], 2), published=v,
                                  equal=round(pub[k], 2) == v) for k, v in expect.items()}
for v in recon.values():
    assert v['equal'], recon
OUT.write_text(json.dumps(dict(
    rows=rows, fixed_page_batch_checks=checks, published_total_reconstruction=recon,
    per_bucket_lengths=dict(cluster=CLUSTER, text=TEXT,
                            document={f'dim0{k[0]}_b{k[1]}': v for k, v in DOC.items()}),
    labels=dict(measured='per-bucket request/response lengths (warm_v3 and colbert_r256_0923)',
                arithmetic='bucket counts from the surviving public page directories, stage sums',
                unmeasured='ColBERTv2 nprobe 1/4/8 buckets were never executed; their per-bucket '
                           'lengths are taken from the nprobe=2 cluster measurement because dim0 '
                           '(2048) and record width (65536) are identical'),
    source='/encore/runs/pir_completion_0916/inputs/native_b{1,2}/page_directory.npz'), indent=2))
for r in rows:
    print('b%d nprobe=%d R=%-5d cluster %8.2f  document %8.2f  text %5.2f  total %9.2f MiB %s' % (
        r['nbits'], r['nprobe'], r['candidates'], r['cluster_mib'], r['document_mib'],
        r['text_mib'], r['total_mib'], 'PUBLISHED' if r['published'] else ''))
print('published totals reproduced:', json.dumps(recon))
