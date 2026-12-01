"""Derive the R=256 PIR layout and verify which stages are R-independent.

Stage-1 cluster batch = fixed_page_batch(directory, query_maxlen, nprobe) -- no R.
Stage-3 text batch = topK = 10 -- no R.
Stage-2 document batch = R.  buckets = ceil(1.5*batch) for all stages (PBC).
"""
import hashlib, json, math, sys
from pathlib import Path
import numpy as np

sys.path.insert(0, '/encore/runs/pir_completion_0916/source')
from run_inspire_nq_batch import build_directory

HERE = Path('/encore/runs/colbert_r256_0923')
WARM = Path('/encore/runs/followup_0917/client_cost_warm_v3')
BINARY = '/encore/runs/followup_0917/client_cost_v2/compile_preflight_v1/inspire_actor'

MANIFESTS = {
    1: ('/encore/runs/pir_completion_0916/inputs/native_b1/EXPORT_COMPLETE.json',
        'a12f51439f05fbc38fa491ffac5c110418922d3dfcc8d804b3cc71ec08ae624b'),
    2: ('/encore/runs/pir_completion_0916/inputs/native_b2/EXPORT_COMPLETE.json',
        '5110744f774a108295f6c0a761daf6e061baa9e998d33487dea7f41a8b61ee21'),
}
NPROBE, TOPK, R_OLD, R_NEW = 2, 10, 8192, 256


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda: f.read(8 << 20), b''):
            h.update(b)
    return h.hexdigest()


def public_dim0(records, width):
    """Verbatim from pir_completion_0916/source/parallel_pir.py"""
    limbs = (width * 8 + 14) // 15
    balanced = math.isqrt(records * limbs - 1) + 1
    target = max(2048, min(records, balanced))
    return 1 << (target - 1).bit_length()


_cache = {}


def top_bucket(records, buckets):
    if (records, buckets) not in _cache:
        d = build_directory(records, buckets)
        i = max(range(len(d)), key=lambda k: len(d[k]))
        _cache[(records, buckets)] = (i, d[i])
        del d
    return _cache[(records, buckets)]


warm = json.loads((WARM / 'PLAN.json').read_text())
recorded = {c['id']: c for c in warm['unique_cases']}

checks, cases, label_map = [], [], {}
for nbits in (1, 2):
    mpath, mhash = MANIFESTS[nbits]
    assert sha(mpath) == mhash, mpath
    m = json.loads(Path(mpath).read_text())
    assert m['nbits'] == nbits and m['documents'] == 2681468
    qmax = m['source_INPUTS']['model']['query_maxlen']
    assert qmax == 32, qmax
    page_batch = next(s['fixed_page_batch'] for s in m['public_page_shapes'] if s['nprobe'] == NPROBE)

    # ---- R-independent stages: recompute and compare against the recorded R=8192 layout
    todo = [('cluster', page_batch, 'native_b%d_p2_R8192_cluster' % nbits)]
    if nbits == 1:
        todo.append(('text', TOPK, 'native_b1_p2_R8192_text'))
    for stage, batch, rid in todo:
        meta = m['stores'][stage]
        buckets = math.ceil(1.5 * batch)
        idx, ids = top_bucket(meta['records'], buckets)
        dsha = hashlib.sha256(ids.tobytes()).hexdigest()
        dim0 = public_dim0(len(ids), meta['record_bytes'])
        old = recorded[rid]
        same = (buckets == old['buckets'] and idx == old['bucket'] and len(ids) == old['records']
                and dsha == old['directory_sha256'] and dim0 == old['dim0']
                and meta['record_bytes'] == old['record_bytes'])
        checks.append(dict(
            stage=stage, nbits=nbits,
            batch_source=('fixed_page_batch(query_maxlen=32,nprobe=2)' if stage == 'cluster' else 'topK=10'),
            batch=batch, R_enters_batch=False,
            buckets_R8192=old['buckets'], buckets_R256=buckets,
            recomputed=dict(bucket=idx, records=len(ids), directory_sha256=dsha, dim0=dim0,
                            record_bytes=meta['record_bytes']),
            recorded=dict(bucket=old['bucket'], records=old['records'],
                          directory_sha256=old['directory_sha256'], dim0=old['dim0'],
                          record_bytes=old['record_bytes']),
            identical_to_R8192=bool(same)))

    # ---- Stage-2 document: regression check at R=8192, then the new R=256 layout
    meta = m['stores']['document']
    assert Path(meta['path']).stat().st_size == meta['records'] * meta['record_bytes']
    old = recorded['native_b%d_p2_R8192_document' % nbits]

    b_old = math.ceil(1.5 * R_OLD)
    idx_o, ids_o = top_bucket(meta['records'], b_old)
    dsha_o = hashlib.sha256(ids_o.tobytes()).hexdigest()
    dim0_o = public_dim0(len(ids_o), meta['record_bytes'])
    regression = (b_old == old['buckets'] and idx_o == old['bucket'] and len(ids_o) == old['records']
                  and dsha_o == old['directory_sha256'] and dim0_o == old['dim0'])
    assert regression, ('R=8192 document layout regression', nbits, idx_o, len(ids_o), dsha_o, dim0_o)

    b_new = math.ceil(1.5 * R_NEW)
    idx_n, ids_n = top_bucket(meta['records'], b_new)
    cap = len(ids_n)
    dim0_n = public_dim0(cap, meta['record_bytes'])
    data = np.memmap(meta['path'], dtype=np.uint8, mode='r', shape=(meta['records'], meta['record_bytes']))
    h = hashlib.sha256()
    for i in ids_n:
        h.update(bytes(data[int(i)]))
    sel = h.hexdigest()
    del data

    checks.append(dict(
        stage='document', nbits=nbits, batch_source='candidate budget R', R_enters_batch=True,
        buckets_R8192=b_old, buckets_R256=b_new,
        R8192_regression_reproduced=bool(regression),
        R8192=dict(bucket=idx_o, records=len(ids_o), dim0=dim0_o),
        R256=dict(bucket=idx_n, records=cap, dim0=dim0_n),
        records_per_bucket_ratio=round(cap / len(ids_o), 4),
        identical_to_R8192=False))

    st = Path(meta['path']).stat()
    cid = 'native_b%d_p2_R256_document' % nbits
    cases.append(dict(
        id=cid, labels=[cid], stage='document', manifest=mpath, manifest_sha256=mhash,
        store_path=meta['path'], store_recorded_sha256=meta['sha256'], full_store_rehashed=False,
        selected_input_sha256=sel,
        directory_sha256=hashlib.sha256(ids_n.tobytes()).hexdigest(),
        buckets=b_new, bucket=idx_n, records=cap, record_bytes=meta['record_bytes'],
        dim0=dim0_n, distinct_targets=30, repetitions=3, excluded_warmups=1,
        system='native_b%d' % nbits, nprobe=NPROBE, candidates=R_NEW,
        source_store_stat=dict(bytes=st.st_size, mtime_ns=st.st_mtime_ns)))
    label_map[cid] = cid

plan = dict(
    unique_cases=cases, label_mapping=label_map,
    manifest_hashes=dict(MANIFESTS.values()),
    binary=BINARY, binary_sha256=sha(BINARY),
    actor_source_sha256=sha(HERE / 'inspire_actor.rs'),
    source_hashes=dict((str(HERE / n), sha(HERE / n)) for n in
                       ['run_actor_bench.py', 'memory_monitor.py', 'inspire_actor.rs']),
    status='PLANNED', full_database_executed=False, neural_models_included=False,
    scope='R=256 Stage-2 document per-bucket warm PIR measurement only. Stage-1 cluster and '
          'Stage-3 text are R-independent and their existing R=8192 measurements are reused.')
(HERE / 'PLAN.json').write_text(json.dumps(plan, indent=2) + '\n')
(HERE / 'LAYOUT_CHECKS.json').write_text(json.dumps(dict(
    checks=checks, nprobe=NPROBE, topK=TOPK, query_maxlen=32, R_old=R_OLD, R_new=R_NEW,
    pbc_rule='buckets = ceil(1.5*batch)',
    dim0_rule='parallel_pir.public_dim0 (verbatim)'), indent=2) + '\n')
print(json.dumps(dict(
    checks=checks,
    cases=[dict((k, c[k]) for k in ['id', 'buckets', 'bucket', 'records', 'record_bytes', 'dim0']) for c in cases]),
    indent=2))
