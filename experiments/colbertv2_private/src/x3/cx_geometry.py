"""Private-retrieval geometry and per-search bytes, NQ.

Bucket rule and dim0 rule are the harness's own functions, imported from copies (hash-identical) of
  pir_completion_0916/source/run_inspire_nq_batch.py  build_directory
  pir_completion_0916/source/parallel_pir.py          public_dim0
PBC: buckets = ceil(1.5 * batch). Stage-1 batch = fixed_page_batch(nprobe=2), Stage-2 batch = R,
Stage-3 batch = topK = 10.

Per-bucket message lengths are the published MEASURED values (min == mean == max over 90 trials):
they are functions of the public shape (dim0, record width) only, so they are reused only where the
shape of this run equals the published shape. Bucket counts times lengths is ARITHMETIC.

  --reference      regress the derivation against the published ColBERTv2 geometry and compute the
                   codebook-independent Stage-2 / Stage-3 directories
  --export ...     one (run, nbits) of this job
"""
import argparse
import hashlib
import json
import math
from pathlib import Path
import sys

import numpy as np

from cx_common import RUNS_ROOT, PIR, read, save, sha

sys.path.insert(0, str(PIR))
from run_inspire_nq_batch import build_directory  # noqa: E402
from parallel_pir import public_dim0  # noqa: E402

MIB = 1 << 20
DOCUMENTS = 2681468
PUBLISHED_EXPORT = {b: RUNS_ROOT / f'pir_completion_0916/inputs/native_b{b}/EXPORT_COMPLETE.json'
                    for b in (1, 2)}
PUBLISHED_EXPORT_SHA = {1: 'a12f51439f05fbc38fa491ffac5c110418922d3dfcc8d804b3cc71ec08ae624b',
                        2: '5110744f774a108295f6c0a761daf6e061baa9e998d33487dea7f41a8b61ee21'}
PUBLISHED = dict(
    cluster={1: dict(page_count=167142, fixed_page_batch=446, buckets=669, bucket=401, records=842, dim0=2048,
                     record_bytes=65536,
                     directory_sha256='3284d3d7e0efb0b838002f64aa51af2db032cf4c7fdb4e5d89e3d5486d980992'),
             2: dict(page_count=222472, fixed_page_batch=722, buckets=1083, bucket=86, records=695, dim0=2048,
                     record_bytes=65536,
                     directory_sha256='3834f0c388f09245098b81337856a1932bb76849363a58b25b6832d4a5b16672')},
    text=dict(buckets=15, bucket=11, records=502243, dim0=32768, record_bytes=2048,
              directory_sha256='66a8290677934815cfbb45c782b4acee263334b81afa410d460934a1f0efdb41'),
    document={8192: dict(buckets=12288, bucket=8378, records=746, dim0=2048),
              256: dict(buckets=384, bucket=382, records=21277, dim0=16384,
                        directory_sha256='736ede5bcd358090e25e154911450c6701452e0d247f39f00e1981467b003183')},
    document_record_bytes={1: 6004, 2: 10804},
    totals_mib={(1, 8192): 4283.87, (2, 8192): 4638.11, (1, 256): 512.87, (2, 256): 727.61},
    stage1_mib={1: 339.73, 2: 549.96})
# measured per-bucket lengths keyed by (stage, dim0, record_bytes); sources in RECORD
MEASURED = {('cluster', 2048, 65536): dict(request=311296, key=98304, response=221184,
                                           source='client_cost_warm_v3 (20260917), R-independent'),
            ('document', 2048, 6004): dict(request=311296, key=98304, response=24576, source='client_cost_warm_v3'),
            ('document', 2048, 10804): dict(request=311296, key=98304, response=36864, source='client_cost_warm_v3'),
            ('document', 16384, 6004): dict(request=425984, key=98304, response=24576, source='colbert_r256_0923'),
            ('document', 16384, 10804): dict(request=425984, key=98304, response=36864, source='colbert_r256_0923'),
            ('text', 32768, 2048): dict(request=557056, key=98304, response=12288, source='client_cost_warm_v3')}


def geometry(records, buckets, record_bytes):
    directory = build_directory(records, buckets)
    sizes = np.array([len(d) for d in directory])
    bucket = max(range(len(directory)), key=lambda i: len(directory[i]))
    ids = directory[bucket]
    return dict(records_in_store=int(records), buckets=int(buckets), bucket=int(bucket), records=int(len(ids)),
                directory_sha256=hashlib.sha256(ids.tobytes()).hexdigest(),
                dim0=int(public_dim0(len(ids), record_bytes)), record_bytes=int(record_bytes),
                occupancy=dict(max=int(sizes.max()), min=int(sizes.min()), mean=float(sizes.mean())))


def stage_bytes(stage, g):
    key = (stage, g['dim0'], g['record_bytes'])
    if key not in MEASURED:
        return dict(shape=list(key), shape_has_published_measurement=False, label='UNMEASURED')
    m = MEASURED[key]
    total = g['buckets'] * (m['request'] + m['response'])
    return dict(shape=list(key), shape_has_published_measurement=True, request_bytes=m['request'],
                key_bytes=m['key'], response_bytes=m['response'], per_bucket_source=m['source'],
                stage_total_bytes=total, stage_total_mib=total / MIB,
                label='ARITHMETIC over MEASURED per-bucket lengths')


def fixed_batch(page_counts, query_maxlen, nprobe, cells):
    return int(np.sort(page_counts)[-min(query_maxlen * nprobe, cells):].sum())


def reference(out):
    checks, shared = [], {}
    for nbits in (1, 2):
        assert sha(PUBLISHED_EXPORT[nbits]) == PUBLISHED_EXPORT_SHA[nbits]
        m = read(PUBLISHED_EXPORT[nbits])
        d = np.load(m['page_directory'])
        counts, pages = d['cell_token_counts'].astype(np.int64), d['cell_page_counts'].astype(np.int64)
        assert np.array_equal(pages, (counts + m['page_capacity'] - 1) // m['page_capacity'])
        ref = PUBLISHED['cluster'][nbits]
        batch = fixed_batch(pages, 32, 2, m['cells'])
        g = geometry(int(pages.sum()), math.ceil(1.5 * batch), m['page_bytes'])
        ok = (int(pages.sum()) == ref['page_count'] and batch == ref['fixed_page_batch']
              and all(g[k] == ref[k] for k in ['buckets', 'bucket', 'records', 'dim0', 'directory_sha256']))
        checks.append(dict(check='published_cluster', nbits=nbits, page_count=int(pages.sum()),
                           fixed_page_batch=batch, recomputed=g, recorded=ref, reproduced=bool(ok),
                           page_capacity=m['page_capacity'], cells=m['cells'],
                           max_pages_per_cell=int(pages.max()), cell_capacity=int(counts.max())))
        assert m['stores']['document']['record_bytes'] == PUBLISHED['document_record_bytes'][nbits]
        assert m['stores']['document']['records'] == DOCUMENTS == m['documents']
    text = geometry(DOCUMENTS, math.ceil(1.5 * 10), 2048)
    ok = all(text[k] == PUBLISHED['text'][k] for k in ['buckets', 'bucket', 'records', 'dim0', 'directory_sha256'])
    checks.append(dict(check='published_text', recomputed=text, recorded=PUBLISHED['text'], reproduced=bool(ok)))
    shared['text'] = text
    shared['document'] = {}
    for R, ref in PUBLISHED['document'].items():
        for nbits in (1, 2):
            g = geometry(DOCUMENTS, math.ceil(1.5 * R), PUBLISHED['document_record_bytes'][nbits])
            ok = all(g[k] == ref[k] for k in ref)
            checks.append(dict(check='published_document', R=R, nbits=nbits, recomputed=g, recorded=ref,
                               reproduced=bool(ok)))
            shared['document'][f'R{R}_b{nbits}'] = g
    totals = {}
    for nbits in (1, 2):
        ref = PUBLISHED['cluster'][nbits]
        cluster = stage_bytes('cluster', ref)
        for R in (8192, 256):
            document = stage_bytes('document', shared['document'][f'R{R}_b{nbits}'])
            texts = stage_bytes('text', text)
            total = cluster['stage_total_bytes'] + document['stage_total_bytes'] + texts['stage_total_bytes']
            mib = round(total / MIB, 2)
            totals[f'b{nbits}_R{R}'] = dict(bytes=total, mib=mib, published=PUBLISHED['totals_mib'][(nbits, R)],
                                            reproduced=mib == PUBLISHED['totals_mib'][(nbits, R)])
        s1 = round(cluster['stage_total_bytes'] / MIB, 2)
        totals[f'b{nbits}_stage1'] = dict(bytes=cluster['stage_total_bytes'], mib=s1,
                                          published=PUBLISHED['stage1_mib'][nbits],
                                          reproduced=s1 == PUBLISHED['stage1_mib'][nbits])
    result = dict(checks=checks, shared=shared, published_totals=totals,
                  all_reproduced=all(c['reproduced'] for c in checks) and all(t['reproduced'] for t in totals.values()),
                  sources={name: sha(PIR / name) for name in ['run_inspire_nq_batch.py', 'parallel_pir.py',
                                                             'pbc_layout_audit.py']})
    assert result['all_reproduced'], result
    save(out, result)
    print(json.dumps(dict(all_reproduced=True, totals=totals), indent=1), flush=True)


def one(args):
    manifest, gate, ref = read(args.export), read(args.gate), read(args.reference_file)
    assert gate['status'] == 'PASS' and gate['export'] == str(args.export)
    assert ref['all_reproduced']
    nbits = manifest['nbits']
    d = np.load(manifest['page_directory'])
    counts, pages = d['cell_token_counts'].astype(np.int64), d['cell_page_counts'].astype(np.int64)
    assert np.array_equal(pages, (counts + manifest['page_capacity'] - 1) // manifest['page_capacity'])
    assert int(pages.sum()) == manifest['page_count'] and manifest['documents'] == DOCUMENTS
    shapes = {s['nprobe']: s for s in manifest['public_page_shapes']}
    batch = fixed_batch(pages, manifest['query_maxlen'], 2, manifest['cells'])
    assert batch == shapes[2]['fixed_page_batch']
    cluster = geometry(manifest['page_count'], math.ceil(1.5 * batch), manifest['page_bytes'])
    published = PUBLISHED['cluster'][nbits]
    width = 4 + manifest['doc_maxlen'] * manifest['native_token_bytes']
    assert width == PUBLISHED['document_record_bytes'][nbits] == manifest['stores']['document']['record_bytes']
    stages = dict(cluster=dict(geometry=cluster, **stage_bytes('cluster', cluster)))
    shape_equal = dict(cluster=[cluster['dim0'], cluster['record_bytes']] == [published['dim0'], published['record_bytes']])
    totals = {}
    for R in (8192, 256):
        g = ref['shared']['document'][f'R{R}_b{nbits}']
        assert g['records_in_store'] == manifest['documents'] and g['record_bytes'] == width
        stages[f'document_R{R}'] = dict(geometry=g, **stage_bytes('document', g),
                                       depends_on_codebook=False,
                                       why='record count = documents, record width = 4 + doc_maxlen*(4+16*nbits)')
    stages['text'] = dict(geometry=ref['shared']['text'], **stage_bytes('text', ref['shared']['text']),
                          depends_on_codebook=False, why='record count = documents, width 2048, topK = 10')
    complete = all(s['shape_has_published_measurement'] for s in stages.values())
    if complete:
        for R in (8192, 256):
            total = (stages['cluster']['stage_total_bytes'] + stages[f'document_R{R}']['stage_total_bytes']
                     + stages['text']['stage_total_bytes'])
            totals[f'R{R}'] = dict(bytes=total, mib=total / MIB)
    result = dict(dataset=manifest['dataset'], run=manifest['run'], seed=manifest['seed'], nbits=nbits,
                  nprobe=2, page_bytes=manifest['page_bytes'], page_header_bytes=8,
                  page_capacity=manifest['page_capacity'], cells=manifest['cells'],
                  token_count=manifest['token_count'], page_count=manifest['page_count'],
                  max_pages_per_cell=manifest['max_pages_per_cell'], cell_capacity=manifest['cell_capacity'],
                  nonempty_cells=manifest['nonempty_cells'],
                  page_store_bytes=manifest['stores']['cluster']['bytes'],
                  page_store_sha256=manifest['stores']['cluster']['sha256'],
                  fixed_page_batch={str(k): v['fixed_page_batch'] for k, v in shapes.items()},
                  fixed_page_batch_nprobe2=batch, stage1_buckets=cluster['buckets'],
                  stage1_bucket_records=cluster['records'], stage1_dim0=cluster['dim0'],
                  stage1_shape_equals_published=shape_equal['cluster'],
                  layout_gate=dict(status=gate['status'], file=str(args.gate), sha256=sha(args.gate),
                                   tokens_checked=gate['C_full_field']['tokens_checked'],
                                   pages_byte_compared=gate['D_recovery']['pages_byte_compared']),
                  stages=stages, totals=totals, all_shapes_have_published_measurement=complete,
                  published=dict(cluster=published, totals_mib={f'R{R}': PUBLISHED['totals_mib'][(nbits, R)]
                                                                for R in (8192, 256)},
                                 stage1_mib=PUBLISHED['stage1_mib'][nbits]),
                  codec_sha256=manifest['codec_sha256'])
    if manifest['run'] == 1:
        old = read(PUBLISHED_EXPORT[nbits])
        theirs = np.load(old['page_directory'])
        result['run1_vs_published'] = dict(
            page_store_sha256=manifest['stores']['cluster']['sha256'],
            published_page_store_sha256=old['stores']['cluster']['sha256'],
            page_store_sha256_equal=manifest['stores']['cluster']['sha256'] == old['stores']['cluster']['sha256'],
            cell_token_counts_equal=bool(np.array_equal(theirs['cell_token_counts'], counts)),
            cell_page_counts_equal=bool(np.array_equal(theirs['cell_page_counts'], pages)),
            page_count_equal=manifest['page_count'] == old['page_count'],
            codec_sha256_equal=manifest['codec_sha256'] == old['codec_sha256'])
    save(args.out, result)
    print(json.dumps({k: v for k, v in result.items() if k not in ('stages', 'published')}, indent=1), flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--reference', action='store_true')
    p.add_argument('--reference-file', type=Path)
    p.add_argument('--export', type=Path)
    p.add_argument('--gate', type=Path)
    p.add_argument('--out', type=Path, required=True)
    args = p.parse_args()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    if args.reference:
        reference(args.out)
    else:
        one(args)


if __name__ == '__main__':
    main()
