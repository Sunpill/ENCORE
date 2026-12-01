"""Side-by-side padded-page geometry, LateOn vs ColBERTv2 on NQ, and an independent recomputation
of the other session's LateOn layout numbers.

The other session (lateon_pir_b_0924) owns the LateOn export and the LateOn PIR
measurement. This reads its artefacts READ-ONLY and rederives the public geometry from the raw
per-cell page counts, so its reported bucket counts are adjudicated against the primary array
rather than believed. Nothing here is written outside this session's directory.

If the other session's PIR results exist, its measured per-bucket lengths are also re-multiplied
here to check the per-search totals. Measured lengths are quoted with their source; every product
of a length and a public bucket count is labelled arithmetic.
"""
import argparse, hashlib, json, math, sys
from pathlib import Path

import numpy as np

sys.path.insert(0, '/encore/runs/pir_completion_0916/source')
from run_inspire_nq_batch import build_directory

MIB = 1 << 20
COURIER_MIB = 218.81
COURIER_STAGE1_MIB = 198.75


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda: f.read(8 << 20), b''):
            h.update(b)
    return h.hexdigest()


def public_dim0(records, width):
    limbs = (width * 8 + 14) // 15
    balanced = math.isqrt(records * limbs - 1) + 1
    target = max(2048, min(records, balanced))
    return 1 << (target - 1).bit_length()


def top_bucket(records, buckets):
    d = build_directory(records, buckets)
    i = max(range(len(d)), key=lambda k: len(d[k]))
    ids = d[i]
    del d
    return i, ids


def geometry_from_directory(directory, page_capacity, page_count, query_maxlen, cells, page_bytes,
                            probes=(1, 2, 4, 8)):
    z = np.load(directory)
    counts = z['cell_token_counts'].astype(np.int64)
    pc = z['cell_page_counts'].astype(np.int64)
    assert len(pc) == cells and int(pc.sum()) == page_count
    assert np.array_equal(pc, (counts + page_capacity - 1) // page_capacity)
    rows = []
    for probe in probes:
        upper = min(query_maxlen * probe, cells)
        batch = int(np.sort(pc)[-upper:].sum())
        buckets = math.ceil(1.5 * batch)
        idx, ids = top_bucket(page_count, buckets)
        rows.append(dict(nprobe=probe, max_selected_unique_cells=upper, fixed_page_batch=batch,
                         stage1_buckets=buckets, measured_bucket_index=idx,
                         bucket_records=len(ids), dim0=public_dim0(len(ids), page_bytes),
                         directory_sha256=hashlib.sha256(ids.tobytes()).hexdigest()))
    return rows, dict(token_count=int(counts.sum()), cell_capacity=int(counts.max()),
                      max_pages_per_cell=int(pc.max()), empty_cells=int((counts == 0).sum()))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--lateon-export', type=Path, nargs='+', required=True)
    ap.add_argument('--colbert-geometry', type=Path, required=True)
    ap.add_argument('--lateon-results', type=Path, nargs='*', default=[])
    ap.add_argument('--out', type=Path, required=True)
    a = ap.parse_args()

    colbert = json.loads(a.colbert_geometry.read_text())['report']
    out = dict(source_lateon_exports=[str(p) for p in a.lateon_export],
               source_colbert_geometry=str(a.colbert_geometry), per_nbits={})

    for path in a.lateon_export:
        m = json.loads(path.read_text())
        nb = m['nbits']
        directory = Path(m['page_directory']) if 'page_directory' in m else path.with_name('page_directory.npz')
        qmax = m.get('query_maxlen') or m['source_INPUTS']['model']['query_maxlen']
        rows, extra = geometry_from_directory(directory, m['page_capacity'], m['page_count'],
                                             qmax, m['cells'], m['page_bytes'])
        recorded = {s['nprobe']: s['fixed_page_batch'] for s in m.get('public_page_shapes', [])}
        for r in rows:
            r['recorded_fixed_page_batch'] = recorded.get(r['nprobe'])
            r['reproduces_recorded'] = (recorded[r['nprobe']] == r['fixed_page_batch']
                                        if r['nprobe'] in recorded else None)
        cb = colbert[str(nb)]
        cbrows = {s['nprobe']: s for s in cb['shapes']}
        compare = []
        for r in rows:
            c = cbrows[r['nprobe']]
            compare.append(dict(nprobe=r['nprobe'],
                                lateon_fixed_page_batch=r['fixed_page_batch'],
                                colbertv2_fixed_page_batch=c['fixed_page_batch'],
                                batch_ratio=round(r['fixed_page_batch'] / c['fixed_page_batch'], 4),
                                lateon_stage1_buckets=r['stage1_buckets'],
                                colbertv2_stage1_buckets=c['stage1_buckets'],
                                lateon_bucket_records=r['bucket_records'],
                                colbertv2_bucket_records=c['bucket_records'],
                                lateon_dim0=r['dim0'], colbertv2_dim0=c['dim0']))
        volumes = dict(
            lateon={k: {j: v[j] for j in ('records', 'record_bytes', 'bytes')}
                    for k, v in m['stores'].items()},
            colbertv2=cb['stores'],
            token_count=dict(lateon=extra['token_count'], colbertv2=cb['token_count'],
                             ratio=round(extra['token_count'] / cb['token_count'], 4)),
            page_count=dict(lateon=m['page_count'], colbertv2=cb['page_count'],
                            ratio=round(m['page_count'] / cb['page_count'], 4)),
            document_store_identical=(m['stores']['document']['records'] == cb['stores']['document']['records']
                                      and m['stores']['document']['record_bytes'] == cb['stores']['document']['record_bytes']),
            text_store_identical=(m['stores']['text']['records'] == cb['stores']['text']['records']
                                  and m['stores']['text']['record_bytes'] == cb['stores']['text']['record_bytes']))
        out['per_nbits'][nb] = dict(
            lateon=dict(cells=m['cells'], query_maxlen=qmax, page_bytes=m['page_bytes'],
                        page_capacity=m['page_capacity'], page_count=m['page_count'],
                        page_padding_bytes=m['page_padding_bytes'], shapes=rows, **extra,
                        export_manifest_sha256=sha(path),
                        page_directory=str(directory), page_directory_sha256=sha(directory)),
            colbertv2_shapes=cb['shapes'], comparison=compare, volumes=volumes,
            colbertv2_per_search_totals=cb['per_search_totals'])

    measured = {}
    for path in a.lateon_results:
        if not path.exists():
            measured[str(path)] = 'MISSING at the time this ran'
            continue
        d = json.loads(path.read_text())
        for case in d.get('cases', []):
            pb = case['results']['payload_bytes']
            measured[case['case']] = dict(
                status=case['results']['status'],
                buckets=case['planned']['buckets'], bucket=case['planned']['bucket'],
                records=case['planned']['records'], record_bytes=case['planned']['record_bytes'],
                dim0=case['planned']['dim0'],
                request=pb['request_bytes'], key=pb['key_bytes'], response=pb['response_bytes'],
                deterministic=(pb['request_bytes']['minimum'] == pb['request_bytes']['maximum']
                               and pb['response_bytes']['minimum'] == pb['response_bytes']['maximum']),
                stage_total_bytes=case['planned']['buckets'] * (int(pb['request_bytes']['mean'])
                                                                + int(pb['response_bytes']['mean'])),
                source=str(path))
    out['lateon_measured_per_bucket'] = measured

    out['labels'] = dict(
        MEASURED='the other session\'s per-bucket request/key/response byte lengths, quoted with '
                 'their source file, when present.',
        ARITHMETIC_OVER_MEASURED='every fixed_page_batch, bucket count, bucket record count, dim0 '
                                 'and MiB total here.',
        UNMEASURED='nothing in this file was executed by this session. The LateOn export and the '
                   'LateOn PIR measurement belong to lateon_pir_b_0924.')
    out['courier_reference'] = dict(full_search_MiB=COURIER_MIB, stage1_MiB=COURIER_STAGE1_MIB)
    a.out.write_text(json.dumps(out, indent=2) + '\n')
    print(json.dumps({nb: dict(comparison=v['comparison'],
                               token_ratio=v['volumes']['token_count'],
                               page_ratio=v['volumes']['page_count'],
                               document_store_identical=v['volumes']['document_store_identical'],
                               text_store_identical=v['volumes']['text_store_identical'],
                               recorded_ok=[r['reproduces_recorded'] for r in v['lateon']['shapes']])
                      for nb, v in out['per_nbits'].items()}, indent=2))


if __name__ == '__main__':
    main()
