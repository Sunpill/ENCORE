"""Derive the PBC bucket geometry for every stage/budget and emit the measurement plan.

Bucket rule and dim0 rule are the harness's own, imported (not re-implemented) from
  pir_completion_0916/source/run_inspire_nq_batch.py  build_directory
  pir_completion_0916/source/parallel_pir.py          public_dim0

LAYOUT_CHECKS.json additionally regression-tests this derivation path against the published
ColBERTv2 numbers, and proves whether LateOn's Stage-2/Stage-3 directories are bit-identical to
ColBERTv2's (same corpus size, same record widths) instead of assuming it.
"""
import argparse
import hashlib
import json
import math
from pathlib import Path
import sys

import numpy as np

COMMON = Path('/encore/runs/pir_completion_0916')
sys.path.insert(0, str(COMMON / 'source'))
from run_inspire_nq_batch import build_directory  # noqa: E402
from parallel_pir import public_dim0  # noqa: E402

from lateon_common import save, sha  # noqa: E402

BINARY = Path('/encore/runs/followup_0917/'
              'client_cost_v2/compile_preflight_v1/inspire_actor')

# Published ColBERTv2 NQ values to regress the derivation path against
# (colbert_r256_0923/{RECORD_ko.md,LAYOUT_CHECKS.json}; warm_v3 for the reused stages).
COLBERT = dict(
    documents=2681468,
    cluster={1: dict(buckets=669, bucket=401, records=842, dim0=2048, record_bytes=65536,
                     directory_sha256='3284d3d7e0efb0b838002f64aa51af2db032cf4c7fdb4e5d89e3d5486d980992',
                     page_count=167142, fixed_page_batch=446),
             2: dict(buckets=1083, bucket=86, records=695, dim0=2048, record_bytes=65536,
                     directory_sha256='3834f0c388f09245098b81337856a1932bb76849363a58b25b6832d4a5b16672',
                     page_count=222472, fixed_page_batch=722)},
    text=dict(buckets=15, bucket=11, records=502243, dim0=32768, record_bytes=2048,
              directory_sha256='66a8290677934815cfbb45c782b4acee263334b81afa410d460934a1f0efdb41'),
    document={8192: dict(buckets=12288, bucket=8378, records=746, dim0=2048),
              256: dict(buckets=384, bucket=382, records=21277, dim0=16384,
                        directory_sha256='736ede5bcd358090e25e154911450c6701452e0d247f39f00e1981467b003183')},
    # measured per-bucket byte lengths, min==mean==max
    measured={('cluster', 1): dict(request=311296, key=98304, response=221184, source='warm_v3 R=8192'),
              ('cluster', 2): dict(request=311296, key=98304, response=221184, source='warm_v3 R=8192'),
              ('text', 1): dict(request=557056, key=98304, response=12288, source='warm_v3 R=8192'),
              ('document8192', 1): dict(request=311296, key=98304, response=24576, source='warm_v3 R=8192'),
              ('document8192', 2): dict(request=311296, key=98304, response=36864, source='warm_v3 R=8192'),
              ('document256', 1): dict(request=425984, key=98304, response=24576, source='colbert_r256_0923'),
              ('document256', 2): dict(request=425984, key=98304, response=36864, source='colbert_r256_0923')})


def geometry(records, buckets, record_bytes):
    dirs = build_directory(records, buckets)
    sizes = [len(d) for d in dirs]
    bucket = max(range(len(dirs)), key=lambda i: len(dirs[i]))
    ids = dirs[bucket]
    return dict(buckets=buckets, bucket=bucket, records=len(ids),
                directory_sha256=hashlib.sha256(ids.tobytes()).hexdigest(),
                dim0=public_dim0(len(ids), record_bytes), record_bytes=record_bytes,
                occupancy=dict(max=int(max(sizes)), min=int(min(sizes)),
                               mean=float(np.mean(sizes)))), ids


def selected_hash(path, records, record_bytes, ids):
    data = np.memmap(path, dtype=np.uint8, mode='r', shape=(records, record_bytes))
    digest = hashlib.sha256()
    for i in ids:
        digest.update(bytes(data[int(i)]))
    del data
    return digest.hexdigest()


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--export', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--nprobes', type=int, nargs='+', default=[2, 8])
    p.add_argument('--budgets', type=int, nargs='+', default=[8192, 256, 32])
    p.add_argument('--topk', type=int, default=10)
    p.add_argument('--with-text', action='store_true')
    p.add_argument('--stages', nargs='+', default=['cluster', 'document'])
    p.add_argument('--checks-only', action='store_true')
    p.add_argument('--id-prefix', default='lateon')
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    manifest = json.loads(args.export.read_text())
    nbits = manifest['nbits']
    shapes = {s['nprobe']: s for s in manifest['public_page_shapes']}
    cases, checks = [], []

    # --- regression: reproduce the published ColBERTv2 geometry with this same code path -------
    ref = COLBERT['cluster'][nbits]
    g, _ = geometry(ref['page_count'], ref['buckets'], ref['record_bytes'])
    checks.append(dict(check='colbertv2_cluster_regression', nbits=nbits,
                       recomputed={k: g[k] for k in ['buckets', 'bucket', 'records', 'dim0', 'directory_sha256']},
                       recorded={k: ref[k] for k in ['buckets', 'bucket', 'records', 'dim0', 'directory_sha256']},
                       reproduced=all(g[k] == ref[k] for k in ['bucket', 'records', 'dim0', 'directory_sha256'])))
    g, _ = geometry(COLBERT['documents'], COLBERT['text']['buckets'], COLBERT['text']['record_bytes'])
    checks.append(dict(check='colbertv2_text_regression',
                       recomputed={k: g[k] for k in ['buckets', 'bucket', 'records', 'dim0', 'directory_sha256']},
                       recorded={k: COLBERT['text'][k] for k in ['buckets', 'bucket', 'records', 'dim0', 'directory_sha256']},
                       reproduced=all(g[k] == COLBERT['text'][k] for k in ['bucket', 'records', 'dim0', 'directory_sha256'])))
    doc_bytes = manifest['stores']['document']['record_bytes'] if 'document' in manifest['stores'] \
        else 4 + manifest['doc_maxlen'] * manifest['native_token_bytes']
    for R, rec in COLBERT['document'].items():
        g, _ = geometry(COLBERT['documents'], rec['buckets'], doc_bytes)
        item = dict(check='colbertv2_document_regression', R=R, nbits=nbits,
                    recomputed={k: g[k] for k in ['buckets', 'bucket', 'records', 'dim0', 'directory_sha256']},
                    recorded={k: v for k, v in rec.items()},
                    reproduced=all(g[k] == rec[k] for k in ['bucket', 'records', 'dim0']))
        if 'directory_sha256' in rec:
            item['directory_sha256_equal'] = g['directory_sha256'] == rec['directory_sha256']
        checks.append(item)

    # --- LateOn cases -------------------------------------------------------------------------
    plan_sources = {}
    for name in ['run_actor_bench.py', 'memory_monitor.py', 'inspire_actor.rs']:
        plan_sources[str(Path(__file__).with_name(name))] = sha(Path(__file__).with_name(name))
    for stage_name, store_key, budgets in [('cluster', 'cluster', args.nprobes),
                                           ('document', 'document', args.budgets),
                                           ('text', 'text', [args.topk] if args.with_text else [])]:
        if stage_name not in args.stages and stage_name != 'text':
            continue
        if stage_name == 'text' and not args.with_text:
            continue
        if store_key not in manifest['stores']:
            continue
        store = manifest['stores'][store_key]
        for budget in budgets:
            if stage_name == 'cluster':
                batch = shapes[budget]['fixed_page_batch']
                label = f'{args.id_prefix}_b{nbits}_p{budget}_cluster'
                extra = dict(nprobe=budget, fixed_page_batch=batch,
                             max_selected_unique_cells=shapes[budget]['max_selected_unique_cells'],
                             batch_source='public fixed_page_batch(query_maxlen, nprobe)')
            elif stage_name == 'document':
                batch = budget
                label = f'{args.id_prefix}_b{nbits}_R{budget}_document'
                extra = dict(candidates=budget, batch_source='candidate budget R')
            else:
                batch = budget
                label = f'{args.id_prefix}_b{nbits}_K{budget}_text'
                extra = dict(topK=budget, batch_source='topK')
            buckets = math.ceil(1.5 * batch)
            g, ids = geometry(store['records'], buckets, store['record_bytes'])
            entry = dict(id=label, labels=[label], stage=store_key,
                         manifest=str(args.export), manifest_sha256=sha(args.export),
                         store_path=store['path'], store_recorded_sha256=store['sha256'],
                         full_store_rehashed=False,
                         buckets=buckets, bucket=g['bucket'], records=g['records'],
                         record_bytes=store['record_bytes'], dim0=g['dim0'],
                         directory_sha256=g['directory_sha256'], occupancy=g['occupancy'],
                         pbc_batch=batch, pbc_rule='buckets = ceil(1.5 * batch)',
                         dim0_rule='parallel_pir.public_dim0(bucket_records, record_bytes)',
                         distinct_targets=30, repetitions=3, excluded_warmups=1,
                         system=f'{args.id_prefix}_b{nbits}', nbits=nbits, **extra)
            if not args.checks_only:
                entry['selected_input_sha256'] = selected_hash(store['path'], store['records'],
                                                               store['record_bytes'], ids)
            entry['source_store_stat'] = dict(bytes=Path(store['path']).stat().st_size,
                                              mtime_ns=Path(store['path']).stat().st_mtime_ns)
            cases.append(entry)
            print(json.dumps({k: entry[k] for k in ['id', 'buckets', 'bucket', 'records',
                                                    'record_bytes', 'dim0', 'pbc_batch']}), flush=True)

    # --- is LateOn's Stage-2/3 layout bit-identical to ColBERTv2's? ----------------------------
    for entry in cases:
        if entry['stage'] == 'document' and entry.get('candidates') in COLBERT['document']:
            rec = COLBERT['document'][entry['candidates']]
            checks.append(dict(check='lateon_document_identical_to_colbertv2', R=entry['candidates'],
                               nbits=nbits, lateon={k: entry[k] for k in ['buckets', 'bucket', 'records', 'dim0']},
                               colbertv2={k: rec[k] for k in ['buckets', 'bucket', 'records', 'dim0']},
                               identical=all(entry[k] == rec[k] for k in ['buckets', 'bucket', 'records', 'dim0']),
                               reason='same corpus document count and same record width'))
        if entry['stage'] == 'text':
            checks.append(dict(check='lateon_text_identical_to_colbertv2',
                               lateon={k: entry[k] for k in ['buckets', 'bucket', 'records', 'dim0', 'directory_sha256']},
                               colbertv2={k: COLBERT['text'][k] for k in ['buckets', 'bucket', 'records', 'dim0', 'directory_sha256']},
                               identical=entry['directory_sha256'] == COLBERT['text']['directory_sha256']))

    save(args.out / 'LAYOUT_CHECKS.json', dict(checks=checks, nbits=nbits,
         pbc_rule='buckets = ceil(1.5*batch)', dim0_rule='parallel_pir.public_dim0 (imported)',
         query_maxlen=manifest['query_maxlen'], topK=args.topk,
         public_page_shapes=manifest['public_page_shapes'],
         page_geometry={k: manifest[k] for k in ['page_bytes', 'page_header_bytes', 'page_capacity',
                                                 'page_count', 'cells', 'cell_capacity',
                                                 'max_pages_per_cell', 'min_pages_per_cell',
                                                 'nonempty_cells', 'token_count', 'documents',
                                                 'page_padding_bytes']}))
    for c in checks:
        for key in ['reproduced', 'identical', 'directory_sha256_equal']:
            if key in c:
                assert c[key], c
    if args.checks_only:
        print(json.dumps(dict(checks_only=True, checks=len(checks))))
        return
    save(args.out / 'PLAN.json', dict(unique_cases=cases,
         label_mapping={c['id']: c['id'] for c in cases},
         manifest_hashes={str(args.export): sha(args.export)},
         binary=str(BINARY), binary_sha256=sha(BINARY),
         actor_source_sha256=sha(Path(__file__).with_name('inspire_actor.rs')),
         source_hashes=plan_sources, status='PLANNED', full_database_executed=False,
         neural_models_included=False,
         scope=f'LateOn NQ nbits={nbits}: per-bucket warm PIR measurement for the padded 64 KiB '
               f'page layout. One maximum-occupancy bucket per distinct public shape.'))
    print(json.dumps(dict(cases=len(cases), checks=len(checks))))


if __name__ == '__main__':
    main()
