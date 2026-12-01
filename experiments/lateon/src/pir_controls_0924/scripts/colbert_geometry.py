"""ColBERTv2's padded page geometry at nprobe 1, 2, 4 and 8, from its own surviving directory.

Why: the published ColBERTv2 private late-interaction cost (4283.87 / 4638.11 MiB at R=8192,
512.87 / 727.61 at R=256) is at nprobe=2, the Stanford PLAID setting. PyLate's FastPlaid backend,
which is how LateOn is actually run, defaults to n_ivf_probe=8 and n_full_scores=8192
(pylate/indexes/plaid.py:141-142). So 'each model at its own setting' and 'both models at a
matched setting' are different comparisons, and only the second one exists in the paper today.
Stage-1 is the only R-independent stage and the only stage where nprobe enters, so its bucket
count at nprobe=8 is what is missing.

Everything here is arithmetic over data that was already measured:
  cell_page_counts in page_directory.npz is the public per-cell page count of the exported store
  (its sum is the recorded page_count, asserted below);
  fixed_page_batch(nprobe) = sum of the largest min(query_maxlen*nprobe, cells) of those counts;
  buckets = ceil(1.5*batch); the maximum-occupancy bucket and dim0 come from the same
  build_directory / public_dim0 the harness uses.
No new PIR bytes are measured here. Where a per-bucket length is used it is the length MEASURED
in client_cost_warm_v3 for this exact stage, record width and dim0, and it is labelled as reused.
"""
import hashlib, json, math, sys
from pathlib import Path

import numpy as np

sys.path.insert(0, '/encore/runs/pir_completion_0916/source')
from run_inspire_nq_batch import build_directory

OUT = Path('/encore/runs/lateon_pir_0924/results/colbertv2_geometry.json')
INPUTS = {1: '/encore/runs/pir_completion_0916/inputs/native_b1',
          2: '/encore/runs/pir_completion_0916/inputs/native_b2'}
# MEASURED per-bucket lengths, client_cost_warm_v3 (cluster, text) and colbert_r256_0923.
MEASURED_CLUSTER = dict(request=311296, key=98304, response=221184, dim0=2048, record_bytes=65536,
                        source='client_cost_warm_v3 cluster stage; identical at nbits 1 (842 '
                               'records) and nbits 2 (695 records), i.e. invariant in the bucket '
                               'record count at fixed dim0 and record width')
MEASURED_TEXT = dict(request=557056, key=98304, response=12288, buckets=15, dim0=32768,
                     source='client_cost_warm_v3 text stage')
MEASURED_DOCUMENT = {(1, 8192): dict(request=311296, response=24576, buckets=12288, dim0=2048),
                     (2, 8192): dict(request=311296, response=36864, buckets=12288, dim0=2048),
                     (1, 256): dict(request=425984, response=24576, buckets=384, dim0=16384),
                     (2, 256): dict(request=425984, response=36864, buckets=384, dim0=16384)}
PUBLISHED_TOTAL_MIB = {(1, 8192): 4283.87, (2, 8192): 4638.11, (1, 256): 512.87, (2, 256): 727.61}
MIB = 1 << 20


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


report = {}
for nbits, folder in INPUTS.items():
    folder = Path(folder)
    manifest = json.loads((folder / 'EXPORT_COMPLETE.json').read_text())
    directory = folder / 'page_directory.npz'
    counts = np.load(directory)['cell_token_counts'].astype(np.int64)
    page_counts = np.load(directory)['cell_page_counts'].astype(np.int64)
    cells = manifest['cells']
    qmax = manifest['source_INPUTS']['model']['query_maxlen']
    assert len(page_counts) == cells
    assert int(page_counts.sum()) == manifest['page_count']
    assert int(counts.sum()) == manifest['token_count']
    assert np.array_equal(page_counts, (counts + manifest['page_capacity'] - 1) // manifest['page_capacity'])
    recorded = {s['nprobe']: s['fixed_page_batch'] for s in manifest['public_page_shapes']}

    shapes = []
    for probe in (1, 2, 4, 8):
        upper = min(qmax * probe, cells)
        batch = int(np.sort(page_counts)[-upper:].sum())
        buckets = math.ceil(1.5 * batch)
        idx, ids = top_bucket(manifest['page_count'], buckets)
        dim0 = public_dim0(len(ids), manifest['page_bytes'])
        row = dict(nprobe=probe, max_selected_unique_cells=upper, fixed_page_batch=batch,
                   recorded_fixed_page_batch=recorded.get(probe),
                   reproduces_recorded=(recorded.get(probe) == batch if probe in recorded else None),
                   stage1_buckets=buckets, measured_bucket_index=idx, bucket_records=len(ids),
                   directory_sha256=hashlib.sha256(ids.tobytes()).hexdigest(), dim0=dim0,
                   dim0_equals_measured_case=(dim0 == MEASURED_CLUSTER['dim0']))
        row['stage1_bytes'] = buckets * (MEASURED_CLUSTER['request'] + MEASURED_CLUSTER['response'])
        row['stage1_MiB'] = round(row['stage1_bytes'] / MIB, 2)
        shapes.append(row)

    totals = {}
    for (nb, r), doc in MEASURED_DOCUMENT.items():
        if nb != nbits:
            continue
        for row in shapes:
            total = (row['stage1_bytes']
                     + doc['buckets'] * (doc['request'] + doc['response'])
                     + MEASURED_TEXT['buckets'] * (MEASURED_TEXT['request'] + MEASURED_TEXT['response']))
            key = 'p%d_R%d' % (row['nprobe'], r)
            totals[key] = dict(nprobe=row['nprobe'], candidates=r, bytes=total,
                               MiB=round(total / MIB, 2),
                               stage1_MiB=row['stage1_MiB'],
                               stage2_MiB=round(doc['buckets'] * (doc['request'] + doc['response']) / MIB, 2),
                               stage3_MiB=round(MEASURED_TEXT['buckets'] * (MEASURED_TEXT['request'] + MEASURED_TEXT['response']) / MIB, 2),
                               published_MiB=PUBLISHED_TOTAL_MIB.get((nb, r)) if row['nprobe'] == 2 else None,
                               reproduces_published=(round(total / MIB, 2) == PUBLISHED_TOTAL_MIB.get((nb, r))
                                                     if row['nprobe'] == 2 else None))
    report[nbits] = dict(
        cells=cells, query_maxlen=qmax, token_count=manifest['token_count'],
        documents=manifest['documents'], page_bytes=manifest['page_bytes'],
        page_capacity=manifest['page_capacity'], page_count=manifest['page_count'],
        max_pages_per_cell=manifest['max_pages_per_cell'], cell_capacity=manifest['cell_capacity'],
        page_padding_bytes=manifest['page_padding_bytes'],
        stores={k: {j: v[j] for j in ('records', 'record_bytes', 'bytes')}
                for k, v in manifest['stores'].items()},
        total_store_logical_bytes=manifest['total_store_logical_bytes'],
        shapes=shapes, per_search_totals=totals,
        directory=str(directory), directory_sha256=sha(directory),
        manifest_sha256=sha(folder / 'EXPORT_COMPLETE.json'))

out = dict(
    model='colbert-ir/colbertv2.0 rev c1e84128e85ef755c096a95bdb06b47793b13acf', dataset='nq',
    report=report,
    pylate_defaults=dict(n_ivf_probe=8, n_full_scores=8192,
                         source='/encore/base/micromamba/envs/encbench/lib/python3.11/'
                                'site-packages/pylate/indexes/plaid.py lines 141-142 '
                                '(PLAID.__init__ signature, FastPlaid backend)',
                         note='ndocs defaults to n_full_scores in the Stanford backend '
                              '(plaid.py:208) and ncells to n_ivf_probe (plaid.py:210)'),
    measured_reused=dict(cluster=MEASURED_CLUSTER, text=MEASURED_TEXT,
                         document={'b%d_R%d' % k: v for k, v in MEASURED_DOCUMENT.items()}),
    labels=dict(
        MEASURED='nothing in this file. No PIR request/response was executed here.',
        ARITHMETIC_OVER_MEASURED='every fixed_page_batch, bucket count, bucket record count and '
                                 'dim0 (from the measured public per-cell page counts), and every '
                                 'MiB total (a measured per-bucket length times a public bucket '
                                 'count, summed over stages).',
        UNMEASURED='the per-bucket request/response length of the nprobe=1, 4 and 8 Stage-1 '
                   'buckets was not executed. It is taken to equal the measured nprobe=2 cluster '
                   'length because dim0 (2048) and the record width (65536) are identical and the '
                   'two measured cluster cases gave identical lengths at different bucket record '
                   'counts (842 and 695). That is an inference, not a measurement.'),
    scope='Recomputed public geometry of the already-exported ColBERTv2 NQ padded page layout. '
          'No store was rebuilt; the stores themselves were deleted by the 2026-09-23/24 cleanup '
          'and only the public page directory survives, which is all the geometry needs.')
OUT.parent.mkdir(parents=True, exist_ok=True)
OUT.write_text(json.dumps(out, indent=2) + '\n')
print(json.dumps(dict(
    nbits1=dict(shapes=[{k: s[k] for k in ('nprobe', 'fixed_page_batch', 'recorded_fixed_page_batch',
                                           'reproduces_recorded', 'stage1_buckets', 'bucket_records',
                                           'dim0', 'stage1_MiB')} for s in report[1]['shapes']],
                totals={k: dict(MiB=v['MiB'], published=v['published_MiB'],
                                ok=v['reproduces_published']) for k, v in report[1]['per_search_totals'].items()}),
    nbits2=dict(shapes=[{k: s[k] for k in ('nprobe', 'fixed_page_batch', 'recorded_fixed_page_batch',
                                           'reproduces_recorded', 'stage1_buckets', 'bucket_records',
                                           'dim0', 'stage1_MiB')} for s in report[2]['shapes']],
                totals={k: dict(MiB=v['MiB'], published=v['published_MiB'],
                                ok=v['reproduces_published']) for k, v in report[2]['per_search_totals'].items()}),
), indent=2))
