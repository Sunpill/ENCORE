"""Is the published codec recipe reproducible? Compare this job's codecs with the published one.

For each corpus: the seed-20260915 sample (rows, per-document token counts, token bytes) against
the published sample record, the seed-20260915 codec against the published codec.npz, and the
three seeds against each other. Centroid tables are compared by nearest-centroid cosine, which
does not depend on the order of the centroids.
Reads the published run READ ONLY. Runs on one GPU of this job, selected by UUID.
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from gpu_check import assert_placement

BASE = Path('/encore/runs/lateon_x3_0930')
PUB = Path('/encore/runs/lateon_pir_b_0924/work')
PUBLISHED = {'nq': dict(codec=PUB / 'codec', sample=PUB / 'sample'),
             'climate-fever': dict(codec=PUB / 'codec_cf', sample=PUB / 'sample_cf')}
SEEDS = [20260915, 20260916, 20260917]


def sha(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(1 << 22), b''):
            h.update(block)
    return h.hexdigest()


def nearest_cosine(a, b):
    """for every row of a, the largest cosine with any row of b (fp32, GPU)"""
    a = torch.nn.functional.normalize(torch.from_numpy(a).cuda().float(), dim=1)
    b = torch.nn.functional.normalize(torch.from_numpy(b).cuda().float(), dim=1)
    best = torch.empty(len(a), device='cuda')
    for s in range(0, len(a), 8192):
        best[s:s + 8192] = (a[s:s + 8192] @ b.t()).max(1).values
    best = best.cpu().numpy().astype(np.float64)
    return dict(mean=float(best.mean()), min=float(best.min()),
                p01=float(np.quantile(best, .01)), p50=float(np.quantile(best, .5)),
                exact_matches=int((best > 1 - 1e-6).sum()), rows=int(len(best)))


def compare(x, y):
    out = dict(cells_x=int(len(x['centroids'])), cells_y=int(len(y['centroids'])))
    if x['centroids'].shape == y['centroids'].shape:
        out['centroids_bitwise_equal'] = bool(np.array_equal(x['centroids'], y['centroids']))
        out['mean_abs_component_difference_same_index'] = float(np.abs(x['centroids'] - y['centroids']).mean())
    out['nearest_centroid_cosine_x_to_y'] = nearest_cosine(x['centroids'], y['centroids'])
    for b in (1, 2):
        for k in ('cutoffs_b%d' % b, 'weights_b%d' % b):
            out[k] = dict(x=[float(v) for v in x[k]], y=[float(v) for v in y[k]],
                          equal=bool(np.array_equal(x[k], y[k])))
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--out', type=Path, required=True)
    args = p.parse_args()
    placement = assert_placement()
    report = dict(gpu=placement)
    for ds, ref in PUBLISHED.items():
        root = BASE / 'work' / 'b2' / ds
        pub_book = json.loads((ref['codec'] / 'CODEBOOK.json').read_text())
        pub_sample = json.loads((ref['sample'] / 'SAMPLE_COMPLETE.json').read_text())
        pub_codec = dict(np.load(ref['codec'] / 'codec.npz'))
        assert sha(ref['codec'] / 'codec.npz') == pub_book['codec_sha256']
        mine = {}
        entry = dict(published=dict(codec_sha256=pub_book['codec_sha256'], centroids=pub_book['centroids'],
                                    sample_docs=pub_book['sample_docs'], sample_tokens=pub_book['sample_tokens'],
                                    estimated_total_tokens=pub_book['estimated_total_tokens'],
                                    sample_tokens_sha256=pub_sample['sample_tokens_sha256'],
                                    sample_doc_rows_sha256=pub_sample['sample_doc_rows_sha256'],
                                    faiss_version=pub_book['faiss_version']),
                     seeds={})
        for seed in SEEDS:
            book = json.loads((root / ('codec_s%d' % seed) / 'CODEBOOK.json').read_text())
            sample = json.loads((root / ('sample_s%d' % seed) / 'SAMPLE_COMPLETE.json').read_text())
            mine[seed] = dict(np.load(root / ('codec_s%d' % seed) / 'codec.npz'))
            entry['seeds'][str(seed)] = dict(
                codec_sha256=book['codec_sha256'], centroids=book['centroids'],
                sample_docs=book['sample_docs'], sample_tokens=book['sample_tokens'],
                heldout_tokens=book['heldout_tokens'],
                estimated_total_tokens=book['estimated_total_tokens'],
                sample_tokens_sha256=sample['sample_tokens_sha256'],
                sample_doc_rows_sha256=sample['sample_doc_rows_sha256'],
                kmeans_iterations=book['kmeans_iterations'], seed=book['seed'],
                faiss_version=book['faiss_version'], gpu_placement=book['gpu_placement'])
        s0 = entry['seeds']['20260915']
        rows_mine = np.load(root / 'sample_s20260915' / 'sample_doc_rows.npy')
        rows_pub = np.load(ref['sample'] / 'sample_doc_rows.npy')
        lens_mine = np.load(root / 'sample_s20260915' / 'sample_doclens.npy')
        lens_pub = np.load(ref['sample'] / 'sample_doclens.npy')
        entry['seed_20260915_against_published'] = dict(
            sample_doc_rows_equal=bool(np.array_equal(rows_mine, rows_pub)),
            sample_doc_rows_sha256_equal=s0['sample_doc_rows_sha256'] == pub_sample['sample_doc_rows_sha256'],
            sample_doclens_equal=bool(np.array_equal(lens_mine, lens_pub)),
            sample_tokens_equal=s0['sample_tokens'] == pub_book['sample_tokens'],
            sample_token_bytes_sha256_equal=s0['sample_tokens_sha256'] == pub_sample['sample_tokens_sha256'],
            estimated_total_tokens_equal=s0['estimated_total_tokens'] == pub_book['estimated_total_tokens'],
            codec_sha256_equal=s0['codec_sha256'] == pub_book['codec_sha256'],
            codec=compare(mine[20260915], pub_codec))
        entry['between_seeds'] = {
            '%d_vs_%d' % (a, b): compare(mine[a], mine[b])
            for a, b in [(20260915, 20260916), (20260915, 20260917), (20260916, 20260917)]}
        report[ds] = entry
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2))
    for ds in PUBLISHED:
        e = report[ds]['seed_20260915_against_published']
        print(ds, json.dumps({k: v for k, v in e.items() if k != 'codec'}))
        print(ds, 'seed 20260915 vs published nearest-centroid cosine', json.dumps(e['codec']['nearest_centroid_cosine_x_to_y']),
              'bitwise equal', e['codec'].get('centroids_bitwise_equal'))
        for k, v in report[ds]['between_seeds'].items():
            print(ds, k, json.dumps(v['nearest_centroid_cosine_x_to_y']))
        for seed, v in report[ds]['seeds'].items():
            print(ds, seed, 'centroids', v['centroids'], 'sample_tokens', v['sample_tokens'],
                  'estimate', v['estimated_total_tokens'])


if __name__ == '__main__':
    main()
