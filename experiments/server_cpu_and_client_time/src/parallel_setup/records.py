"""Record and directory building, timed.

Cluster records: export_courier_stores.export_clusters (imported unchanged, sha256 b6de9762...).
Text records: the same 2,048-byte UTF-8 prefix loop as export_courier_stores.main.
PBC directories: run_inspire_nq_batch.build_directory (imported unchanged).
Every store is compared by sha256 with the published store after the timed part.
usage: records.py OUTDIR PREPARED_DIR CODEC_DIR
"""
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, '/encore/runs/eval_0916/selected_cost_source_1789488494')
from export_courier_stores import export_clusters  # noqa: E402
sys.path.insert(0, '/encore/runs/pir_completion_0916/source')
from run_inspire_nq_batch import build_directory  # noqa: E402

CORPUS = Path('/encore/base/encbench/data/nq/docs_ordered.jsonl')
DOCIDS = Path('/encore/runs/eval_0916/quality_campaign_1789487160/fresh_nq/sweep_prepared/doc_ids.json')
PUBLISHED = {
    1: Path('/encore/runs/eval_0916/selected_cost_run_1789488494/nq_b1_p256_export/cluster.bin'),
    2: Path('/encore/runs/pir_completion_0916/inputs/saq_b2/cluster.bin'),
    'text': Path('/encore/runs/campaign_0915/native_colbertv2_20260915_221131/courier_fresh_run_1789483235/nq_b1_export/text.bin'),
}
TEXT_SHA = '062a44cb8beb58c566ea4b511d280bec187f68f1dc88652ee220252c2d49255e'


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(8 << 20), b''):
            h.update(block)
    return h.hexdigest()


def main():
    out, prepared, codecs = map(Path, sys.argv[1:4])
    out.mkdir(parents=True, exist_ok=False)
    n, cells = 2681468, 4096
    assignment = np.fromfile(prepared / 'assignment_strict_cap1.5.u32', dtype='<u4')
    assert len(assignment) == n
    result = {}
    for nbits in (1, 2):
        prefix = codecs / f'strict_cap1.5__saq_b{nbits}'
        record_bytes = json.loads(Path(str(prefix) + '.codec.json').read_text())['packed_record_bytes_with_ID']
        packed = np.memmap(str(prefix) + '.packed.bin', mode='r', dtype='u1', shape=(n, record_bytes))
        t0 = time.time()
        counts, capacity, cluster_bytes = export_clusters(packed, assignment, cells, out / f'cluster_b{nbits}.bin')
        t1 = time.time()
        del packed
        mine = sha(out / f'cluster_b{nbits}.bin')
        result[f'cluster_saq{nbits}'] = dict(
            wall_s=t1 - t0, capacity=capacity, record_bytes=cluster_bytes, store_bytes=cells * cluster_bytes,
            sha256=mine, published_sha256=sha(PUBLISHED[nbits]), identical=mine == sha(PUBLISHED[nbits]))
        print(json.dumps({k: v for k, v in result[f'cluster_saq{nbits}'].items()}), flush=True)

    docids = json.loads(DOCIDS.read_text())
    t0 = time.time()
    written = truncated = 0
    with CORPUS.open(encoding='utf-8') as source, (out / 'text.bin').open('wb') as target:
        for line in source:
            row = json.loads(line)
            assert written < n and row['i'] == written and str(row['id']) == str(docids[written])
            text = row['t'].encode('utf-8')
            truncated += len(text) > 2048
            prefix = text[:2048].decode('utf-8', errors='ignore').encode('utf-8')
            target.write(prefix + bytes(2048 - len(prefix)))
            written += 1
    t1 = time.time()
    mine = sha(out / 'text.bin')
    result['text'] = dict(wall_s=t1 - t0, records=written, record_bytes=2048, store_bytes=written * 2048,
                          utf8_prefix_truncated=truncated, sha256=mine, published_sha256=TEXT_SHA,
                          identical=mine == TEXT_SHA)
    print(json.dumps(result['text']), flush=True)

    for stage, records, buckets in (('cluster', cells, 192), ('text', n, 48)):
        t0 = time.time()
        dirs = build_directory(records, buckets)
        t1 = time.time()
        entries = int(sum(len(d) for d in dirs))
        result[f'directory_{stage}'] = dict(wall_s=t1 - t0, buckets=buckets, entries=entries,
                                            bytes_u32=entries * 4, mib_u32=entries * 4 / 2**20,
                                            cap=int(max(map(len, dirs))))
        print(json.dumps(result[f'directory_{stage}']), flush=True)
    sizes = dict(
        centroids_pca_f32=(prepared / 'centroids_pca.f32').stat().st_size,
        pca_basis_f32=768 * 768 * 4,
        saq1_parameters=(codecs / 'strict_cap1.5__saq_b1.parameters.bin').stat().st_size,
        saq2_parameters=(codecs / 'strict_cap1.5__saq_b2.parameters.bin').stat().st_size)
    result['public_client_state_bytes'] = sizes
    (out / 'RECORDS.json').write_text(json.dumps(result, indent=2))
    print('DONE', flush=True)


if __name__ == '__main__':
    main()
