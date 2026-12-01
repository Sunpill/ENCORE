"""Assemble the native index root once every chunk has been assigned and packed.

Writes the same artefacts build_native_index.py leaves behind, in the same formats:
  chunks/<id>/DONE.json, chunks_manifest.json, ENCODE_COMPLETE.json, INPUTS.json,
  doc_ids.json, doclens.npy, document_offsets.npy, inverted_offsets.npy
first_doc / first_token are recomputed here in global chunk order and every recorded file hash
is re-verified against the file on disk.
"""
import argparse, json, sys, time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from native_codec import sha

DATA = Path('/encore/base/encbench/data')
SNAP = next(iter(Path('/encore/base/hf_cache/hub/models--lightonai--LateOn/snapshots').iterdir()))

ap = argparse.ArgumentParser()
ap.add_argument('dataset')
ap.add_argument('root', type=Path)
ap.add_argument('--chunks', type=int, required=True)
ap.add_argument('--doc-maxlen', type=int, default=300)
ap.add_argument('--query-maxlen', type=int, default=32)
a = ap.parse_args()

stats = json.loads((DATA / a.dataset / '_stats.json').read_text())
corpus = DATA / a.dataset / 'docs_ordered.jsonl'
codebook = json.loads((a.root / 'CODEBOOK.json').read_text())
assert sha(a.root / 'codec.npz') == codebook['codec_sha256']
cells = len(np.load(a.root / 'codec.npz')['centroids'])

records, doc_ids, doclens, counts = [], [], [], np.zeros(cells, dtype=np.int64)
first_doc = first_token = 0
for c in range(a.chunks):
    info = json.loads((a.root / 'chunkinfo' / ('%06d.json' % c)).read_text())
    base = a.root / 'chunks' / ('%06d' % c)
    for name, ident in info['files'].items():
        p = base / name
        assert p.stat().st_size == ident['bytes'] and sha(p) == ident['sha256'], p
    assert info['first_doc'] == first_doc, (c, info['first_doc'], first_doc)
    lens = np.load(base / 'doclens.npy').astype(np.int64)
    codes = np.fromfile(base / 'codes.u32', dtype='<u4')
    ids = json.loads((base / 'doc_ids.json').read_text())
    assert len(lens) == info['documents'] == len(ids)
    assert len(codes) == info['tokens'] == int(lens.sum())
    assert lens.min() > 0 and lens.max() <= a.doc_maxlen
    counts += np.bincount(codes, minlength=cells)
    doclens.append(lens)
    doc_ids.extend(ids)
    record = dict(chunk=c, first_doc=first_doc, documents=info['documents'],
                  first_token=first_token, tokens=info['tokens'], files=info['files'])
    (base / 'DONE.json').write_text(json.dumps(record, indent=2) + '\n')
    records.append(record)
    first_doc += info['documents']
    first_token += info['tokens']

assert first_doc == stats['n_docs'], (first_doc, stats['n_docs'])
assert len(doc_ids) == len(set(doc_ids)) == first_doc
doclens = np.concatenate(doclens)
assert int(doclens.sum()) == first_token == int(counts.sum())

(a.root / 'doc_ids.json').write_text(json.dumps(doc_ids, indent=2) + '\n')
np.save(a.root / 'doclens.npy', doclens.astype(np.uint16))
np.save(a.root / 'document_offsets.npy', np.r_[0, np.cumsum(doclens)].astype(np.int64))
np.save(a.root / 'inverted_offsets.npy', np.r_[0, np.cumsum(counts)].astype(np.int64))
np.savez(a.root / 'cell_counts.npz', cell_token_counts=counts)

inputs = dict(dataset=a.dataset, corpus_stats=stats,
              model=dict(model='lightonai/LateOn', revision=SNAP.name, snapshot=str(SNAP),
                         doc_maxlen=a.doc_maxlen, query_maxlen=a.query_maxlen, dim=128,
                         amp='float16', output='pylate ColBERT.encode(is_query=False) fp16',
                         model_sha256={p.name: sha(p) for p in sorted(SNAP.iterdir()) if p.is_file()}),
              documents=first_doc, sample_only=False,
              corpus_stat=dict(bytes=corpus.stat().st_size, mtime_ns=corpus.stat().st_mtime_ns),
              docs_ordered_sha256=sha(corpus),
              checkpoint='lightonai/LateOn via pylate; codebook and residual codec follow the '
                         'published ColBERTv2 native recipe so the padded page layout is comparable')
(a.root / 'INPUTS.json').write_text(json.dumps(inputs, indent=2) + '\n')
(a.root / 'chunks_manifest.json').write_text(json.dumps(records, indent=2) + '\n')
done = dict(documents=first_doc, tokens=first_token, chunks=len(records), bits=[1, 2],
            manifest_sha256=sha(a.root / 'chunks_manifest.json'), finished=time.time())
(a.root / 'ENCODE_COMPLETE.json').write_text(json.dumps(done, indent=2) + '\n')
print(json.dumps(dict(documents=first_doc, tokens=first_token,
                      tokens_per_document=first_token / first_doc, cells=cells,
                      cell_tokens_max=int(counts.max()), cell_tokens_min=int(counts.min()),
                      empty_cells=int((counts == 0).sum()))), flush=True)
