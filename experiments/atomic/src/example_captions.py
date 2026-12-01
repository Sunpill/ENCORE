"""Wikimedia URL and captions of every image in figure_examples/candidates.json (to check what an unjudged image shows).
usage: example_captions.py CANDIDATES_JSON"""
import json, sys
import numpy as np
import pyarrow.parquet as pq
from common import CORPUS, ROW_STRIDE, SHARDS

cands = json.load(open(sys.argv[1]))
ids = {v["id"] for c in cands for v in c["top1"].values()}
rows, all_ids = np.load(CORPUS / "rows_kept.npy"), json.loads((CORPUS / "doc_ids.json").read_text())
where = {}
for gid, r in zip(all_ids, rows.tolist()):
    if gid in ids:
        where.setdefault(r // ROW_STRIDE, set()).add(gid)
meta = {}
cols = ["image_id", "image_url", "caption_reference_description", "caption_attribution_description"]
for shard, need in where.items():
    t = pq.read_table(SHARDS[shard], columns=cols).to_pydict()
    for i, u, ref, att in zip(*[t[c] for c in cols]):
        if i in need:
            meta[i] = dict(url=u, ref=[x for x in ref if x][:2], att=[x for x in att if x][:1])
for c in cands:
    print(f"== {c['page_title']} / {c['section_title']}")
    for b, v in c["top1"].items():
        m = meta[v["id"]]
        print(f"  {b:11s} g={v['grade']} {m['url'].rsplit('/', 1)[-1][:70]} | ref={str(m['ref'])[:160]} | att={str(m['att'])[:160]}")
