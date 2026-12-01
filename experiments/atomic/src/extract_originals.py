"""Original image bytes (as stored in the AToMiC parquet shards) for the given image ids, one file per id; ids already
extracted are skipped. usage: extract_originals.py OUT id ..."""
import json, sys
from pathlib import Path
import numpy as np
import pyarrow.parquet as pq
from common import CORPUS, ROW_STRIDE, SHARDS

out = Path(sys.argv[1])
out.mkdir(parents=True, exist_ok=True)
ids = {i for i in sys.argv[2:] if not list(out.glob(f"{i}.*"))}
rows, all_ids = np.load(CORPUS / "rows_kept.npy"), json.loads((CORPUS / "doc_ids.json").read_text())
where = {}
for gid, r in zip(all_ids, rows.tolist()):
    if gid in ids:
        where.setdefault(r // ROW_STRIDE, set()).add(gid)
for n, (shard, need) in enumerate(sorted(where.items()), 1):
    t = pq.read_table(SHARDS[shard], columns=["image_id", "image"]).to_pydict()
    for i, im in zip(t["image_id"], t["image"]):
        if i in need:
            b = im["bytes"] if isinstance(im, dict) else im
            ext = "png" if b[:4] == b"\x89PNG" else "jpg" if b[:2] == b"\xff\xd8" else "bin"
            (out / f"tmp_{i}.{ext}").write_bytes(b)
            (out / f"tmp_{i}.{ext}").rename(out / f"{i}.{ext}")
    print(f"shard {n}/{len(where)} done", flush=True)
print("ALL_DONE", flush=True)
