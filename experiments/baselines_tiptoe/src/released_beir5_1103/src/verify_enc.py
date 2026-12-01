"""The encoded rows must be the scorer's documents in the scorer's order, and the queries its 400.
usage: verify_enc.py ENCODINGS_DS_DIR PREPARED_DIR"""
import json, sys
from pathlib import Path
import numpy as np

enc, prep = Path(sys.argv[1]), Path(sys.argv[2])
shards = sorted(enc.glob("shard*"), key=lambda p: int(p.name[5:]))
metas = [json.loads((s / "COMPLETE.json").read_text()) for s in shards]
assert [m["row_start"] for m in metas] == [0] + [m["row_end"] for m in metas[:-1]]
ids = [i for s in shards for i in json.loads((s / "doc_ids.json").read_text())]
ref = json.loads((prep / "doc_ids.json").read_text())
if isinstance(ref, dict):
    ref = [ref[str(i)] for i in range(len(ref))]
assert ids == [str(r) for r in ref], "document order differs"
assert np.load(shards[0] / "queries.npy").shape == (400, 768)
assert json.loads((prep / "query_ids.json").read_text()) == json.loads(
    (Path("/encore/runs/campaign_0915/quality/protocol_aligned/datasets") / enc.name / "prepared/query_ids.json").read_text())
print("verified", enc.name, len(ids), "documents", len(shards), "shards")
