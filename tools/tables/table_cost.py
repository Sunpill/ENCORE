"""Table 7 (tab:eval_cost): NQ per-bucket means, four cores per party.

Written for the artifact release; it is not part of any measured pipeline.

Series B (September, experiments/pir_buckets_nq): one real NQ bucket per public shape (the fullest bucket of the
stage), one server preprocessing, three targets once each after one excluded warmup, server on cores 24-27 and client
on cores 28-31. Every time in this table is a wall-clock timer inside the driver, not on-CPU time:
    Buckets/search         public bucket count of the stage, (3 x batch + 1) // 2 for batch 128, 32, 10
    Client (s)             sum of the six client timers (see _cost_raw.CLIENT_PARTS); the wait for the server is excluded
    Server evaluation (s)  server_evaluate_and_response_encode_s
    Wall (s)               warm_single_bucket_wall_s, the client clock for the whole round
    Server preprocessing   database_dependent_offline_s only; reading the records, building the matrix and the
                           server context are not in it (they are in "setup" of _cost_raw.warm_bucket)
    Upload, Download       request and response bytes / 1024; the request includes the 96 KiB key
Each column is a single run of three requests. This table is not the source of "about 232 server core-seconds" in
Section 6.5: that number comes from series A (tools/claims/cost.py, id sec6.5-server-core-s).
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import _cost_raw as raw  # noqa: E402

PAPER = "table_cost.tex"


def expected(root):
    b = [raw.four_core_bucket(root, n) for n in ("cluster_128", "text_32", "text_10")]   # Clusters, Candidate documents, Final documents
    return [
        ("Buckets/search", [x["buckets"] for x in b]),
        ("Client (s)", [x["client"] for x in b]),
        ("Server evaluation (s)", [x["server"] for x in b]),
        ("Wall (s)", [x["wall"] for x in b]),
        ("Server preprocessing (s)", [x["offline"] for x in b]),
        ("Upload (KiB)", [x["request"] / 1024 for x in b]),
        ("Download (KiB)", [x["response"] / 1024 for x in b]),
    ]
