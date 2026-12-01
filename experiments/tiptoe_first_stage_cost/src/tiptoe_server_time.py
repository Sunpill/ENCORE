"""Tiptoe's per-search server time from a TestScalingBaseline phase file: on-CPU seconds of the hint (token) step and of
the ranking step, mean over the measured queries (the warmup query is left out).
usage: python tiptoe_server_time.py results/<corpus>/phase_000.jsonl ..."""
import json
import statistics as st
import sys
from pathlib import Path

for path in sys.argv[1:]:
    rows = [json.loads(l) for l in Path(path).read_text().splitlines()]
    meas = [r for r in rows if not r.get("warmup")]
    assert all(r["all_threads_on_cpus"] and r["decrypted_scores_verified"] for r in meas)
    print(path, "| measured queries", len(meas), "| warmup", len(rows) - len(meas))
    for k in ("cpu_server_hint_token_s", "cpu_server_ranking_s", "wall_server_hint_token_s", "wall_server_ranking_s",
              "cpu_client_token_prepare_s", "cpu_client_token_apply_s", "cpu_client_query_s", "cpu_client_recover_rank_s",
              "token_up_mib", "token_down_mib", "online_up_mib", "online_down_mib"):
        v = [r[k] for r in meas]
        print(f"  {k:28s} mean {st.mean(v):10.4f}  median {st.median(v):10.4f}  min {min(v):10.4f}  max {max(v):10.4f}")
    s = st.mean(r["cpu_server_hint_token_s"] + r["cpu_server_ranking_s"] for r in meas)
    c = st.mean(r["token_up_mib"] + r["token_down_mib"] + r["online_up_mib"] + r["online_down_mib"] for r in meas)
    print(f"  server core-s per search (hint token + ranking): {s:.3f}   communication of the first stage: {c:.2f} MiB")
