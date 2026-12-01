"""Tiptoe's rows of the cost table: its own first stage (measured per-search server time: hint token step + ranking;
communication of its token and online messages) plus the document round on the PIR of ours, K = 10 without the
cross-encoder and R = 32 with it. NQ first stage: the September measurement (baseline_x3_0927).
Writes results/TIPTOE_ROWS.json.
usage: python tiptoe_rows.py"""
import json
import statistics as st
from pathlib import Path

HERE = Path(__file__).resolve().parent
SWAP = HERE.parent / "inspire_swap/results/RESULTS.jsonl"
MIB = 2 ** 20
rows = {}
for line in SWAP.read_text().splitlines():
    r = json.loads(line)
    rows[r["name"]] = r


def round_cost(name):
    r = rows[name]
    q = r["queries_per_search"]
    return q * (r["request_bytes"] + r["response_bytes"]) / MIB, q * r["server_cpu_s"]["mean"]


first = {"nq": (40.79, 10.724, 0.1186)}      # MiB = 48.93 - 8.14 of the communication table; hint token step, ranking
for ds in ("msmarco", "miracl"):
    meas = [json.loads(l) for l in (HERE / f"results/{ds}/phase_000.jsonl").read_text().splitlines()]
    meas = [r for r in meas if not r.get("warmup")]
    assert len(meas) == 20 and all(r["all_threads_on_cpus"] and r["decrypted_scores_verified"] for r in meas)
    first[ds] = (st.mean(r["token_up_mib"] + r["token_down_mib"] + r["online_up_mib"] + r["online_down_mib"] for r in meas),
                 st.mean(r["cpu_server_hint_token_s"] for r in meas), st.mean(r["cpu_server_ranking_s"] for r in meas))
print(f"{'corpus':9s} {'first stage MiB / core-s':>26s} {'Tiptoe MiB / core-s':>22s} {'Tiptoe + CE MiB / core-s':>26s}   ours core-s")
out = {}
for ds in ("nq", "msmarco", "miracl"):
    m, hint, ranking = first[ds]
    s = hint + ranking
    k_m, k_s = round_cost(f"{ds}_text10")
    r_m, r_s = round_cost(f"{ds}_ours_text32")
    ours = sum(round_cost(f"{ds}_{x}")[1] for x in ("ours_cluster", "ours_text32"))
    out[ds] = dict(first=[m, s], hint=hint, ranking=ranking, k10=[k_m, k_s], r32=[r_m, r_s], base=[m + k_m, s + k_s], ce=[m + r_m, s + r_s], ours_srv=ours)
    print(f"{ds:9s} {m:14.2f} / {s:8.3f} {m + k_m:12.2f} / {s + k_s:7.2f} {m + r_m:15.2f} / {s + r_s:7.2f}   {ours:8.2f}   (K=10 round {k_m:.2f} / {k_s:.2f}, R=32 round {r_m:.2f} / {r_s:.2f})")
(HERE / "results/TIPTOE_ROWS.json").write_text(json.dumps(out, indent=1))
