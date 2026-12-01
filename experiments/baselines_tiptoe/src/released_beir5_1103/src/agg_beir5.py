"""Released Tiptoe and PACMANN on the five corpora -> RESULTS.md / RESULTS.json: nDCG@10, MRR@10 and Crecall@32 per run
and their means, from each corpus's score_x3 ARMS.json; communication counters per run (Tiptoe online + token per-query
means from queries.jsonl; PACMANN online + amortized offline from cost_report, KB = KiB) and PACMANN's record success rate."""
import json, re, statistics
from pathlib import Path

C = Path("/encore/runs/released_beir5_1103")
DSETS = ["msmarco", "hotpotqa", "fever", "climate-fever", "dbpedia"]


def tiptoe_mib(ds, s):
    items = [json.loads(l) for l in (C / ds / f"tiptoe_s{s}/tiptoe_results/queries.jsonl").read_text().splitlines()]
    return dict(online=statistics.mean(v["online_up_mib"] + v["online_down_mib"] for v in items),
                token=statistics.mean(v["token_up_mib"] + v["token_down_mib"] for v in items))


def pacmann_mib(ds, s):
    t = (C / ds / f"pacmann_s{s}/cost_report.txt").read_text()
    log = (C / ds / f"pacmann_s{s}/run.log").read_text()
    return dict(online=float(re.search(r"Online Communication Per Q \(KB\): ([\d.]+)", t).group(1)) / 1024,
                offline=float(re.search(r"Offline Communication Cost Per Q \(KB, amt.\): ([\d.]+)", t).group(1)) / 1024,
                success_rate=float(re.search(r"Success rate:\s+([\d.]+)", log).group(1)))


out, lines = {}, ["Released (TAS-B, released parameters and batching), 400 queries, runs 1/2/3 and mean", "",
                  "| corpus | system | nDCG@10 | mean | MRR@10 | mean | Crecall@32 | mean |", "|---|---|---|---|---|---|---|---|"]
f = lambda v: "/".join(f"{x:.2f}" for x in v)
m = lambda v: f"{statistics.mean(v):.2f}"
for ds in DSETS:
    path = C / ds / "quality/ARMS.json"
    if not path.exists():
        lines.append(f"| {ds} | (not scored) | | | | | | |")
        continue
    arms = json.loads(path.read_text())
    out[ds] = {}
    for system, comm in (("tiptoe", tiptoe_mib), ("pacmann", pacmann_mib)):
        a = [arms[f"{system}_s{s}"] for s in (1, 2, 3)]
        v = out[ds][system] = dict(ndcg=[x["own_means"]["ndcg_at10"] for x in a], mrr=[x["own_means"]["mrr_at10"] for x in a],
                                   crecall32=[x["cand_recall_at32"] for x in a], comm=[comm(ds, s) for s in (1, 2, 3)])
        lines.append(f"| {ds} | {system} | {f(v['ndcg'])} | {m(v['ndcg'])} | {f(v['mrr'])} | {m(v['mrr'])} | {f(v['crecall32'])} | {m(v['crecall32'])} |")
(C / "RESULTS.json").write_text(json.dumps(out, indent=1))
lines += ["", "communication per run (MiB, excluding the document round): " +
          json.dumps({ds: {s: out[ds][s]["comm"] for s in out[ds]} for ds in out})]
(C / "RESULTS.md").write_text("\n".join(lines) + "\n")
print("\n".join(lines))
