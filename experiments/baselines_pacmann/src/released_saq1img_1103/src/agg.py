"""Released NQ rows (3 seeds) and the image SAQ1 row -> RESULTS.md / RESULTS.json. MiB/search = Tiptoe online + token
(per-query means from queries.jsonl), or PACMANN online + amortized offline (cost_report, KB = KiB), plus the composed
K=10 document round of Table IV (8.14). Seed-1 check: rescored seed 1 minus the released QUALITY.json."""
import json, re, statistics
from pathlib import Path

C = Path("/encore/runs/released_saq1img_1103")
OLD = Path("/encore/runs/followup_0917/baselines")
DOC_ROUND = 8.14
r = C / "released"
arms = json.loads((r / "quality/ARMS.json").read_text())


def tiptoe_mib(s):
    items = [json.loads(l) for l in (r / f"tiptoe_s{s}/tiptoe_results/queries.jsonl").read_text().splitlines()]
    online = statistics.mean(v["online_up_mib"] + v["online_down_mib"] for v in items)
    token = statistics.mean(v["token_up_mib"] + v["token_down_mib"] for v in items)
    return dict(online=online, token=token, total=online + token + DOC_ROUND)


def pacmann_mib(s):
    t = (r / f"pacmann_s{s}/cost_report.txt").read_text()
    online = float(re.search(r"Online Communication Per Q \(KB\): ([\d.]+)", t).group(1)) / 1024
    offline = float(re.search(r"Offline Communication Cost Per Q \(KB, amt.\): ([\d.]+)", t).group(1)) / 1024
    return dict(online=online, offline=offline, total=online + offline + DOC_ROUND)


out = {}
for system, mib in (("tiptoe", tiptoe_mib), ("pacmann", pacmann_mib)):
    seeds = [arms[f"{system}_s{s}"] for s in (1, 2, 3)]
    out[system] = dict(
        ndcg=[a["own_means"]["ndcg_at10"] for a in seeds], mrr=[a["own_means"]["mrr_at10"] for a in seeds],
        crecall32=[a["cand_recall_at32"] for a in seeds], mib=[mib(s) for s in (1, 2, 3)])
    released = json.loads((OLD / f"results/{system}_nq/QUALITY.json").read_text())["metrics"]
    out[system]["released_minus_rescored_s1"] = {k: 100 * released[k.replace("_at", "")] - arms[f"{system}_s1"]["own_means"][k]
                                           for k in ("ndcg_at10", "mrr_at10")}
img = json.loads((C / "imgsaq1/RESULTS.json").read_text())
out["image_saq1"] = img["summary"]
(C / "RESULTS.json").write_text(json.dumps(out, indent=1))

f = lambda v: "/".join(f"{x:.2f}" for x in v)
m = lambda v: f"{statistics.mean(v):.2f}"
lines = ["Released (TAS-B, released parameters and batching), NQ 400 queries, seeds 1/2/3 and mean", "",
         "| system | nDCG@10 | mean | MRR@10 | mean | Crecall@32 | mean | MiB/search | mean |", "|---|---|---|---|---|---|---|---|---|"]
for system in ("tiptoe", "pacmann"):
    v = out[system]; t = [x["total"] for x in v["mib"]]
    lines.append(f"| {system} | {f(v['ndcg'])} | {m(v['ndcg'])} | {f(v['mrr'])} | {m(v['mrr'])} | {f(v['crecall32'])} | {m(v['crecall32'])} | {f(t)} | {m(t)} |")
lines += ["", "seed-1 rescored vs released QUALITY.json (released minus rescored): " +
          json.dumps({s: out[s]["released_minus_rescored_s1"] for s in ("tiptoe", "pacmann")}),
          "MiB components: " + json.dumps({s: out[s]["mib"] for s in ("tiptoe", "pacmann")}), "",
          (C / "imgsaq1/TABLE.md").read_text()]
(C / "RESULTS.md").write_text("\n".join(lines) + "\n")
print("\n".join(lines))
