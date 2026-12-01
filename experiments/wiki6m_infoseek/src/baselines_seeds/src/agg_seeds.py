"""Tiptoe clustering seeds 1-3 on every corpus and PACMANN walk seeds 1-3 on the image-query test set -> RESULTS.md,
RESULTS.json. Also checks that rescoring seed 1 reproduces the numbers already reported for it."""
import json
from pathlib import Path
from statistics import mean

C = Path("/encore/runs/seeds_pacimg_1103")
B = Path("/encore/runs/beir4_baselines_1103")
T = Path("/encore/runs/tiptoe_pca192_0922")
TEXT = ["nq", "msmarco", "hotpotqa", "fever", "climate-fever", "dbpedia"]
S1_SUMMARY = {"nq": T / "SUMMARY.json", "msmarco": B / "msmarco_tiptoe/SUMMARY.json", "imgquery": B / "imgquery/tiptoe/SUMMARY.json",
              **{d: B / d / "tiptoe/SUMMARY.json" for d in TEXT[2:]}}
S1_ARMS = {"msmarco": B / "msmarco_tiptoe/quality/ARMS.json", **{d: B / d / "quality/ARMS.json" for d in TEXT[2:]}}


def comm(ds):
    out = []
    for s in (1, 2, 3):
        p = S1_SUMMARY[ds] if s == 1 else C / ds / f"tiptoe_s{s}/SUMMARY.json"
        v = json.loads(p.read_text())
        out.append(dict(online_mib=v["online_total_mib"], token_mib=v["token_total_mib"], hint_mib=v["server_hint_serialized_mib"]))
    return out


def main():
    result, lines = {}, ["| corpus | Tiptoe nDCG@10 s1/s2/s3 | mean | +CE s1/s2/s3 | +CE mean | Crecall@32 mean | online MiB | token MiB |",
                         "|---|---|---|---|---|---|---|---|"]
    for ds in TEXT:
        a = json.loads((C / ds / "quality/ARMS.json").read_text())
        own = [a[f"tiptoe_s{s}"]["own_means"]["ndcg_at10"] for s in (1, 2, 3)]
        ce = [a[f"tiptoe_s{s}"]["ce17m_means"]["ndcg_at10"] for s in (1, 2, 3)]
        mrr = [a[f"tiptoe_s{s}"]["own_means"]["mrr_at10"] for s in (1, 2, 3)]
        ce_mrr = [a[f"tiptoe_s{s}"]["ce17m_means"]["mrr_at10"] for s in (1, 2, 3)]
        crec = [a[f"tiptoe_s{s}"]["cand_recall_at32"] for s in (1, 2, 3)]
        c = comm(ds)
        if ds in S1_ARMS:
            old = json.loads(S1_ARMS[ds].read_text())["tiptoe"]
            check = dict(own=old["own_means"]["ndcg_at10"] - own[0], ce=old["ce17m_means"]["ndcg_at10"] - ce[0])
        else:
            check = dict(own=100 * json.loads(S1_SUMMARY[ds].read_text())["metrics"]["ndcg_at10"] - own[0])
        result[ds] = dict(ndcg=own, mrr=mrr, ce_ndcg=ce, ce_mrr=ce_mrr, crecall32=crec, comm=c, seed1_minus_rescored=check)
        lines.append(f"| {ds} | {'/'.join(f'{v:.2f}' for v in own)} | {mean(own):.2f} | {'/'.join(f'{v:.2f}' for v in ce)} | {mean(ce):.2f} | "
                     f"{mean(crec):.2f} | {mean(x['online_mib'] for x in c):.3f} | {mean(x['token_mib'] for x in c):.2f} |")

    r = json.loads((C / "imgquery/quality/RESULTS.json").read_text())["arms"]
    old = json.loads((B / "imgquery/tiptoe/RESULTS.json").read_text())
    result["imgquery"] = dict(arms=r, comm=comm("imgquery"),
                              seed1_minus_rescored=dict(own=old["tiptoe"]["ndcg10"] - r["tiptoe_s1"]["own"]["ndcg10"],
                                                        ce=old["tiptoe_ce"]["ndcg10"] - r["tiptoe_s1"]["ce"]["ndcg10"]))
    lines += ["", "image query -> Wiki6M text, test 400, 3-seed means (Tiptoe: clustering seed; PACMANN: walk seed)", "",
              "| arm | nDCG@10 | MRR@10 | Hit@10 | Crecall@32 | +CE nDCG@10 | +CE MRR@10 | +CE Hit@10 | +CE nDCG per seed |", "|---|---|---|---|---|---|---|---|---|"]
    for arm in ("tiptoe", "pac192", "pac768"):
        runs = [r[f"{arm}_s{s}"] for s in (1, 2, 3)]
        m = lambda part, k: 100 * mean(x[part][k] for x in runs)
        per = "/".join("%.2f" % (100 * x["ce"]["ndcg10"]) for x in runs)
        lines.append(f"| {arm} | {m('own', 'ndcg10'):.2f} | {m('own', 'mrr10'):.2f} | {m('own', 'hit10'):.2f} | {m('own', 'crecall32'):.2f} | "
                     f"{m('ce', 'ndcg10'):.2f} | {m('ce', 'mrr10'):.2f} | {m('ce', 'hit10'):.2f} | {per} |")
    lines += ["", "seed-1 rescoring check (old minus new, nDCG points): " + json.dumps({k: v["seed1_minus_rescored"] for k, v in result.items()})]
    (C / "RESULTS.json").write_text(json.dumps(result, indent=1))
    (C / "RESULTS.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
