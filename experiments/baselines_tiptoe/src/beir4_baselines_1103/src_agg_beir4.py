import json, sys
from statistics import mean
B = sys.argv[1]
groups = {"tiptoe": ["tiptoe"], "pac192": ["pac192_s1", "pac192_s2", "pac192_s3"], "pac768": ["pac768_s1", "pac768_s2", "pac768_s3"]}
for ds in ["hotpotqa", "fever", "climate-fever", "dbpedia", "msmarco_tiptoe"]:
    d = json.load(open(f"{B}/{ds}/quality/ARMS.json"))
    print("==", ds)
    for g, ks in groups.items():
        ks = [k for k in ks if k in d]
        if not ks:
            continue
        m = lambda a, b: mean(d[k][a][b] for k in ks)
        rng = [round(d[k]["ce17m_means"]["ndcg_at10"], 2) for k in ks]
        print(f"  {g:7s} n={len(ks)} own nDCG {m('own_means','ndcg_at10'):6.2f} MRR {m('own_means','mrr_at10'):6.2f} | "
              f"CE nDCG {m('ce17m_means','ndcg_at10'):6.2f} MRR {m('ce17m_means','mrr_at10'):6.2f} | "
              f"Crec32 {mean(d[k]['cand_recall_at32'] for k in ks):6.2f}  CE nDCG per seed {rng}")
