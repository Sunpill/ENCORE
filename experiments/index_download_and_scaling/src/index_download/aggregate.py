"""Collect INDEX_SCAN, LI_RERANK and CE_150m into SUMMARY.json and SUMMARY.md (nDCG@10 x100, means of three runs)."""
import json
import sys
from pathlib import Path

DS = ['nq', 'hotpotqa', 'msmarco', 'fever', 'climate-fever', 'dbpedia']
# COURIER SAQ2 Stage-1 cluster round and Stage-2 text round, MiB/search (comm_allcorpora COMM.json shapes)
STAGE1 = {'nq': 198.75, 'hotpotqa': 331.50, 'msmarco': 260.25, 'fever': 342.75, 'climate-fever': 171.38, 'dbpedia': 293.25}
STAGE2 = {'nq': 20.06, 'hotpotqa': 26.06, 'msmarco': 26.06, 'fever': 26.06, 'climate-fever': 26.06, 'dbpedia': 26.06}
# published 17M rows (Table IV / Table II): COURIER SAQ2, PACMANN 768 + CE, PACMANN PCA-192 + CE, Tiptoe + CE
PUB17 = {'courier': {'nq': 61.24, 'hotpotqa': 76.31, 'msmarco': 41.49, 'fever': 89.33, 'climate-fever': 40.20, 'dbpedia': 42.81},
         'pac768': {'nq': 55.75, 'hotpotqa': 54.59, 'msmarco': 38.76, 'fever': 75.44, 'climate-fever': 38.62, 'dbpedia': 40.55},
         'pac192': {'nq': 54.19, 'hotpotqa': 49.39, 'msmarco': 34.48, 'fever': 68.84, 'climate-fever': 36.44, 'dbpedia': 36.13},
         'tiptoe': {'nq': 31.39, 'hotpotqa': 28.17, 'msmarco': 23.56, 'fever': 38.69, 'climate-fever': 19.66, 'dbpedia': 23.83}}


def main():
    res = Path(sys.argv[1])
    out, rows = {}, []
    for ds in DS:
        scan = json.loads((res / ds / 'INDEX_SCAN.json').read_text())
        li = json.loads((res / ds / 'LI_RERANK.json').read_text())
        ce = json.loads((res / ds / 'CE_150m.json').read_text())
        runs = scan['runs'].values()
        mib = sum(r['packed_bytes'] for r in runs) / len(runs) / 2**20
        o = dict(
            index_mib=mib, breakeven_searches=mib / STAGE1[ds], stage1_mib=STAGE1[ds], stage2_mib=STAGE2[ds],
            scan_s_per_query=sum(r['scan_s_per_query'] for r in runs) / len(runs),
            ce17={'courier': PUB17['courier'][ds], 'exhaustive': 100 * scan['saq2_exhaustive_mean']['ndcg_at10'],
                  'fp32_exhaustive': 100 * scan['fp32_exhaustive']['ndcg_at10'], 'pac768': PUB17['pac768'][ds],
                  'pac192': PUB17['pac192'][ds], 'tiptoe': PUB17['tiptoe'][ds]},
            ce150={k: 100 * v['ndcg_at10'] for k, v in ce['systems'].items()},
            lateon={k: 100 * v['ndcg_at10'] for k, v in li['means'].items()},
            crecall={'courier': 100 * json.loads((res / ds / 'CE_150m.json').read_text())['systems']['courier']['qrels_candidate_recall'],
                     'exhaustive': 100 * scan['saq2_exhaustive_mean']['qrels_candidate_recall'],
                     'fp32_exhaustive': 100 * scan['fp32_exhaustive']['qrels_candidate_recall']})
        out[ds] = o
    (res.parent / 'SUMMARY.json').write_text(json.dumps(out, indent=1))
    f = lambda x: f'{x:.2f}'
    lines = ['| corpus | index MiB | break-even | scan s/q | COURIER 17M | download 17M | FP32 17M | COURIER 150M | download 150M | FP32 150M | PAC768 150M | PAC192 150M | Tiptoe 150M | LateOn on COURIER | LateOn on download |',
             '|---' * 15 + '|']
    for ds, o in out.items():
        lines.append('| ' + ' | '.join([ds, f(o['index_mib']), f(o['breakeven_searches']), f'{o["scan_s_per_query"]:.3f}',
                                        f(o['ce17']['courier']), f(o['ce17']['exhaustive']), f(o['ce17']['fp32_exhaustive']),
                                        f(o['ce150']['courier']), f(o['ce150']['exhaustive']), f(o['ce150']['fp32_exhaustive']),
                                        f(o['ce150']['pac768']), f(o['ce150']['pac192']), f(o['ce150']['tiptoe']),
                                        f(o['lateon']['courier']), f(o['lateon']['exhaustive'])]) + ' |')
    (res.parent / 'SUMMARY.md').write_text('\n'.join(lines) + '\n')
    print('\n'.join(lines))


if __name__ == '__main__':
    main()
