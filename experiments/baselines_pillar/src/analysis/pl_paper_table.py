"""PILLAR at its paper settings with our encoder (DenseOn PCA-192; Bin R = 10^6, beta = 3, t of Table 4; Tree C1-C5 of
Table 3 with q*), next to COURIER and PACMANN PCA-192 on the six corpora: nDCG@10 of each system's own output and with
our CE on its top 32, MiB per search (online + Pre. + epoch, our Table IV accounting) and DB-dependent client state.
PILLAR's own output pays the K = 10 text round like the other baselines; its + CE rows pay the R = 32 round.
usage: pl_paper_table.py            (after pl_costmodel.py)
"""
import json
from pathlib import Path

from pl_costmodel import DS, GIB, MIB, N, PAC_REPORT, SCRATCH, TREE, text_round

HERE = Path(__file__).resolve().parent
NAME = {'nq': 'NQ', 'hotpotqa': 'HotpotQA', 'msmarco': 'MS MARCO', 'fever': 'FEVER', 'climate-fever': 'C-FEVER',
        'dbpedia': 'DBpedia'}
BIN_CFG = {'C1': 250, 'C2': 1500, 'C3': 2000, 'C4': 2500, 'C5': 1000}   # Table 4 docs per bin, R = 10^6
OWN_PAC192 = {'nq': 43.75, 'hotpotqa': 40.06, 'msmarco': 29.93, 'fever': 64.05, 'climate-fever': 28.48, 'dbpedia': 29.28}


def main():
    comm = json.loads((SCRATCH / 'COMM.json').read_text())
    cost = json.loads((HERE / 'results' / 'PILLAR_COST.json').read_text())['cost']
    summary = json.loads((HERE.parent / 'index_download/results/SUMMARY.json').read_text())
    quality = {}
    for ds in DS:
        for part in ('bin', 'tree'):
            p = HERE / 'results' / f'{ds}_PILLAR_QUALITY_denseon192_{part}.json'
            quality[ds, part] = json.loads(p.read_text())['summary'] if p.exists() else None
    rows = []   # (label, {ds: (own, ce17, ce150, MiB own, MiB ce, GiB)})

    def q(ds, part, variant, model):
        s = quality[ds, part]
        return None if s is None or variant not in s else 100 * s[variant][model]['ndcg_at10']

    def c(ds, key):
        r = comm['table'][ds][key]
        return r['online'] + r['pre'] + r['epoch']
    rows.append(('COURIER SAQ2 (+ CE)', {ds: (None, summary[ds]['ce17']['courier'], summary[ds]['ce150']['courier'], None,
                                              c(ds, 'Ours SAQ2'), (12 + 2.25 + 30.05 * N[ds] / N['nq']) / 1024) for ds in DS}))
    rows.append(('PACMANN PCA-192', {ds: (OWN_PAC192[ds], summary[ds]['ce17']['pac192'], summary[ds]['ce150']['pac192'],
                                          c(ds, '[20] PCA-192'), c(ds, '[20] PCA-192 + CE'), PAC_REPORT[ds, 192][0] / 1024) for ds in DS}))
    for name, part, variant, key in ([(f'PILLAR-Bin {k} (t={t}, beta=3)', 'bin', f'bin_beta3_t{t}', f'bin1_t{t}_denseon192') for k, t in BIN_CFG.items()]
                                     + [(f'PILLAR-Bin {k} (t={t}, <=14 terms, code)', 'bin', f'bin_code14_t{t}', f'bin1_t{t}_denseon192') for k, t in BIN_CFG.items()]
                                     + [(f'PILLAR-Tree {k} (q*={TREE[k][2]})', 'tree', f'tree_{k}_qstar', f'tree_{k}_denseon192') for k in TREE]):
        cells = {}
        for ds in DS:
            k = cost[ds].get(key)
            t10, t32 = text_round(comm, f'{ds}_text_10'), text_round(comm, f'{ds}_text_32')
            first = None if k is None else (k['online'] + k['epoch']) / MIB
            state = None if k is None else (k['storage'] + (4 * N[ds] if part == 'tree' else 0)) / GIB
            cells[ds] = (q(ds, part, variant, 'own'), q(ds, part, variant, '17m'), q(ds, part, variant, '150m'),
                         None if first is None else first + sum(t10) / MIB, None if first is None else first + sum(t32) / MIB, state)
        rows.append((name, cells))

    def fmt(x, nd=2):
        return '...' if x is None else f'{x:.{nd}f}'
    out = []
    for title, idx in (('nDCG@10, own output (PILLAR: cosine top 10; COURIER has no CE-free output)', 0),
                       ('nDCG@10, top 32 reranked by Ettin 17M', 1), ('nDCG@10, top 32 reranked by Ettin 150M', 2),
                       ('MiB per search, own output (K = 10 text round)', 3), ('MiB per search, + CE (R = 32 text round)', 4),
                       ('client state, GiB (Piano hints; COURIER public metadata)', 5)):
        out += [f'\n### {title}\n', '| system | ' + ' | '.join(NAME[d] for d in DS) + ' |', '|---|' + '---|' * len(DS)]
        for label, cells in rows:
            out.append(f'| {label} | ' + ' | '.join(fmt(cells[d][idx]) for d in DS) + ' |')
    text = '\n'.join(out) + '\n'
    (HERE / 'results' / 'PILLAR_PAPER.md').write_text(text, encoding='utf-8', newline='\n')
    print(text)


if __name__ == '__main__':
    main()
