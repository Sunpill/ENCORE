"""PIR database shapes of every system on InsPIRe with our PBC batching (3 copies of every record, (3b+1)//2 buckets
for b lookups, one query per bucket): COURIER SAQ2, PACMANN PCA-192 (20 graph steps of 96 records) and PILLAR Tree C3
PCA-192 (formal layout of pillar_cmp/pl_costmodel.inspire_tree), on the seven text corpora. Two scaled-down buckets of
PILLAR Bin (t = 250, 192-d) give its per-row cost; a full Bin bucket holds 600,000 rows of 193 KB and cannot be run.
usage: python plan_shapes.py   -> SHAPES_PLAN.json"""
import json
import math
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'pillar_cmp'))
import pl_costmodel as m  # noqa: E402

N = {'nq': 2681468, 'msmarco': 8841823, 'miracl': 32893221, 'dbpedia': 4635922, 'hotpotqa': 5233329, 'fever': 5416568, 'climate-fever': 5416593}
L = {ds: 16384 if ds == 'miracl' else 4096 for ds in N}
P = {ds: 64 if ds in ('msmarco', 'climate-fever') else 128 for ds in N}   # selected p
ENTRY = {ds: 236 if ds == 'dbpedia' else 244 for ds in N}   # SAQ2 entry bytes with document id
DIM = 192


def shape(name, system, corpus, db, rows, width, lookups, rounds=1):
    buckets = (3 * lookups + 1) // 2
    return dict(name=name, system=system, corpus=corpus, db=db, rows=rows, width=width, lookups=lookups,
                buckets=buckets, queries_per_search=rounds * buckets)


def main():
    plan = []
    for ds, n in N.items():
        m.N[ds] = n
        cap = (3 * n + 2 * L[ds] - 1) // (2 * L[ds])
        plan.append(shape(f'{ds}_pacmann192_step', 'PACMANN PCA-192', ds, 'graph records, one of 20 steps', n, DIM * 4 + 128, 96, rounds=20))
        counts = json.loads((HERE.parent / 'pillar_cmp/results' / f'COST_COUNTS_{ds}.json').read_text())
        bsz, r, qstar, width, s, ks = m.TREE['C3']
        same = [v for v in counts['shapes'].values() if v['B'] == bsz and v['r'] == r]
        levels = same[0]['levels']
        pairs = [sum(v['levels'][i]['pairs'] for v in same) / len(same) for i in range(len(levels))]
        tree = []
        for lvl, info in enumerate(levels):
            leaf = lvl == len(levels) - 1
            tree.append(shape(f'{ds}_pillar_c3_level{lvl}', 'PILLAR Tree C3 PCA-192', ds, f'tree level {lvl}' + (' (leaf)' if leaf else ''),
                              math.ceil(pairs[lvl] / m.ALPHA), 8 + (math.ceil(bsz / s) if leaf else r),
                              m.M_CUCKOO * qstar * min(width, info['nodes'])))
        tree.append(shape(f'{ds}_pillar_c3_emb', 'PILLAR Tree C3 PCA-192', ds, 'embedding sub-blocks', math.ceil(n / s), s * DIM * 4, ks))
        model = m.inspire_tree(ds, 'C3', DIM, counts)
        assert [t['buckets'] for t in tree] == [d['buckets'] for d in model]
        plan += tree
        plan.append(shape(f'{ds}_ours_cluster', 'COURIER SAQ2', ds, 'padded clusters', L[ds], cap * ENTRY[ds] + 4, P[ds]))
        plan.append(shape(f'{ds}_ours_text32', 'COURIER SAQ2', ds, 'documents, R = 32', n, 2048, 32))
        plan.append(shape(f'{ds}_text10', 'Document round, K = 10', ds, 'documents, K = 10 (rows without the reranker)', n, 2048, 10))
        if ds == 'nq':
            for rows in (2048, 4096):
                plan.append(dict(name=f'bin192_t250_rows{rows}', system='PILLAR Bin t=250 PCA-192 (scaled-down bucket)', corpus='any',
                                 db=f'{rows} of the 600,000 rows of one bucket', records=rows, width=250 * (4 + 4 * DIM), lookups=3,
                                 buckets=5, queries_per_search=5))
    (HERE / 'SHAPES_PLAN.json').write_text(json.dumps(plan, indent=1) + '\n')
    for p in plan:
        load = p.get('records') or math.ceil(3 * p['rows'] / p['buckets'])
        print(f"{p['name']:28s} buckets {p['buckets']:5d}  queries/search {p['queries_per_search']:5d}  about {load:8d} records x {p['width']:7d} B"
              f" = {load * p['width'] / 2**20:9.1f} MiB per bucket")


if __name__ == '__main__':
    main()
