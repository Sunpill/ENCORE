"""Two what-ifs for PILLAR, MiB per search with the text round of each output (R = 32, as COURIER with its CE):
  single search: Piano cannot spread its hint preprocessing, so one search streams every PIR database once;
  InsPIRe: PILLAR's lookups on our PIR and PBC batching (no client hint), with our measured-shape size rule.
usage: pl_pir_swap.py            (after pl_costmodel.py)
"""
import json
from pathlib import Path

from pl_costmodel import DS, GIB, MIB, SCRATCH, text_round

HERE = Path(__file__).resolve().parent
PAC_DB_MB = {('nq', 192): 2291.293457, ('nq', 768): 8183.190918, ('hotpotqa', 192): 4471.838745, ('hotpotqa', 768): 15970.852661,
             ('msmarco', 192): 7555.268677, ('msmarco', 768): 26983.102417, ('fever', 192): 4628.415039, ('fever', 768): 16530.053711,
             ('climate-fever', 192): 4628.436401, ('climate-fever', 768): 16530.130005, ('dbpedia', 192): 3961.359131,
             ('dbpedia', 768): 14147.711182}   # PACMANN cost reports, "DB Size (MB)"


def main():
    comm = json.loads((SCRATCH / 'COMM.json').read_text())
    cost = json.loads((HERE / 'results' / 'PILLAR_COST.json').read_text())['cost']
    lines = []
    for ds in DS:
        t32 = sum(text_round(comm, f'{ds}_text_32')) / MIB
        lines += [f'\n### {ds}\n', '| system | amortized (MiB) | single search (MiB) | client hint (GiB) | on InsPIRe (MiB) | InsPIRe buckets | InsPIRe server copy (GiB) |',
                  '|---|---|---|---|---|---|---|']
        c = comm['table'][ds]['Ours SAQ2']
        lines.append(f"| COURIER SAQ2 | {c['online'] + c['pre']:.2f} | {c['online'] + c['pre']:.2f} | 0 | {c['online'] + c['pre']:.2f} | | |")
        for dim, key in ((768, '[20] 768 + CE'), (192, '[20] PCA-192 + CE')):
            c = comm['table'][ds][key]
            lines.append(f"| PACMANN {dim} + CE | {c['online'] + c['pre'] + c['epoch']:.2f} | {c['online'] + c['pre'] + PAC_DB_MB[ds, dim]:.2f} | | | | |")
        for enc, tag in (('denseon', '768-d'), ('denseon192', '192-d')):
            for name, piano, insp in ([(f'Tree {k}', f'tree_{k}_{enc}', f'inspire_tree_{k}_{enc}') for k in ('C3', 'C4', 'C5')]
                                      + [(f'Bin beta=3 t={t}', f'bin1_t{t}_{enc}', f'inspire_bin_b3_t{t}_{enc}') for t in (250, 2500)]):
                p, q = cost[ds].get(piano), cost[ds].get(insp)
                if p is None:
                    lines.append(f'| PILLAR {name} {tag} | ... | ... | ... | ... | | |')
                    continue
                amort = (p['online'] + p['epoch']) / MIB + t32
                single = (p['online'] + p['db_bytes']) / MIB + t32
                lines.append(f"| PILLAR {name} {tag} | {amort:.2f} | {single:.2f} | {p['storage'] / GIB:.2f} | "
                             f"{(q['online'] + q['pre']) / MIB + t32:.2f} | {q['buckets']} | {q['server_bytes'] / GIB:.2f} |")
    text = '\n'.join(lines) + '\n'
    (HERE / 'results' / 'PILLAR_PIR_SWAP.md').write_text(text, encoding='utf-8', newline='\n')
    print(text)


if __name__ == '__main__':
    main()
