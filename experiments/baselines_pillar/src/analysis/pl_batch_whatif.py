"""PILLAR on Piano with the hints amortized as in pl_costmodel.py, changing only how one round's lookups are batched:
  code: the released batches of 128 lookups (Bin: 14), each over b/2 partitions with two sub-queries per partition;
  (A) no batching: one Piano instance over the whole database and one query per lookup (fixed count, nothing dropped);
  (B) one batch per round: the round's b lookups in one batch over b/2 partitions (still two sub-queries per partition);
  (C) our PBC batching: (3b+1)//2 buckets holding every record three times, one Piano instance per bucket, each bucket
      queried once per search (nothing dropped, fixed shape); an epoch ends when a bucket's query budget is used up.
Each database's epoch share is its size times the fraction of its query budget one search uses. MiB per search include
the R = 32 text round; GiB are the client's hints.
usage: pl_batch_whatif.py
"""
import json
import math
from pathlib import Path

from pl_costmodel import ALPHA, BIN_ROWS, DS, GIB, M_CUCKOO, MIB, N, SCRATCH, TREE, batch_pir, partition, round_up, text_round

HERE = Path(__file__).resolve().parent


def dbs_of(ds, cfg, dim, counts):
    """(rows, entry bytes, lookups per search) of each PIR database of PILLAR-Tree, formal layout."""
    bsz, r, qstar, width, s, ks = TREE[cfg]
    shape = [v for v in counts['shapes'].values() if v['B'] == bsz and v['r'] == r]
    levels = shape[0]['levels']
    pairs = [sum(v['levels'][i]['pairs'] for v in shape) / len(shape) for i in range(len(levels))]
    out = [(math.ceil(pairs[l] / ALPHA), 8 + r, M_CUCKOO * qstar * min(width, info['nodes'])) for l, info in enumerate(levels[:-1])]
    out.append((math.ceil(pairs[-1] / ALPHA), 8 + math.ceil(bsz / s), M_CUCKOO * qstar * min(width, levels[-1]['nodes'])))
    out.append((math.ceil(N[ds] / s), s * dim * 4, ks))
    return out


def cost(dbs, mode, batch=128):
    storage = online = epoch = 0.0
    for rows, entry, look in dbs:
        entry = round_up(entry, 8)
        if mode == 'C':
            buckets = (3 * look + 1) // 2
            st, per_query, maxq = partition(math.ceil(3 * rows / buckets), entry, 20, 30)
            storage += buckets * st
            online += buckets * per_query
            epoch += 3 * rows * entry / maxq
        elif mode == 'A':
            st, per_query, maxq = partition(rows, entry, 20, 30)
            storage += st
            online += look * per_query
            epoch += rows * entry * look / maxq
        else:
            b = batch if mode == 'code' else look
            st, per_batch, off = batch_pir(rows, entry, b, 20, 30, False)
            batches = math.ceil(look / b)
            storage += st
            online += batches * per_batch
            epoch += batches * off
    return storage, online, epoch


def main():
    comm = json.loads((SCRATCH / 'COMM.json').read_text())
    lines = []
    for ds in DS:
        t32 = sum(text_round(comm, f'{ds}_text_32'))
        counts = json.loads((HERE / 'results' / f'COST_COUNTS_{ds}.json').read_text())
        c = comm['table'][ds]['Ours SAQ2']
        lines += [f'\n### {ds}\n', '| system | code: MiB / GiB | (A) one query per lookup: MiB / GiB | (B) one batch per round: MiB / GiB | (C) our PBC: MiB / GiB |',
                  '|---|---|---|---|---|', f"| COURIER SAQ2 | {c['online'] + c['pre']:.1f} / 0 | | | |"]
        for dim in (768, 192):
            rows = [(f'Tree {k}', dbs_of(ds, k, dim, counts), 128) for k in ('C3', 'C4', 'C5')]
            rows += [(f'Bin beta=3 t={t}', [(BIN_ROWS, t * (4 + 4 * dim), 3)], 14) for t in (250, 2500)]
            for name, dbs, batch in rows:
                cells = []
                for mode in ('code', 'A', 'B', 'C'):
                    st, on, ep = cost(dbs, mode, batch)
                    cells.append(f'{(on + ep + t32) / MIB:.1f} / {st / GIB:.2f}')
                lines.append(f'| PILLAR {name} {dim}-d | ' + ' | '.join(cells) + ' |')
    text = '\n'.join(lines) + '\n'
    (HERE / 'results' / 'PILLAR_BATCH_WHATIF.md').write_text(text, encoding='utf-8', newline='\n')
    print(text)


if __name__ == '__main__':
    main()
