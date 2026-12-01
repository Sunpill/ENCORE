"""Communication and client storage of PILLAR on our corpora, from the Piano code it ships, next to the measured rows of
our Table IV accounting (COMM.json: online, precomputable keys, epoch = amortized hint streaming, MiB per search).

Piano (pianopir of both repos): a batch of b lookups splits the database into b/2 partitions and asks each for two
sub-queries; a sub-query uploads SetSize 4-byte offsets and downloads one entry; a partition of n rows keeps
ceil(ln2 (f+1)) ChunkSize primary and SetSize 3 floor(maxQ/SetSize) backup hints (tag 16 B, parity one entry, a backup
also its replacement entry), with ChunkSize the power of two >= 2 sqrt(n), maxQ = floor(sqrt(n) ln n), and one epoch
re-streams the database after maxQ/2 batches. The released-PACMANN variant (f = 8, rounding to 8, per-partition sizes)
must reproduce its own cost reports; PILLAR's fork uses f = 20, rounding to 30 and one size for all partitions.

PILLAR layouts (paper Fig. 12, Fig. 14-15, App. F.3/H; batch sizes of the released code):
  Bin 1-round (Fig. 12, bins_old.go): R = 10^6 rows of t <32-bit id, d floats>, batch 14, one batch per search.
  Bin 2-round (Fig. 13, PIR_bins.go): R rows of t 32-bit ids, batch 24, then the N-row embedding database in
        batches of min(3t, 3000), one batch if 3t <= 3000 and two otherwise, padded with dummies.
  Tree: per level l = 0..H-1 a cuckoo table (m = 2, load alpha = 0.5) of N_l (term, node) entries, row = term id,
        node id and r one-byte child bounds; the leaf level holds ceil(B/s) sub-block bounds; the embedding database
        holds ceil(N/s) rows of s vectors. Per search: m q* min(W, nodes_l) lookups per level and k_s embedding rows,
        in batches of 128 (the released --pir-batch-size), which reproduces the paper's Table 3 call counts.
N_l comes from pl_cost_counts.py on our clustered orders (three builds per encoder, averaged).
usage: pl_costmodel.py
"""
import json
import math
from pathlib import Path

HERE = Path(__file__).resolve().parent
SCRATCH = Path('LOCAL/scratch')
MIB, GIB = 1 << 20, 1 << 30
DS = ['nq', 'hotpotqa', 'msmarco', 'fever', 'climate-fever', 'dbpedia']
N = {'nq': 2681468, 'hotpotqa': 5233329, 'msmarco': 8841823, 'fever': 5416568, 'climate-fever': 5416593, 'dbpedia': 4635922}
TREE = {'C1': (64, 128, 2, 50, 16, 32), 'C2': (64, 128, 4, 50, 16, 64), 'C3': (16, 128, 8, 400, 8, 256),
        'C4': (64, 128, 8, 400, 4, 256), 'C5': (16, 8, 8, 400, 16, 256)}   # B, r, q*, W, s, k_s
M_CUCKOO, ALPHA, TREE_BATCH, BIN_BATCH, BIN_ROWS = 2, 0.5, 128, 14, 1_000_000
# PACMANN cost reports of our runs (Storage MB, offline KB/Q, online KB/Q): NQ pacmann_recovery2_0924/runs/
# fix{192,768}; MS MARCO msmarco_baselines_1103/pacmann_runs/pac{dim}_s1; others beir4_baselines_1103.
PAC_REPORT = {('nq', 192): (534.09375, 57179.941406, 2910), ('nq', 768): (1893.09375, 204214.101562, 7230),
              ('hotpotqa', 192): (799.8125, 75667.792969, 2880), ('hotpotqa', 768): (2833.8125, 270242.109375, 7200),
              ('msmarco', 192): (1039.9375, 94463.90625, 3720), ('msmarco', 768): (3685.9375, 337371.09375, 8040),
              ('fever', 192): (829.828125, 76773.691406, 2940), ('fever', 768): (2940.328125, 274191.796875, 7260),
              ('climate-fever', 192): (829.828125, 76774.042969, 2940), ('climate-fever', 768): (2940.328125, 274193.027344, 7260),
              ('dbpedia', 192): (771.5625, 71922.539062, 2760), ('dbpedia', 768): (2733.5625, 256866.210938, 7080)}


def round_up(x, k):
    return (x + k - 1) // k * k


def partition(n, entry, f, threads):
    """One Piano instance over n rows: (storage bytes, bytes per sub-query, maxQ)."""
    target = int(2 * math.sqrt(n))
    chunk = 1
    while chunk < target:
        chunk *= 2
    setsize = round_up(math.ceil(n / chunk), 4)
    primary = round_up(math.ceil(math.log(2) * (f + 1)) * chunk, threads)
    maxq = int(math.sqrt(n) * math.log(n))
    backup = setsize * round_up(3 * int(maxq / setsize), threads)
    return primary * (16 + entry) + backup * (16 + 2 * entry), setsize * 4 + entry, maxq


def batch_pir(n, entry, batch, f, threads, per_partition_sizes):
    """A batch-Piano database: storage, online bytes per batch, offline bytes per batch (epoch share)."""
    parts = max(batch // 2, 1)
    size = math.ceil(n / parts)
    parts = math.ceil(n / size)
    sizes = [size] * (parts - 1) + [n - size * (parts - 1)] if per_partition_sizes else [size] * parts
    stats = [partition(s, entry, f, threads) for s in sizes]
    storage = sum(s[0] for s in stats)
    online = sum(2 * s[1] for s in stats)
    offline = n * entry / (stats[0][2] // 2)
    return storage, online, offline


def pacmann_check():
    rows = []
    for (ds, dim), (st_mb, off_kb, on_kb) in PAC_REPORT.items():
        entry = dim * 4 + 32 * 4
        storage, online, offline = batch_pir(N[ds], entry, 32, 8, 8, True)
        rows.append((ds, dim, storage / MIB, st_mb, int(offline) * 60 / 1024, off_kb, online * 60 / 1024, on_kb))
        assert abs(storage / MIB - st_mb) < 1e-3 and abs(int(offline) * 60 / 1024 - off_kb) < 1e-3 and online * 60 / 1024 == on_kb, rows[-1]
    return rows


def pillar_db(n, entry, requests, batch):
    """requests: lookups per search, or a list of them, one per round on this database."""
    storage, online, offline = batch_pir(n, round_up(entry, 8), batch, 20, 30, False)
    rounds = requests if isinstance(requests, list) else [requests]
    batches = sum(math.ceil(q / batch) for q in rounds)
    return dict(rows=n, entry=round_up(entry, 8), requests=sum(rounds), batches=batches, storage=storage,
                online=batches * online, epoch=batches * offline, db_bytes=n * round_up(entry, 8))


def bin_cost(t, dim):
    return [pillar_db(BIN_ROWS, t * (4 + 4 * dim), BIN_BATCH, BIN_BATCH)]


def bin2_cost(ds, t, dim):
    batch = min(3 * t, 3000)
    rounds = 1 if 3 * t <= 3000 else 2
    return [pillar_db(BIN_ROWS, t * 4, 24, 24), pillar_db(N[ds], dim * 4, rounds * batch, batch)]


def tree_cost(ds, cfg, dim, counts, layout='formal'):
    """formal: one cuckoo table per level (rows carry term and node ids, m = 2 probes per lookup). code: the released
    layout, one stage-1 database over all internal levels and one stage-2 database, a row per (term, node) pair without
    ids (r bytes, or one word of sub-block bounds), found through a client-held (term, node) -> row table, one probe."""
    bsz, r, qstar, width, s, ks = TREE[cfg]
    shape = [v for v in counts['shapes'].values() if v['B'] == bsz and v['r'] == r]
    levels = shape[0]['levels']
    pairs = [sum(v['levels'][i]['pairs'] for v in shape) / len(shape) for i in range(len(levels))]
    if layout == 'formal':
        dbs = [pillar_db(math.ceil(pairs[lvl] / ALPHA), 8 + r, M_CUCKOO * qstar * min(width, info['nodes']), TREE_BATCH)
               for lvl, info in enumerate(levels[:-1])]
        dbs.append(pillar_db(math.ceil(pairs[-1] / ALPHA), 8 + math.ceil(bsz / s), M_CUCKOO * qstar * min(width, levels[-1]['nodes']), TREE_BATCH))
    else:
        dbs = [pillar_db(math.ceil(sum(pairs[:-1])), r, [qstar * min(width, info['nodes']) for info in levels[:-1]], TREE_BATCH),
               pillar_db(math.ceil(pairs[-1]), 8, qstar * min(width, levels[-1]['nodes']), TREE_BATCH)]
    dbs.append(pillar_db(math.ceil(N[ds] / s), s * dim * 4, ks, TREE_BATCH))
    return dbs, 16 * sum(pairs)


def total(dbs):
    return {k: sum(d[k] for d in dbs) for k in ('storage', 'online', 'epoch', 'requests', 'batches', 'db_bytes')}


KEY = 98_304   # InsPIRe key material in every bucket request, precomputable


def inspire_db(rows, width, lookups):
    """The same lookups over InsPIRe with our PBC batching: (3b+1)//2 buckets, every record in three, each bucket asked
    once. Sizes from lagg.py's rule, checked byte-exact on our measured shapes: request 294,912 + 8 dim0 (KEY of it
    precomputable), response ceil(limbs/2048) 12,288 with limbs = (8 width + 14)//15; dim0 from the average bucket load."""
    buckets = (3 * lookups + 1) // 2
    n = math.ceil(3 * rows / buckets)
    limbs = (8 * width + 14) // 15
    target = max(2048, min(n, math.isqrt(n * limbs - 1) + 1))
    dim0 = 1 << (target - 1).bit_length()
    request, response = 294_912 + 8 * dim0, -(-limbs // 2048) * 12_288
    return dict(buckets=buckets, records=n, dim0=dim0, online=buckets * (request - KEY + response), pre=buckets * KEY,
                server_bytes=3 * rows * width)


def inspire_tree(ds, cfg, dim, counts):
    bsz, r, qstar, width, s, ks = TREE[cfg]
    shape = [v for v in counts['shapes'].values() if v['B'] == bsz and v['r'] == r]
    levels = shape[0]['levels']
    pairs = [sum(v['levels'][i]['pairs'] for v in shape) / len(shape) for i in range(len(levels))]
    dbs = [inspire_db(math.ceil(pairs[lvl] / ALPHA), 8 + r, M_CUCKOO * qstar * min(width, info['nodes'])) for lvl, info in enumerate(levels[:-1])]
    dbs.append(inspire_db(math.ceil(pairs[-1] / ALPHA), 8 + math.ceil(bsz / s), M_CUCKOO * qstar * min(width, levels[-1]['nodes'])))
    dbs.append(inspire_db(math.ceil(N[ds] / s), s * dim * 4, ks))
    return dbs


def text_round(comm, name):
    s = comm['shapes'][name]
    return s['buckets'] * (s['request'] - s['key'] + s['response']), s['buckets'] * s['key']


def table(comm, out):
    """Per corpus: nDCG@10 with the 150M CE on the top 32, MiB per search (online, Pre., epoch), DB-dependent client
    state in GiB. Baseline and COURIER rows are the measured COMM.json rows; PILLAR rows add our R = 32 text round."""
    summary = json.loads((HERE.parent / 'index_download/results/SUMMARY.json').read_text())
    lines = []
    for ds in DS:
        quality = {enc: json.loads(p.read_text())['summary'] if (p := HERE / 'results' / f'{ds}_PILLAR_QUALITY{sfx}.json').exists() else None
                   for enc, sfx in (('denseon', ''), ('minilm', '_minilm'))}
        t32_on, t32_pre = text_round(comm, f'{ds}_text_32')
        ref = summary[ds]['ce150']
        meta = (12 + 2.25 + 30.05 * N[ds] / N['nq']) * MIB
        rows = []

        def measured(label, ndcg, key, state):
            c = comm['table'][ds][key]
            rows.append((label, ndcg, c['online'], c['pre'], c['epoch'], state))
        measured('COURIER SAQ2', ref['courier'], 'Ours SAQ2', meta)
        rows.append(('Download 2-bit index', ref['exhaustive'], t32_on / MIB, t32_pre / MIB, 0.0, summary[ds]['index_mib'] * MIB))
        measured('PACMANN 768 + CE', ref['pac768'], '[20] 768 + CE', PAC_REPORT[ds, 768][0] * MIB)
        measured('PACMANN PCA-192 + CE', ref['pac192'], '[20] PCA-192 + CE', PAC_REPORT[ds, 192][0] * MIB)
        measured('Tiptoe + CE', ref['tiptoe'], '[17] + CE', 1.5 * MIB)
        for enc, tag in (('denseon', 'DenseOn'), ('minilm', 'MiniLM')):
            q = quality[enc]

            def nd(v):
                return None if q is None else 100 * q[v]['150m']['ndcg_at10']
            for t in (250, 2500):
                for kind in ('bin1', 'bin2'):
                    c = out[ds][f'{kind}_t{t}_{enc}']
                    rows.append((f'PILLAR-Bin {kind[-1]}-round t={t} {tag} (beta3 | all terms)', (nd(f'bin_beta3_t{t}'), nd(f'bin_allterms_t{t}')),
                                 (c['online'] + t32_on) / MIB, t32_pre / MIB, c['epoch'] / MIB, c['storage']))
            for cfg in TREE:
                c = out[ds].get(f'tree_{cfg}_{enc}')
                if c:
                    rows.append((f'PILLAR-Tree {cfg} {tag} (q* | all terms)', (nd(f'tree_{cfg}_qstar'), nd(f'tree_{cfg}_allterms')),
                                 (c['online'] + t32_on) / MIB, t32_pre / MIB, c['epoch'] / MIB, c['storage'] + 4 * N[ds]))
        lines += [f'\n### {ds}\n', '| system | nDCG@10 +150M | online | Pre. | epoch | MiB/search | client state GiB |',
                  '|---|---|---|---|---|---|---|']
        for label, ndcg, on, pre, ep, state in rows:
            cell = ' / '.join('...' if x is None else f'{x:.2f}' for x in ndcg) if isinstance(ndcg, tuple) else f'{ndcg:.2f}'
            lines.append(f'| {label} | {cell} | {on:.2f} | {pre:.2f} | {ep:.2f} | {on + pre + ep:.2f} | {state / GIB:.2f} |')
    return '\n'.join(lines) + '\n'


def main():
    for row in pacmann_check():
        print('PACMANN check %-14s %3d  storage %.4f = %.4f MiB  offline/Q %.3f = %.3f KB  online/Q %.0f = %.0f KB' % row)
    comm = json.loads((SCRATCH / 'COMM.json').read_text())
    for ds, rows, width, look, name in (('nq', 4096, 239612, 128, 'nq_cluster_saq2_p128'), ('nq', N['nq'], 2048, 10, 'nq_text_10'),
                                        ('nq', N['nq'], 2048, 32, 'nq_text_32')):
        d, on = inspire_db(rows, width, look), text_round(comm, name)
        print(f'InsPIRe check {name}: rule {d["online"] / MIB:.4f} + {d["pre"] / MIB:.4f} MiB, measured {on[0] / MIB:.4f} + {on[1] / MIB:.4f} MiB, dim0 {d["dim0"]} vs {comm["shapes"][name]["dim0"]}')
    out = {}
    for ds in DS:
        res = {}
        for enc, dim in (('denseon', 768), ('minilm', 192), ('denseon192', 192)):
            p = HERE / 'results' / f'COST_COUNTS{"_minilm" if enc == "minilm" else ""}_{ds}.json'
            counts = json.loads(p.read_text()) if p.exists() else None
            for t in (250, 1000, 1500, 2000, 2500):
                res[f'bin1_t{t}_{enc}'] = total(bin_cost(t, dim))
                res[f'bin2_t{t}_{enc}'] = total(bin2_cost(ds, t, dim))
                for beta in (3, 14):
                    d = inspire_db(BIN_ROWS, t * (4 + 4 * dim), beta)
                    res[f'inspire_bin_b{beta}_t{t}_{enc}'] = dict(d, dbs=[d])
            if counts:
                for cfg in TREE:
                    dbs, _ = tree_cost(ds, cfg, dim, counts)
                    res[f'tree_{cfg}_{enc}'] = dict(total(dbs), dbs=dbs)
                    dbs, lookup = tree_cost(ds, cfg, dim, counts, 'code')
                    res[f'treecode_{cfg}_{enc}'] = dict(total(dbs), dbs=dbs, lookup_table=lookup)
                    dbs = inspire_tree(ds, cfg, dim, counts)
                    res[f'inspire_tree_{cfg}_{enc}'] = dict({k: sum(d[k] for d in dbs) for k in ('buckets', 'online', 'pre', 'server_bytes')}, dbs=dbs)
        out[ds] = res
    (HERE / 'results' / 'PILLAR_COST.json').write_text(json.dumps(dict(model=__doc__, cost=out), indent=1))
    for ds in DS:
        for k, v in ((k, v) for k, v in out[ds].items() if not k.startswith('inspire')):
            print(f"{ds:14s} {k:22s} storage {v['storage'] / GIB:9.2f} GiB  online {v['online'] / MIB:9.2f}  "
                  f"epoch {v['epoch'] / MIB:10.2f} MiB/search  requests {v['requests']:6d}  DB {v['db_bytes'] / GIB:9.2f} GiB")
    text = table(comm, out)
    (HERE / 'results' / 'PILLAR_COST.md').write_text(text, encoding='utf-8', newline='\n')
    print(text)


if __name__ == '__main__':
    main()
