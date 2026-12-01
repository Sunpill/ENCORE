"""Six-corpus nDCG@10 table: our PILLAR re-implementation (DenseOn adaptation and released MiniLM) next to COURIER,
PACMANN, Tiptoe and the exhaustive references of index_download (same 400 queries, same R = 32, same CE).
usage: pl_agg.py            (reads results/*_PILLAR_QUALITY*.json and ../index_download/results/SUMMARY.json)
"""
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
DS = ['nq', 'hotpotqa', 'msmarco', 'fever', 'climate-fever', 'dbpedia']
NAME = {'nq': 'NQ', 'hotpotqa': 'HotpotQA', 'msmarco': 'MS MARCO', 'fever': 'FEVER', 'climate-fever': 'C-FEVER',
        'dbpedia': 'DBpedia'}
TREES = ['C1', 'C2', 'C3', 'C4', 'C5']
DENSEON_EXHAUSTIVE = {'nq': 57.81, 'hotpotqa': 75.00, 'msmarco': 44.21, 'fever': 90.94, 'climate-fever': 36.78,
                      'dbpedia': 44.55}   # FP32 cosine over the whole corpus, no reranker (data_3run/TABLES.md)


def pct(x):
    return f'{100 * x:.2f}'


def load(ds, encoder):
    p = HERE / 'results' / f'{ds}_PILLAR_QUALITY{"" if encoder == "denseon" else "_" + encoder}.json'
    return json.loads(p.read_text())['summary'] if p.exists() else None


def best_tree(s, mode, part):
    return max(TREES, key=lambda c: s[f'tree_{c}_{mode}'][part]['ndcg_at10'])


def main():
    ref = json.loads((HERE.parent / 'index_download/results/SUMMARY.json').read_text())
    res = {(ds, e): load(ds, e) for ds in DS for e in ('denseon', 'minilm')}
    out = []

    def table(title, rows):
        out.append(f'\n### {title}\n')
        out.append('| system | ' + ' | '.join(NAME[d] for d in DS) + ' |')
        out.append('|---|' + '---|' * len(DS))
        for label, f in rows:
            out.append(f'| {label} | ' + ' | '.join(f(d) for d in DS) + ' |')

    def r(system, ce):
        return lambda d: f"{ref[d][ce][system]:.2f}"

    def pl(encoder, variant, part):
        def f(d):
            s = res[d, encoder]
            if s is None:
                return '...'
            v = variant(s, part) if callable(variant) else variant
            return pct(s[v][part]['ndcg_at10']) + (f' ({v.split("_")[1]})' if callable(variant) else '')
        return f

    for ce, part in (('ce150', '150m'), ('ce17', '17m')):
        rows = [('COURIER', r('courier', ce)), ('FP32 exhaustive', r('fp32_exhaustive', ce)),
                ('PACMANN 768', r('pac768', ce)), ('PACMANN 192', r('pac192', ce)), ('Tiptoe', r('tiptoe', ce)),
                ('BM25 exhaustive', pl('denseon', 'bm25', part))]
        for enc, tag in (('denseon', 'DenseOn'), ('minilm', 'MiniLM')):
            rows += [(f'PILLAR-Bin paper (beta=3, t=2500), {tag}', pl(enc, 'bin_beta3_t2500', part)),
                     (f'PILLAR-Bin code (all terms, t=2500), {tag}', pl(enc, 'bin_allterms_t2500', part)),
                     (f'PILLAR-Tree paper (q*, best of C1-C5), {tag}', pl(enc, lambda s, p: f'tree_{best_tree(s, "qstar", p)}_qstar', part)),
                     (f'PILLAR-Tree code (all terms, best of C1-C5), {tag}', pl(enc, lambda s, p: f'tree_{best_tree(s, "allterms", p)}_allterms', part))]
        table(f'nDCG@10, top-32 reranked by Ettin {part.upper()}', rows)

    rows = [('DenseOn exhaustive', lambda d: f'{DENSEON_EXHAUSTIVE[d]:.2f}'),
            ('PACMANN 768 (own)',lambda d: f"{100 * json.loads((HERE.parent / 'index_download/results' / d / 'CE_150m.json').read_text())['own_systems']['pac768']['ndcg_at10']:.2f}"),
            ('BM25 exhaustive', pl('denseon', 'bm25', 'own'))]
    for enc, tag in (('denseon', 'DenseOn'), ('minilm', 'MiniLM')):
        rows += [(f'PILLAR-Bin paper (beta=3, t=2500), {tag}', pl(enc, 'bin_beta3_t2500', 'own')),
                 (f'PILLAR-Bin code (all terms, t=2500), {tag}', pl(enc, 'bin_allterms_t2500', 'own')),
                 (f'PILLAR-Tree paper (q*, best of C1-C5), {tag}', pl(enc, lambda s, p: f'tree_{best_tree(s, "qstar", p)}_qstar', 'own')),
                 (f'PILLAR-Tree code (all terms, best of C1-C5), {tag}', pl(enc, lambda s, p: f'tree_{best_tree(s, "allterms", p)}_allterms', 'own'))]
    table('nDCG@10 without a reranker (each system\'s own order; PILLAR = cosine over its pool)', rows)

    out.append('\n### Every variant (own / Crec@32 / +17M / +150M nDCG@10, mean pool)\n')
    for d in DS:
        for enc in ('denseon', 'minilm'):
            s = res[d, enc]
            if s is None:
                continue
            out.append(f'\n{NAME[d]}, {enc}\n')
            out.append('| variant | runs | pool | own | Crec@32 | +17M | +150M |')
            out.append('|---|---|---|---|---|---|---|')
            for v in sorted(s):
                x = s[v]
                pool = '' if x['mean_pool'] is None else f"{x['mean_pool']:.0f}"
                out.append(f"| {v} | {x['runs']} | {pool} | {pct(x['own']['ndcg_at10'])} | "
                           f"{pct(x['own']['qrels_candidate_recall'])} | {pct(x['17m']['ndcg_at10'])} | {pct(x['150m']['ndcg_at10'])} |")
    text = '\n'.join(out) + '\n'
    (HERE / 'results' / 'PILLAR_CMP.md').write_text(text, encoding='utf-8', newline='\n')
    print(text)


if __name__ == '__main__':
    main()
