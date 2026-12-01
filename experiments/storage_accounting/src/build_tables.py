"""Reproduce evaluation tables from archived, verified aggregate measurements (table_data.json).

Regenerates table_quality.tex, table_storage.tex, table_native.tex and table_native_storage.tex.
Run refresh_table_data.py first when the underlying runs change.
"""
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
DATA = json.loads((HERE / 'table_data.json').read_text(encoding='utf-8'))
ORDER = ['nq', 'hotpotqa', 'msmarco', 'fever', 'climate-fever', 'dbpedia']
NAMES = {'nq': 'NQ', 'hotpotqa': 'Hotpot', 'msmarco': 'MARCO', 'fever': 'FEVER',
         'climate-fever': 'C-FEVER', 'dbpedia': 'DBpedia'}


def write(name, text):
    (HERE / name).write_text(text.strip() + '\n', encoding='utf-8')


def grouped(blocks):
    """Join per-corpus row blocks with a thin rule between them."""
    return ('\n' + r'\addlinespace' + '\n').join('\n'.join(b) for b in blocks)


def pct(x):
    return f'{100 * x:.2f}'


quality, storage = [], []
for ds in ORDER:
    v = DATA['fresh'][ds]
    rows = {r['selector']: r['means'] for r in v['rows']}
    block = []
    for i, (label, selector) in enumerate((('FP32', 'exact_fp32'), ('SAQ1', 'saq_b1'), ('SAQ2', 'saq_b2'))):
        m = rows[selector]
        head = f"{NAMES[ds]} & {v['N'] / 1e6:.2f} & {v['p']}" if i == 0 else ' & &'
        block.append(f"{head} & {label} & {pct(m['mrr_at10'])} & {pct(m['ndcg_at10'])} \\\\")
    quality.append(block)
    one, two = [next(r for r in v['storage'] if r['nominal_average_bits'] == b) for b in (1, 2)]
    storage.append(f"{NAMES[ds]} & {one['record_bytes']}/{two['record_bytes']} & "
                   f"{two['fp32_padded_embedding_db_bytes'] / 2 ** 30:.2f} & {two['embedding_db_bytes'] / 2 ** 30:.2f} & "
                   f"{two['actual_embedding_db_compression']:.2f}$\\times$ \\\\")
write('table_quality.tex', r'''
\begin{table}[t]
\centering\footnotesize
\setlength{\tabcolsep}{4pt}
\caption{Final retrieval quality on six full corpora, 400 queries each (scores $\times100$), at $R=32$ and the probe count $p$ that the selection rule picks under the cost cap $p\le128$ (Section~\ref{sec:recall_quality}). All rows use the same capacity-bounded assignment, 2\,KiB texts and cross-encoder. SAQ1/2 denote one/two average bits per dimension.}
\label{tab:eval_quality}
\begin{tabular}{lrrlrr}
\toprule
Corpus & $N$ (M) & $p$ & Repr. & MRR@10 & nDCG@10 \\
\midrule
''' + grouped(quality) + r'''
\bottomrule
\end{tabular}
\end{table}
''')
write('table_storage.tex', r'''
\begin{table}[t]
\centering
\footnotesize
\setlength{\tabcolsep}{3pt}
\caption{Physical first-stage storage. Entry sizes include identifiers and SAQ metadata. Database sizes include fixed-capacity cluster padding, before PBC replication and cryptographic encoding; document text is a separate database.}
\label{tab:eval_storage}
\begin{tabular}{lrrrr}
\toprule
& Entry bytes & \multicolumn{2}{c}{Cluster DB (GiB)} & Reduction \\
Corpus & SAQ1/2 & FP32 & SAQ2 & FP32/SAQ2 \\
\midrule
''' + '\n'.join(storage) + r'''
\bottomrule
\end{tabular}
\end{table}
''')

native = []
for ds in ORDER:
    v = DATA['native'][ds]
    one, two = sorted(v['matched'], key=lambda r: r['bits'])
    entries = [('ColBERTv2 1-bit', one['means']), ('ColBERTv2 2-bit', two['means']),
               (r'\ours{} SAQ2', v['courier']['means'])]
    best = {k: max(m[k] for _, m in entries) for k in ('mrr_at10', 'ndcg_at10')}
    block = []
    for i, (label, m) in enumerate(entries):
        head = NAMES[ds] if i == 0 else ''
        cells = [r'\textbf{' + pct(m[k]) + '}' if m[k] == best[k] else pct(m[k]) for k in ('mrr_at10', 'ndcg_at10')]
        block.append(f"{head} & {label} & {cells[0]} & {cells[1]} \\\\")
    native.append(block)
write('table_native.tex', r'''
\begin{table}[t]
\centering\footnotesize
\setlength{\tabcolsep}{4pt}
\caption{ColBERTv2 at two probes per query token and 8,192 candidates, with one- or two-bit residuals; \ours{} uses SAQ2 at its Table~\ref{tab:eval_quality} setting. Same 400 queries and qrels per corpus; scores $\times100$, best per corpus in bold.}
\label{tab:eval_native}
\begin{tabular}{llrr}
\toprule
Corpus & Pipeline & MRR@10 & nDCG@10 \\
\midrule
''' + grouped(native) + r'''
\bottomrule
\end{tabular}
\end{table}
''')

payload = json.loads((HERE / 'native_storage_data.json').read_text(encoding='utf-8'))
rows = []
for row in payload['rows']:
    rows.append(f"{NAMES[row['dataset']]} & {row['mean_document_tokens']:.1f} & "
                f"{row['b1_code_plus_residual_bytes'] / 2 ** 30:.2f} & "
                f"{row['b2_code_plus_residual_bytes'] / 2 ** 30:.2f} & "
                f"{row['courier_saq2_padded_embedding_db_bytes'] / 2 ** 30:.2f} " + r'\\')
write('table_native_storage.tex', r'''
\begin{table}[t]
\centering
\footnotesize
\setlength{\tabcolsep}{3pt}
\caption{Stored representation volumes, in GiB. Native ColBERTv2 counts unpadded centroid IDs and packed residuals; \ours{} counts SAQ2 entries with cluster-capacity padding. Native posting lists, document offsets, and codec parameters are excluded. Neither column includes text, PBC replication, or cryptographic expansion. This is not a complete-index or PIR-latency comparison.}
\label{tab:eval_native_storage}
\begin{tabular}{lrrrr}
\toprule
& Stored tokens & \multicolumn{2}{c}{Native payload} & \ours{} \\
Corpus & per document & 1-bit & 2-bit & SAQ2 \\
\midrule
''' + '\n'.join(rows) + r'''
\bottomrule
\end{tabular}
\end{table}
''')
print('regenerated table_quality, table_storage, table_native, table_native_storage')
