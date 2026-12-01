"""Rebuild table_data.json so that build_tables.py reproduces the committed tables.

Sources, all archived next to this file:
  r32_extract.json         run r32_sweep_0922: FP32, SAQ1 and SAQ2 at R=32
                           and the probe count selected under the cost cap p<=128
  native_sweep_data.json   ColBERTv2 at two probes per query token and 8,192 candidates
  table_data.json (previous) corpus sizes and the physical-storage rows, which do not
                           depend on p or R
"""
import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
ORDER = ['nq', 'hotpotqa', 'msmarco', 'fever', 'climate-fever', 'dbpedia']
METRICS = ('mrr_at10', 'ndcg_at10', 'ann_top10_agreement', 'ann_recall_at10', 'qrels_candidate_recall')


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def means(row: dict) -> dict:
    return {k: row[k] for k in METRICS if k in row}


def main() -> None:
    old = json.loads((HERE / 'table_data.json').read_text(encoding='utf-8'))
    ext = json.loads((HERE / 'r32_extract.json').read_text(encoding='utf-8'))
    nat = json.loads((HERE / 'native_sweep_data.json').read_text(encoding='utf-8'))['datasets']
    out = {'schema': 'courier-table-data-v2-r32', 'R': 32, 'probe_cap': 128,
           'sources': {'r32_extract.json': sha(HERE / 'r32_extract.json'),
                       'native_sweep_data.json': sha(HERE / 'native_sweep_data.json'),
                       'previous_table_data.json': sha(HERE / 'table_data.json')},
           'fresh': {}, 'native': {}}
    for ds in ORDER:
        e = ext['datasets'][ds]
        p = e['selected_p']
        fp32 = next(r for r in e['probe_fp32'] if r['p'] == p)
        quant = {float(r['bits']): r for r in e['quantization']}
        rows = [dict(selector='exact_fp32', p=p, R=32, means=means(fp32)),
                dict(selector='saq_b1', p=p, R=32, means=means(quant[1.0])),
                dict(selector='saq_b2', p=p, R=32, means=means(quant[2.0]))]
        out['fresh'][ds] = dict(N=old['fresh'][ds]['N'], p=p, R=32, rows=rows,
                                storage=old['fresh'][ds]['storage'], sources=e['sources'])
        configs = nat[ds]['configs']
        out['native'][ds] = dict(matched=[configs['b1_p2_r8192'], configs['b2_p2_r8192']],
                                 courier=dict(selector='saq_b2', p=p, R=32, means=means(quant[2.0])),
                                 alignment=old['native'][ds].get('alignment'),
                                 audit_sha256=old['native'][ds].get('audit_sha256'),
                                 source_path=nat[ds]['source_path'], source_sha256=nat[ds]['source_sha256'])
    (HERE / 'table_data.json').write_text(json.dumps(out, indent=2) + '\n', encoding='utf-8')
    print('table_data.json rebuilt:', {ds: out['fresh'][ds]['p'] for ds in ORDER})


if __name__ == '__main__':
    main()
