"""Turn the search binary's candidate TSV and the exact FP32 pool into R=32 candidate files."""
import argparse, csv, json, math
from pathlib import Path


def save(path, value):
    path = Path(path)
    tmp = path.with_name(path.name + '.tmp')
    tmp.write_text(json.dumps(value, indent=2, ensure_ascii=False), encoding='utf-8')
    tmp.replace(path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('prepared', type=Path)
    ap.add_argument('tsv', type=Path)
    ap.add_argument('p', type=int)
    ap.add_argument('output', type=Path)
    ap.add_argument('esti_output', type=Path)
    args = ap.parse_args()
    import numpy as np

    qids = json.loads((args.prepared / 'query_ids.json').read_text())
    ids = json.loads((args.prepared / 'doc_ids.json').read_text())
    assignment = np.fromfile(args.prepared / 'assignment_strict_cap1.5.u32', dtype=np.uint32)
    probes = np.load(args.prepared / 'qcells.npy')
    routed = {q: [] for q in qids}
    prior = {q: math.inf for q in qids}
    with args.tsv.open() as f:
        for row in csv.DictReader(f, delimiter='\t'):
            qi, di = int(row['query_row']), int(row['document_row'])
            value = float(row['cosine_estimate'])
            q = qids[qi]
            assert math.isfinite(value) and value <= prior[q] + 1e-7, (q, value, prior[q])
            assert assignment[di] in probes[qi, :args.p]
            prior[q] = value
            routed[q].append(ids[di])
    assert all(len(v) == len(set(v)) <= 256 for v in routed.values())
    saq = dict(name='strict_cap1.5__saq_b2__p%d' % args.p, policy='strict_cap1.5', selector='saq_b2',
               p=args.p, routed={q: routed[q][:32] for q in qids})
    exact = json.loads((args.prepared / 'exact_candidates.json').read_text())['configs'][0]
    exact = dict(exact, routed={q: exact['routed'][q][:32] for q in qids})
    save(args.output, dict(qids=qids, configs=[saq, exact]))
    save(args.esti_output, dict(qids=qids, configs=[dict(saq, name=saq['name'] + '__esti_only',
                                                         selector='saq_b2_estimator_only')]))
    print(json.dumps(dict(queries=len(qids), saq_lists=len(saq['routed']),
                          min_candidates=min(len(v) for v in saq['routed'].values()))))


if __name__ == '__main__':
    main()
