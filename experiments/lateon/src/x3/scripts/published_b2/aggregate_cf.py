"""Climate-FEVER per-search totals.

Stage-1 comes from the real page store, built and gated like NQ's. Stage-2 and Stage-3 come from
shape_bench: their real stores (32.5 GiB document, 11.1 GiB text) were not built, so the per-bucket
LENGTHS were measured on synthetic records of the exact public geometry. The two are labelled
differently throughout and never merged into a single "measured" claim.
"""
import argparse
import json
from pathlib import Path

MIB = 1 << 20
COURIER_TOTAL, COURIER_STAGE1 = 218.81, 198.75


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--root', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    args = p.parse_args()
    R = args.root
    cluster = {}
    for nb in (1, 2):
        f = R / f'results/bench_cf_b{nb}/COMPLETE.json'
        if not f.exists():
            continue
        for c in json.loads(f.read_text())['cases']:
            pl, r = c['planned'], c['results']
            pb = r['payload_bytes']
            cluster[(nb, pl['nprobe'])] = dict(
                buckets=pl['buckets'], bucket_records=pl['records'], dim0=pl['dim0'],
                fixed_page_batch=pl['pbc_batch'],
                request=int(pb['request_bytes']['mean']), response=int(pb['response_bytes']['mean']),
                key=int(pb['key_bytes']['mean']),
                deterministic=all(pb[k]['minimum'] == pb[k]['maximum'] for k in pb),
                trials=len(r['trials']),
                field_parity=sum(1 for t in r['trials'] if t.get('whole_response_field_parity')),
                byte_parity=sum(1 for t in r['trials'] if t.get('record_byte_parity')),
                provenance='MEASURED on the real Climate-FEVER page store (built + gated)')
    shapes = {}
    sf = R / 'results/shapes_cf/SHAPES.json'
    if sf.exists():
        for c in json.loads(sf.read_text())['cases']:
            pb = c['payload_bytes']
            shapes[c['case']] = dict(
                buckets=c['buckets'], bucket_records=c['records'], dim0=c['dim0'],
                record_bytes=c['record_bytes'],
                request=int(pb['request_bytes']['mean']), response=int(pb['response_bytes']['mean']),
                key=int(pb['key_bytes']['mean']),
                deterministic=all(pb[k]['minimum'] == pb[k]['maximum'] for k in pb),
                trials=c['trials'], field_parity=c['field_parity'], byte_parity=c['byte_parity'],
                provenance='SHAPE MEASURED on synthetic records of the exact public geometry; the '
                           'real store was not built')
    totals = {}
    for nb in (1, 2):
        for R_ in (8192, 256, 32):
            dk = f'cf_doc_R{R_}_b{nb}'
            if dk not in shapes or 'cf_text_K10' not in shapes:
                continue
            for probe in (1, 2, 4, 8):
                if (nb, probe) not in cluster:
                    continue
                cl, doc, tx = cluster[(nb, probe)], shapes[dk], shapes['cf_text_K10']
                parts = {}
                for name, s in (('cluster', cl), ('document', doc), ('text', tx)):
                    b = s['buckets']
                    parts[name] = dict(buckets=b, request_bytes=s['request'],
                                       response_bytes=s['response'], dim0=s['dim0'],
                                       bytes=b * (s['request'] + s['response']),
                                       mib=b * (s['request'] + s['response']) / MIB,
                                       provenance=s['provenance'])
                tot = sum(v['bytes'] for v in parts.values())
                totals[f'cf_b{nb}_p{probe}_R{R_}'] = dict(
                    corpus='climate-fever', nbits=nb, nprobe=probe, candidates=R_,
                    stages=parts, total_bytes=tot, total_mib=tot / MIB,
                    vs_courier_total=tot / MIB / COURIER_TOTAL,
                    vs_courier_stage1=parts['cluster']['mib'] / COURIER_STAGE1,
                    stage1_is_measured_on_real_store=True,
                    stage23_is_shape_measured_only=True)
    out = dict(cluster_measured={f'b{k[0]}_p{k[1]}': v for k, v in cluster.items()},
               stage23_shapes=shapes, totals=totals,
               baselines=dict(courier_total_mib=COURIER_TOTAL, courier_stage1_mib=COURIER_STAGE1),
               accounting='total = sum over stages of buckets * (request + response); key is a '
                          'prefix of request and is not a separate term',
               labels=dict(
                   measured='Stage-1 per-bucket lengths and record recovery, on the real store',
                   shape_measured='Stage-2/Stage-3 per-bucket lengths, on synthetic records of the '
                                  'identical public geometry (validated against NQ: the same method '
                                  'reproduced the real NQ text bucket exactly)',
                   arithmetic='per-bucket lengths multiplied by public bucket counts, stage sums, ratios',
                   unmeasured='Climate-FEVER Stage-2/Stage-3 record recovery through a real store; '
                              'those stores were never built. Full-search end-to-end. Retrieval '
                              'quality at these budgets.'))
    args.out.write_text(json.dumps(out, indent=2))
    for k in sorted(totals, key=lambda k: (totals[k]['nbits'], totals[k]['nprobe'], -totals[k]['candidates'])):
        r = totals[k]
        print('%-22s total %9.2f MiB  cluster %9.2f  document %8.2f  text %6.2f  vs COURIER x%.3f'
              % (k, r['total_mib'], r['stages']['cluster']['mib'], r['stages']['document']['mib'],
                 r['stages']['text']['mib'], r['vs_courier_total']))


if __name__ == '__main__':
    main()
