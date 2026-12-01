"""Per-search PIR communication totals at R=256, from measured per-bucket message sizes.

total = sum over stages of buckets * (request_bytes + response_bytes)
key_bytes is a PREFIX of request_bytes (inspire_actor.rs: `&request[..key_bytes]`), so it
is a component, never an extra term.

Stage-1 (cluster) and Stage-3 (text) per-bucket inputs are the EXISTING warm_v3
measurements, reused because the R=256 layout for those stages is bit-identical
(verified in LAYOUT_CHECKS.json). Only Stage-2 (document) was re-measured.
"""
import json, math
from pathlib import Path

HERE = Path('/encore/runs/colbert_r256_0923')
WARM = Path('/encore/runs/followup_0917/client_cost_warm_v3/results/COMPLETE.json')
MiB = 1 << 20


def payloads(complete_path):
    out = {}
    for case in json.loads(Path(complete_path).read_text())['cases']:
        pb = case['results']['payload_bytes']
        for label in case['labels']:
            out[label] = dict(
                request=pb['request_bytes'], key=pb['key_bytes'], response=pb['response_bytes'],
                buckets=case['planned']['buckets'], bucket=case['planned']['bucket'],
                records=case['planned']['records'], record_bytes=case['planned']['record_bytes'],
                dim0=case['planned']['dim0'], source=str(complete_path))
    return out


old = payloads(WARM)                      # R=8192 cluster/document/text
new = payloads(HERE / 'results/COMPLETE.json')   # R=256 document

# every measured length must be deterministic across the 90 measured trials
nondet = [(k, v) for k, v in list(old.items()) + list(new.items())
          for f in ('request', 'key', 'response')
          if not (v[f]['minimum'] == v[f]['maximum'] == v[f]['mean'])]
assert not nondet, nondet

CFG = {
    1: dict(cluster='native_b1_p2_R8192_cluster', text='native_b1_p2_R8192_text',
            doc_old='native_b1_p2_R8192_document', doc_new='native_b1_p2_R256_document'),
    2: dict(cluster='native_b2_p2_R8192_cluster', text='native_b2_p2_R8192_text',
            doc_old='native_b2_p2_R8192_document', doc_new='native_b2_p2_R256_document'),
}
COURIER_MiB = 218.81
PAPER_ESTIMATE_MiB = {1: 471.0, 2: 686.0}
REPORTED_R8192_MiB = {1: 4283.87, 2: 4638.11}

report = {}
for nbits, c in CFG.items():
    rows, totals = {}, {}
    for tag, R in (('R8192', 8192), ('R256', 256)):
        doc = old[c['doc_old']] if tag == 'R8192' else new[c['doc_new']]
        stages = []
        for name, p in (('cluster', old[c['cluster']]), ('document', doc), ('text', old[c['text']])):
            req, key, resp = int(p['request']['mean']), int(p['key']['mean']), int(p['response']['mean'])
            stages.append(dict(stage=name, buckets=p['buckets'], measured_bucket_index=p['bucket'],
                               bucket_records=p['records'], record_bytes=p['record_bytes'], dim0=p['dim0'],
                               request_bytes=req, key_bytes=key, response_bytes=resp,
                               per_bucket_wire_bytes=req + resp,
                               stage_total_bytes=p['buckets'] * (req + resp),
                               measurement_source=('REUSED (R-independent, verified identical)'
                                                   if name != 'document' else 'MEASURED for this R'),
                               source_file=p['source']))
        total_B = sum(s['stage_total_bytes'] for s in stages)
        rows[tag] = stages
        totals[tag] = dict(bytes=total_B, MiB=round(total_B / MiB, 2))

    # the paper's biased estimate: R=8192 per-bucket shapes, only the bucket count changed
    d_old = old[c['doc_old']]
    est_B = (rows['R8192'][0]['stage_total_bytes']
             + 384 * (int(d_old['request']['mean']) + int(d_old['response']['mean']))
             + rows['R8192'][2]['stage_total_bytes'])

    m = totals['R256']['MiB']
    report[nbits] = dict(
        stages_R8192=rows['R8192'], stages_R256=rows['R256'],
        total_R8192=totals['R8192'], total_R256=totals['R256'],
        reproduces_reported_R8192=bool(abs(totals['R8192']['MiB'] - REPORTED_R8192_MiB[nbits]) < 0.02),
        reported_R8192_MiB=REPORTED_R8192_MiB[nbits],
        paper_estimate_recomputed=dict(bytes=est_B, MiB=round(est_B / MiB, 2)),
        paper_estimate_rounded_MiB=PAPER_ESTIMATE_MiB[nbits],
        measured_vs_estimate_ratio=round(totals['R256']['bytes'] / est_B, 4),
        estimate_understates_pct=round(100 * (totals['R256']['bytes'] / est_B - 1), 2),
        reduction_vs_R8192=round(totals['R8192']['bytes'] / totals['R256']['bytes'], 3),
        vs_courier_ratio=round(m / COURIER_MiB, 3))

(HERE / 'TOTALS.json').write_text(json.dumps(dict(
    report={str(k): v for k, v in report.items()},
    courier_MiB=COURIER_MiB,
    formula='sum_stages buckets * (request_bytes + response_bytes)',
    key_bytes_note='key_bytes is a prefix of request_bytes (inspire_actor.rs request[..key_bytes]); '
                   'it is a component of the request, not an additional term.',
    measured_parts='Per-bucket request/key/response byte lengths for all three stages (cluster+text '
                   'reused from the R=8192 warm run because the R=256 layout is provably identical; '
                   'document re-measured at 384 buckets).',
    arithmetic_parts='Multiplying a measured per-bucket length by the public bucket count, and summing '
                     'stages. Bucket counts are public layout parameters, not measurements. This is NOT '
                     'a measured full-search end-to-end number.'), indent=2) + '\n')

for nbits in (1, 2):
    r = report[nbits]
    print('=' * 78)
    print('%d-bit residual' % nbits)
    print('=' * 78)
    print('%-9s %8s %7s %9s %8s %10s %10s %14s' % ('stage', 'buckets', 'dim0', 'bkt_recs', 'request', 'key', 'response', 'stage_MiB'))
    for tag in ('R8192', 'R256'):
        print(' -- R=%s' % tag[1:])
        for s in r['stages_%s' % tag]:
            print('%-9s %8d %7d %9d %8d %10d %10d %14.2f' % (
                s['stage'], s['buckets'], s['dim0'], s['bucket_records'], s['request_bytes'],
                s['key_bytes'], s['response_bytes'], s['stage_total_bytes'] / MiB))
        print('   TOTAL %.2f MiB' % r['total_%s' % tag]['MiB'])
    print('  R=8192 total reproduces the reported %.2f MiB : %s'
          % (r['reported_R8192_MiB'], r['reproduces_reported_R8192']))
    print('  paper estimate (recomputed) : %.2f MiB  (paper prints %.0f)'
          % (r['paper_estimate_recomputed']['MiB'], r['paper_estimate_rounded_MiB']))
    print('  MEASURED R=256              : %.2f MiB' % r['total_R256']['MiB'])
    print('  estimate understates by     : %.2f %%' % r['estimate_understates_pct'])
    print('  reduction vs R=8192         : %.3f x' % r['reduction_vs_R8192'])
    print('  vs COURIER 218.81 MiB       : %.3f x' % r['vs_courier_ratio'])
    print()

print(json.dumps({str(k): {kk: report[k][kk] for kk in
                           ['total_R8192', 'total_R256', 'reproduces_reported_R8192',
                            'reported_R8192_MiB', 'paper_estimate_recomputed',
                            'paper_estimate_rounded_MiB', 'measured_vs_estimate_ratio',
                            'estimate_understates_pct', 'reduction_vs_R8192', 'vs_courier_ratio']}
                 for k in report}, indent=2))
