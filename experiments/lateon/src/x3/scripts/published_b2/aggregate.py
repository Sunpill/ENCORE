"""Multiply measured per-bucket message lengths by public bucket counts and tabulate.

Everything this script emits is ARITHMETIC over measured parts: the per-bucket request/key/response
byte lengths come from results/*/COMPLETE.json (measured), the bucket counts are public layout
parameters, and total = sum over stages of buckets * (request + response). key_bytes is a PREFIX of
request_bytes in the actor, so it is never added as a separate term.
"""
import argparse
import json
from pathlib import Path

from lateon_common import save

MIB = 1 << 20

BASELINES = dict(
    courier_total_mib=218.81, courier_stage1_mib=198.75,
    colbertv2={('R8192', 1): 4283.87, ('R8192', 2): 4638.11,
               ('R256', 1): 512.87, ('R256', 2): 727.61})


def load(results):
    """case id -> dict(request, key, response, deterministic)"""
    out = {}
    found = sorted(Path(results).glob('COMPLETE.json')) + sorted(Path(results).glob('*/COMPLETE.json'))
    for complete in found:
        data = json.loads(complete.read_text())
        for case in data['cases']:
            p = case['results']['payload_bytes']
            out[case['case']] = dict(
                planned=case['planned'],
                request=dict(p['request_bytes']), key=dict(p['key_bytes']),
                response=dict(p['response_bytes']),
                deterministic=all(p[k]['minimum'] == p[k]['maximum'] == p[k]['mean']
                                  for k in ['request_bytes', 'key_bytes', 'response_bytes']),
                n_measured=case['results']['n_measured'],
                n_distinct_targets=case['results']['n_distinct_targets'],
                trials_field_parity=sum(1 for t in case['results']['trials']
                                        if t.get('whole_response_field_parity')),
                trials_byte_parity=sum(1 for t in case['results']['trials']
                                       if t.get('record_byte_parity')),
                trials=len(case['results']['trials']),
                server_setup=case['results'].get('server_setup', {}),
                latency=case['results']['mean_and_median_seconds'].get('total_s', {}),
                source='measured (this job)')
    return out


def stage_cost(entry):
    b = entry['planned']['buckets']
    req = int(entry['request']['mean'])
    resp = int(entry['response']['mean'])
    return dict(buckets=b, request_bytes=req, response_bytes=resp,
                key_bytes=int(entry['key']['mean']),
                bytes=b * (req + resp), mib=b * (req + resp) / MIB)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--results', type=Path, nargs='+', required=True)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--nprobes', type=int, nargs='+', default=[1, 2, 4, 8])
    p.add_argument('--budgets', type=int, nargs='+', default=[8192, 256, 32])
    p.add_argument('--text-case', default=None)
    p.add_argument('--colbert-reference', type=Path, default=None)
    p.add_argument('--id-prefix', default='lateon')
    args = p.parse_args()
    ref = {}
    if args.colbert_reference and args.colbert_reference.exists():
        for row in json.loads(args.colbert_reference.read_text())['rows']:
            ref[(row['nbits'], row['nprobe'], row['candidates'])] = row
    cases = {}
    for r in args.results:
        cases.update(load(r))
    gate = {k: dict(trials=v['trials'], field_parity=v['trials_field_parity'],
                    byte_parity=v['trials_byte_parity'], deterministic_lengths=v['deterministic'],
                    distinct_targets=v['n_distinct_targets'])
            for k, v in cases.items()}
    text_id = args.text_case or next((k for k in cases if '_text' in k), None)
    totals = {}
    for nbits in (1, 2):
        text_key = text_id if text_id and f'b{nbits}' in text_id else text_id
        for nprobe in args.nprobes:
            for R in args.budgets:
                c_id = f'{args.id_prefix}_b{nbits}_p{nprobe}_cluster'
                d_id = f'{args.id_prefix}_b{nbits}_R{R}_document'
                if c_id not in cases or d_id not in cases:
                    continue
                parts = dict(cluster=stage_cost(cases[c_id]), document=stage_cost(cases[d_id]))
                if text_key and text_key in cases:
                    parts['text'] = stage_cost(cases[text_key])
                total = sum(v['bytes'] for v in parts.values())
                row = dict(nbits=nbits, nprobe=nprobe, candidates=R, stages=parts,
                           total_bytes=total, total_mib=total / MIB,
                           stage_share={k: v['bytes'] / total for k, v in parts.items()},
                           vs_courier_total=total / MIB / BASELINES['courier_total_mib'],
                           vs_courier_stage1=parts['cluster']['mib'] / BASELINES['courier_stage1_mib'])
                if (nbits, nprobe, R) in ref:
                    rr = ref[(nbits, nprobe, R)]
                    row['vs_colbertv2_same_layout'] = dict(
                        colbertv2_total_mib=rr['total_mib'],
                        colbertv2_cluster_mib=rr['cluster_mib'],
                        colbertv2_fixed_page_batch=rr['fixed_page_batch'],
                        colbertv2_cluster_buckets=rr['cluster_buckets'],
                        colbertv2_published_row=rr['published'],
                        ratio_total=total / MIB / rr['total_mib'],
                        ratio_cluster=parts['cluster']['mib'] / rr['cluster_mib'])
                key = (f'R{R}', nbits)
                if key in BASELINES['colbertv2'] and nprobe == 2:
                    row['vs_colbertv2_same_R_nprobe2'] = dict(
                        colbertv2_mib=BASELINES['colbertv2'][key],
                        ratio_lateon_over_colbertv2=total / MIB / BASELINES['colbertv2'][key])
                totals[f'b{nbits}_p{nprobe}_R{R}'] = row
    # Setup time is reported with its three components kept apart: the published per-bucket figure
    # is the database-dependent offline component ONLY, and matrix + server_context add to it.
    setup = {k: dict(database_dependent_offline_s=v['server_setup'].get('database_dependent_offline_s'),
                     matrix_s=v['server_setup'].get('matrix_s'),
                     server_context_s=v['server_setup'].get('server_context_s'),
                     total_setup_s=(v['server_setup'].get('database_dependent_offline_s', 0)
                                    + v['server_setup'].get('matrix_s', 0)
                                    + v['server_setup'].get('server_context_s', 0)),
                     peak_rss_kib=v['server_setup'].get('memory_kib', {}).get('Rss'))
             for k, v in cases.items()}
    save(args.out, dict(
        correctness_gate=gate, server_setup_components=setup,
        setup_note='database_dependent_offline_s is the component the paper quotes; matrix_s and '
                   'server_context_s are separate and must not be folded into it. Latency here is '
                   'CONTENDED (other agents were running) and is diagnostic only, not comparable '
                   'to the warm_v3 timings.',
        per_bucket_measured={k: dict(buckets=v['planned']['buckets'], bucket=v['planned']['bucket'],
                                     bucket_records=v['planned']['records'],
                                     record_bytes=v['planned']['record_bytes'],
                                     dim0=v['planned']['dim0'], request=v['request'],
                                     key=v['key'], response=v['response'],
                                     deterministic=v['deterministic'])
                             for k, v in cases.items()},
        totals=totals, colbertv2_reference_rows=len(ref), baselines=dict(courier_total_mib=BASELINES['courier_total_mib'],
                                      courier_stage1_mib=BASELINES['courier_stage1_mib'],
                                      colbertv2_mib={f'{k[0]}_b{k[1]}': v
                                                     for k, v in BASELINES['colbertv2'].items()}),
        accounting='total = sum over stages of buckets * (request_bytes + response_bytes); '
                   'key_bytes is a prefix of request_bytes and is NOT a separate term',
        labels=dict(measured='per-bucket request/key/response byte lengths and recovery correctness',
                    arithmetic='per-bucket lengths multiplied by public bucket counts, stage sums, ratios',
                    unmeasured='full-search end-to-end latency/communication; per-bucket runs cover one '
                               'maximum-occupancy bucket per public shape; retrieval quality at these budgets')))
    for name, row in sorted(totals.items()):
        print(f"{name:22s} total {row['total_mib']:10.2f} MiB  "
              f"cluster {row['stages']['cluster']['mib']:9.2f}  "
              f"document {row['stages']['document']['mib']:8.2f}  "
              f"text {row['stages'].get('text', {}).get('mib', float('nan')):6.2f}  "
              f"vs COURIER x{row['vs_courier_total']:.3f}")


if __name__ == '__main__':
    main()
