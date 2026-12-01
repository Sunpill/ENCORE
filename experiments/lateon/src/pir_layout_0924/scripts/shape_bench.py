"""Measure the per-bucket message shape for a public geometry whose real store was not built.

Climate-FEVER's Stage-3 text bucket and its 2-bit Stage-2 bucket at R=32 land on dim0 = 65536,
a shape NQ never produces. Building those stores would cost 11.1 GiB and 58.5 GiB on a filesystem
that is already 98% full, so instead the SHAPE is measured directly: synthetic records of exactly
the public (record_count, record_width, dim0) are handed to the harness's own run_case, unmodified
and imported rather than copied, so its per-trial whole-response field parity and recovered-record
byte parity still gate the numbers.

PIR message lengths are a function of the public geometry, not of record contents. What this does
NOT do is verify that Climate-FEVER's real records survive the layout: that claim is only made for
the stores that were actually built and gated.
"""
import argparse
import hashlib
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from run_actor_bench import run_case, sha  # noqa: E402  (imported, not modified)

BINARY = Path('/encore/runs/followup_0917/'
              'client_cost_v2/compile_preflight_v1/inspire_actor')


def synthetic(count, width, seed):
    """Deterministic, record-dependent bytes so the parity gate is not trivially satisfied."""
    out = []
    for i in range(count):
        head = (i ^ seed).to_bytes(8, 'little')
        body = bytes(((i * 31 + j * 17 + seed) & 0xFF) for j in range(min(width - 8, 56)))
        rec = head + body
        out.append((rec * ((width // len(rec)) + 1))[:width])
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--cases', required=True,
                   help='name:records:width:dim0:buckets, comma separated')
    p.add_argument('--seed', type=int, default=20260924)
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    assert sha(BINARY) == '6e6010abc7b8499e205a0e2f0084e86af2e110ea10a6f0d7b6cc149cda9c87c8'
    results = []
    for spec in args.cases.split(','):
        name, records, width, dim0, buckets = spec.split(':')
        records, width, dim0, buckets = int(records), int(width), int(dim0), int(buckets)
        recs = synthetic(records, width, args.seed)
        digest = hashlib.sha256()
        for r in recs:
            digest.update(r)
        r = run_case(BINARY, args.out / name, recs, width, dim0)
        del recs
        results.append(dict(case=name, records=records, record_bytes=width, dim0=dim0,
                            buckets=buckets, synthetic_input_sha256=digest.hexdigest(),
                            payload_bytes=r['payload_bytes'], status=r['status'],
                            n_measured=r['n_measured'], n_distinct_targets=r['n_distinct_targets'],
                            trials=len(r['trials']),
                            field_parity=sum(1 for t in r['trials'] if t.get('whole_response_field_parity')),
                            byte_parity=sum(1 for t in r['trials'] if t.get('record_byte_parity')),
                            server_setup=r['server_setup'],
                            stage_bytes=buckets * (int(r['payload_bytes']['request_bytes']['mean'])
                                                   + int(r['payload_bytes']['response_bytes']['mean']))))
        print(json.dumps({k: v for k, v in results[-1].items()
                          if k in ('case', 'records', 'record_bytes', 'dim0', 'buckets',
                                   'payload_bytes', 'field_parity', 'byte_parity', 'trials')}), flush=True)
    (args.out / 'SHAPES.json').write_text(json.dumps(dict(
        cases=results, binary=str(BINARY), binary_sha256=sha(BINARY),
        scope='Per-bucket message shape for public geometries whose real store was not built. '
              'Synthetic records of the exact public (record_count, record_width, dim0); the '
              'harness run_case/verify is imported unmodified so field and byte parity still gate. '
              'Byte LENGTHS are content-independent; no claim is made here about recovering the '
              'real corpus records.'), indent=2))


if __name__ == '__main__':
    main()
