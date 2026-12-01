"""Per-bucket InsPIRe cost of one planned shape: the fullest PBC bucket, random records of the exact width (sizes and
times depend only on the public shape), the actor binary and core split of the September CPU run (ours_cpu.run_case:
server cores 24-27, client 28-31, one discarded warmup, on-CPU seconds per trial from schedstat).
usage: shape_cpu.py PLAN.json OUT NAME [DISTINCT]"""
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
COMMON = Path('/encore/runs/pir_completion_0916')
OLD = Path('/encore/runs/followup_0917')
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(COMMON / 'source'))
from ours_cpu import run_case, sha  # noqa: E402   (copy of baseline_cpu_0924/ours/ours_cpu.py, see make_harness.py)
from run_inspire_nq_batch import build_directory  # noqa: E402


def dim0_of(n, width):
    limbs = (width * 8 + 14) // 15
    target = max(2048, min(n, math.isqrt(n * limbs - 1) + 1))
    return 1 << (target - 1).bit_length()


def main():
    plan, out, name = json.loads(Path(sys.argv[1]).read_text()), Path(sys.argv[2]), sys.argv[3]
    distinct = int(sys.argv[4]) if len(sys.argv) > 4 else 10
    s = next(p for p in plan if p['name'] == name)
    proof = json.loads((OLD / 'client_cost_v2/compile_preflight_v1/COMPLETE.json').read_text())
    binary = Path(proof['binary'])
    assert proof['status'] == 'PASS' and sha(binary) == proof['binary_sha256']
    if (out / name).exists():      # left by an interrupted run; run_case needs a fresh folder
        (out / name).rename(out / f'{name}.interrupted_{int(time.time())}')

    if 'records' in s:
        n, mean, rule = s['records'], s['records'], 'fixed'
    elif s['rows'] <= 40_000_000:
        sizes = [len(d) for d in build_directory(s['rows'], s['buckets'])]
        n, mean, rule = max(sizes), sum(sizes) / len(sizes), 'fullest bucket of the public directory'
    else:   # the directory of 10^8-10^9 rows is slow to build; with this many rows the fullest bucket is within 2% of the mean
        mean = 3 * s['rows'] / s['buckets']
        n, rule = math.ceil(mean + 4 * math.sqrt(mean)), 'mean + 4 sd'
    dim0 = dim0_of(n, s['width'])
    print(name, dict(records=n, mean_bucket=mean, bucket_rule=rule, width=s['width'], dim0=dim0), flush=True)
    data = np.random.default_rng(20261119).integers(0, 256, (n, s['width']), dtype=np.uint8)
    records = [data[j].tobytes() for j in range(n)]
    del data
    t0 = time.time()
    r = run_case(binary, out / name, records, s['width'], dim0, distinct)
    cpu, pb, sec = r['cpu'], r['payload_bytes'], r['mean_and_median_seconds']
    row = dict(s, records_in_bucket=n, mean_bucket=mean, bucket_rule=rule, dim0=dim0, trials=cpu['measured_server_cpu_s']['n'],
               request_bytes=pb['request_bytes']['mean'], key_bytes=pb['key_bytes']['mean'], response_bytes=pb['response_bytes']['mean'],
               sizes_constant=all(pb[k]['minimum'] == pb[k]['maximum'] for k in pb),
               server_cpu_s=cpu['measured_server_cpu_s'], client_cpu_s=cpu['measured_client_cpu_s'], trial_interval_s=cpu['measured_interval_s'],
               server_evaluate_s=sec['server_evaluate_and_response_encode_s'],
               server_setup_cpu_s=cpu['server_setup_cpu_s'], server_setup_wall_s=cpu['server_setup_wall_s'],
               server_peak_rss_kb=cpu['server_peak_rss_kb'], case_seconds=time.time() - t0)
    with (out / 'RESULTS.jsonl').open('a') as f:
        f.write(json.dumps(row) + '\n')
    (out / (name + '.ok')).write_text(time.ctime())
    print('DONE', name, flush=True)


if __name__ == '__main__':
    main()
