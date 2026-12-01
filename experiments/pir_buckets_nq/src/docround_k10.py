"""K=10 document round on the NQ text store: one representative InsPIRe bucket.

Same store, PBC rule, actor binary and 4+4 core allocation as lowbudget_costs.py's
text_32 case, so the result is directly comparable to Table XII's R=32 text row.
"""
import hashlib
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np

FOLLOWUP = Path('/encore/runs/efficient_followup_0917')
COMMON = Path('/encore/runs/pir_completion_0916')
OLD = Path('/encore/runs/followup_0917')
sys.path.insert(0, str(FOLLOWUP))
sys.path.insert(0, str(COMMON / 'source'))
from warm_minimal import run_case, sha  # noqa: E402
from run_inspire_nq_batch import build_directory  # noqa: E402


def main():
    out = Path(sys.argv[1])
    out.mkdir(parents=True, exist_ok=False)
    manifest = COMMON / 'inputs/saq_b2/EXPORT_COMPLETE.json'
    exported = json.loads(manifest.read_text())
    proof = json.loads((OLD / 'client_cost_v2/compile_preflight_v1/COMPLETE.json').read_text())
    binary = Path(proof['binary'])
    assert proof['status'] == 'PASS' and sha(binary) == proof['binary_sha256']
    store = exported['stores']['text']
    assert store['records'] == 2681468 and store['record_bytes'] == 2048
    results = []
    for stage, batch in [('text', 10)]:
        buckets = (3 * batch + 1) // 2
        directories = build_directory(store['records'], buckets)
        bucket = max(range(buckets), key=lambda i: len(directories[i]))
        ids = directories[bucket]
        data = np.memmap(store['path'], mode='r', dtype='u1', shape=(store['records'], store['record_bytes']))
        records = [bytes(data[int(i)]) for i in ids]
        limbs = (store['record_bytes'] * 8 + 14) // 15
        target = max(2048, min(len(ids), math.isqrt(len(ids) * limbs - 1) + 1))
        dim0 = 1 << (target - 1).bit_length()
        name = f'{stage}_{batch}'
        plan = dict(stage=stage, batch=batch, buckets=buckets, bucket=bucket, records=len(ids),
                    bucket_sizes=[int(len(d)) for d in directories], width=store['record_bytes'], dim0=dim0,
                    manifest_sha256=sha(manifest), source_store_sha256=store['sha256'],
                    directory_sha256=hashlib.sha256(np.asarray(ids).tobytes()).hexdigest(),
                    purpose='K=10 final-document round charged to Tiptoe and Pacmann: NQ text store, ceil(1.5K) buckets, fullest bucket')
        (out / (name + '_PLAN.json')).write_text(json.dumps(plan, indent=2))
        (out / 'STATUS.json').write_text(json.dumps(dict(phase=name, pid=os.getpid(), time=time.time())))
        result = run_case(binary, out / name, records, store['record_bytes'], dim0, distinct_count=3)
        results.append(dict(plan=plan, result=result))
        del records, data, directories
    (out / 'COMPLETE.json').write_text(json.dumps(dict(
        status='PASS', finished=time.time(), pir=results,
        scope='One representative K=10 text bucket on the NQ document store; three measured targets once, one excluded warmup; server cores 24-27, client cores 28-31, four threads each. Per-bucket component measurement, not whole-search E2E.'), indent=2))


if __name__ == '__main__':
    main()
