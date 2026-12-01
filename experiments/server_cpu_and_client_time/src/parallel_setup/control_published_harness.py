"""Step-2 control: the UNCHANGED published harness (warm_minimal.run_case, verbatim copy) on the same
cluster bucket 0 that job 0 of every step-2 wave uses. run_case pins the server to 24-27 and the
client to 28-31, polls smaps_rollup every 0.2 s (ProcessTreeMemory) and does not bind memory.
Two variants isolate the harness difference from the wave driver:
  published : run_case exactly as published (smaps_rollup polling on)
  nopoll    : the same run_case with ProcessTreeMemory replaced by a no-op (polling off)
rep 0 of each variant is a discarded warmup. usage: control_published_harness.py OUTDIR
"""
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import wave as W  # noqa: E402
import warm_minimal  # noqa: E402


class NoPoll:
    def __init__(self, pid=None, interval=.05):
        pass

    def __enter__(self):
        return self

    def __exit__(self, *unused):
        pass

    def report(self):
        return dict(scope='polling disabled for this control variant')


def main():
    out = Path(sys.argv[1])
    out.mkdir(parents=True, exist_ok=False)
    pj = W.prepare('cluster', [0])['jobs'][0]
    records = [bytes(r) for r in pj['records']]
    original = warm_minimal.ProcessTreeMemory
    rows = []
    for variant in ('published', 'nopoll', 'published', 'nopoll', 'published', 'nopoll'):
        rep = sum(r['variant'] == variant for r in rows)
        warm_minimal.ProcessTreeMemory = original if variant == 'published' else NoPoll
        W.snapshot(f'{variant}_rep{rep}_before', out / 'SNAPSHOTS.jsonl')
        t0 = time.time()
        res = warm_minimal.run_case(W.BINARY, out / f'{variant}_rep{rep}', records, pj['width'], pj['dim0'],
                                    distinct_count=3)
        s = res['server_setup']
        rows.append(dict(variant=variant, rep=rep, warmup=rep == 0, wall_s=time.time() - t0,
                         matrix_s=s['matrix_s'], context_s=s['server_context_s'],
                         offline_s=s['database_dependent_offline_s'],
                         total_setup_s=s['matrix_s'] + s['server_context_s'] + s['database_dependent_offline_s'],
                         ready_rss_gib=s['memory_kib']['Rss'] / 2**20, parity=res['status']))
        W.snapshot(f'{variant}_rep{rep}_after', out / 'SNAPSHOTS.jsonl')
        print(json.dumps(rows[-1]), flush=True)
        (out / 'CONTROL.json').write_text(json.dumps(rows, indent=2))
    warm_minimal.ProcessTreeMemory = original


if __name__ == '__main__':
    main()
