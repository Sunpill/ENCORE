"""Step 4: exact size of one preprocessed bucket's retained server state.

Server = the probe copy of the actor with COURIER_MEMPROBE=1 (identical preprocessing; after it,
writes MEMPROBE.json: structural bytes of every retained array, smaps_rollup and mallinfo2 before and
after malloc_trim(0)). Client = the unmodified published actor, 3 targets + 1 warmup, and the
harness field/byte parity gate, so the probed state is shown to still answer correctly.
usage: memprobe.py OUTDIR
"""
import json
import os
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import wave as W  # noqa: E402

PROBE = W.R / 'step5' / 'build' / 'inspire_actor_probe'


def run(stage, bucket, out):
    pj = W.prepare(stage, [bucket])['jobs'][0]
    folder = out / f'{stage}_b{bucket:03d}'
    folder.mkdir(parents=True)
    (folder / 'records.bin').write_bytes(pj['records'].tobytes())
    cap = pj['cap']
    targets = [round(i * (cap - 1) / 2) for i in range(3)]
    sock = Path('/tmp') / f'mp_{os.getpid()}_{stage}.sock'
    common = ['--socket', str(sock), '--record-count', str(cap), '--record-bytes', str(pj['width']),
              '--dim0', str(pj['dim0']), '--warmup-trials', '1', '--out', str(folder)]
    server = ['taskset', '-c', '24,25,26,27', 'numactl', '--membind=0', str(PROBE)] + common + [
        '--role', 'server', '--record-file', str(folder / 'records.bin'), '--query-count', str(len(targets))]
    client = ['taskset', '-c', '88,89,90,91', 'numactl', '--membind=0', str(W.BINARY)] + common + [
        '--role', 'client', '--target-records', ','.join(map(str, targets))]
    env = dict(W.ENV4, COURIER_MEMPROBE='1')
    with (folder / 'server.log').open('x') as sl, (folder / 'client.log').open('x') as cl:
        s = subprocess.Popen(server, env=env, stdout=sl, stderr=subprocess.STDOUT, preexec_fn=W.limits,
                             start_new_session=True)
        while not (folder / 'READY.json').exists():
            assert s.poll() is None, 'probe server died'
            time.sleep(0.5)
        time.sleep(0.5)
        status = W.proc_status(s.pid)
        numa = W.numa_bytes(s.pid)
        c = subprocess.Popen(client, env=W.ENV4, stdout=cl, stderr=subprocess.STDOUT, preexec_fn=W.limits,
                             start_new_session=True)
        assert c.wait() == 0 and s.wait(timeout=120) == 0
    verdict = W._verify_job((str(folder), pj['width'], cap, len(targets) + 1))
    (folder / 'records.bin').unlink()
    probe = json.loads((folder / 'MEMPROBE.json').read_text())
    ready = json.loads((folder / 'READY.json').read_text())
    return dict(stage=stage, bucket=bucket, cap=cap, width=pj['width'], dim0=pj['dim0'], memprobe=probe,
                ready_after_trim=ready, status_after_ready=status, numa_after_ready=numa,
                parity=verdict['status'], server_command=server, client_command=client)


def main():
    out = Path(sys.argv[1])
    out.mkdir(parents=True, exist_ok=False)
    W.snapshot('before', out / 'SNAPSHOTS.jsonl')
    res = [run('cluster', 0, out), run('text', 0, out)]
    W.snapshot('after', out / 'SNAPSHOTS.jsonl')
    (out / 'MEMPROBE_ALL.json').write_text(json.dumps(res, indent=2))
    for r in res:
        m = r['memprobe']
        print(r['stage'], r['parity'], json.dumps(m['structural_bytes']),
              'rss_before_trim_kib', m['before_trim']['smaps_rollup_kib']['Rss'],
              'rss_after_trim_kib', m['after_trim']['smaps_rollup_kib']['Rss'],
              'malloc_in_use', m['before_trim']['mallinfo2']['in_use_bytes'], flush=True)


if __name__ == '__main__':
    main()
