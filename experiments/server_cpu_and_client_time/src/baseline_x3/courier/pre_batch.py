"""COURIER client cost of one NQ search stage on four pinned client cores, with the per-request keys
generated before the query exists ("pre" rounds) and, in the same session as a control, the released
order ("rel" rounds). Derived from parallel_setup_0925/src/client_batch.py and kept the
same wherever possible: same buckets, same targets, the same four unmodified actor servers (published
binary, cores 32-47, memory on node 1), the same client cores (28-31, memory on node 0), the same
environment (4 RAYON/OMP threads, no GPU) and limits, and the same parity gate (warm_minimal.verify
on every response). Only the client binary differs: inspire_actor_pre (role preclient).
usage: pre_batch.py STAGE OUTDIR [smoke]"""
import json
import os
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
import wave as W  # noqa: E402  (local copy of parallel_setup_0925/src/wave.py, R changed)

PROBE = Path('/encore/runs/baseline_x3_0927/courier/build/inspire_actor_pre')
PROBE_SHA = '17e87a72b4bc5bf04bc3f0b47492dfbb922d1b072082b5c2a105dcdec36c3292'
CLIENT_CPUS = '28-31'
CLIENT_NODE = 0
SERVER_SLOTS = [(1, '32,33,34,35'), (1, '36,37,38,39'), (1, '40,41,42,43'), (1, '44,45,46,47')]
# first round of each (mode, threads) is a warmup; then 3 measured "pre" and 2 measured "rel" per thread count
ROUNDS = [('rel', 1), ('rel', 4), ('pre', 1), ('pre', 4),
          ('pre', 1), ('pre', 4), ('rel', 1), ('rel', 4), ('pre', 1), ('pre', 4),
          ('pre', 1), ('pre', 4), ('rel', 1), ('rel', 4)]
SMOKE_ROUNDS = [('rel', 1), ('pre', 4)]
BUCKETS = {'cluster': [0, 12, 24, 36], 'text': [0, 3, 6, 9]}


def main():
    stage, out = sys.argv[1], Path(sys.argv[2])
    rounds_spec = SMOKE_ROUNDS if len(sys.argv) > 3 and sys.argv[3] == 'smoke' else ROUNDS
    out.mkdir(parents=True, exist_ok=False)
    assert W.sha(W.BINARY) == W.BINARY_SHA
    assert W.sha(PROBE) == PROBE_SHA
    prepared = W.prepare(stage, BUCKETS[stage])
    nservers = len(prepared['jobs'])
    m = prepared['buckets']                      # one simulated bucket query per public bucket
    per_server = m // nservers
    cap = prepared['cap']
    targets = []
    for i in range(m):
        j = i // nservers
        targets.append(round(j * (cap - 1) / (per_server - 1)))
    rounds = len(rounds_spec)
    snaps = out / 'SNAPSHOTS.jsonl'
    W.snapshot('before', snaps)
    servers, sockets = [], []
    for k, pj in enumerate(prepared['jobs']):
        node, cpus = SERVER_SLOTS[k]
        folder = out / f'server{k}'
        folder.mkdir()
        (folder / 'records.bin').write_bytes(pj['records'].tobytes())
        sock = Path('/tmp') / f'x3pre_{os.getpid()}_{stage}_{k}.sock'
        sockets.append(str(sock))
        cmd = ['taskset', '-c', cpus, 'numactl', f'--membind={node}', str(W.BINARY), '--socket', str(sock),
               '--record-count', str(cap), '--record-bytes', str(pj['width']), '--dim0', str(pj['dim0']),
               '--warmup-trials', '1', '--out', str(folder), '--role', 'server',
               '--record-file', str(folder / 'records.bin'), '--query-count', str(rounds * per_server - 1)]
        log = (folder / 'server.log').open('x')
        p = subprocess.Popen(cmd, env=W.ENV4, stdout=log, stderr=subprocess.STDOUT, preexec_fn=W.limits,
                             start_new_session=True)
        servers.append(dict(k=k, p=p, folder=folder, cmd=cmd, bucket=pj['bucket'], log=log))
    t0 = time.time()
    while not all((s['folder'] / 'READY.json').exists() for s in servers):
        assert all(s['p'].poll() is None for s in servers), 'server died before READY'
        assert time.time() - t0 < 2400
        assert W.meminfo_kib()['MemAvailable'] > W.MEM_FLOOR_KIB
        time.sleep(0.5)
    time.sleep(1)
    t_ready = time.time()
    ccmd = ['taskset', '-c', CLIENT_CPUS, 'numactl', f'--membind={CLIENT_NODE}', str(PROBE), '--socket',
            ','.join(sockets), '--record-count', str(cap), '--record-bytes', str(prepared['width']),
            '--dim0', str(prepared['jobs'][0]['dim0']), '--warmup-trials', '1', '--out', str(out),
            '--role', 'preclient', '--target-records', ','.join(map(str, targets)),
            '--round-threads', ','.join(str(t) for _, t in rounds_spec),
            '--round-modes', ','.join(mo for mo, _ in rounds_spec)]
    (out / 'PLAN.json').write_text(json.dumps(dict(stage=stage, buckets=[s['bucket'] for s in servers],
        jobs_per_round=m, servers=nservers, targets=targets, rounds=rounds_spec,
        client_command=ccmd, server_commands=[s['cmd'] for s in servers], client_cpus=CLIENT_CPUS,
        probe_binary=str(PROBE), probe_sha256=PROBE_SHA, server_binary=str(W.BINARY),
        server_binary_sha256=W.BINARY_SHA, t_servers_ready=t_ready), indent=2))
    with (out / 'client.log').open('x') as clog:
        c = subprocess.Popen(ccmd, env=W.ENV4, stdout=clog, stderr=subprocess.STDOUT, preexec_fn=W.limits,
                             start_new_session=True)
        code = c.wait()
    t_client = time.time()
    codes = [s['p'].wait(timeout=600) for s in servers]
    for s in servers:
        s['log'].close()
    W.snapshot('after', snaps)
    verdicts = {}
    if code == 0 and all(x == 0 for x in codes):
        tasks = [(str(s['folder']), prepared['width'], cap, rounds * per_server) for s in servers]
        with ProcessPoolExecutor(max_workers=nservers) as pool:
            for s, res in zip(servers, pool.map(W._verify_job, tasks)):
                verdicts[s['k']] = dict(status=res['status'], error=res.get('error'),
                                        n_measured=res.get('n_measured'))
    for s in servers:
        rb = s['folder'] / 'records.bin'
        if rb.exists():
            rb.unlink()
    for sock in sockets:
        if Path(sock).exists():
            Path(sock).unlink()
    result = dict(status='PASS' if verdicts and all(v['status'] == 'PASS' for v in verdicts.values()) else 'FAIL',
                  client_exit=code, server_exits=codes, verify=verdicts, t_servers_ready=t_ready,
                  t_client_done=t_client, stage=stage)
    (out / 'RESULT.json').write_text(json.dumps(result, indent=2))
    print(json.dumps(result), flush=True)


if __name__ == '__main__':
    main()
