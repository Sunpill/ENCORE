"""ours SAQ2 p=128 R=32: per-bucket warm PIR with per-party CPU time.

Identical to the published warm harness (same actor binary, same 4 server / 4 client
core split inside the common 24-31 allocation, one discarded warmup, parity gates) with
one addition: a sampler reads /proc/<pid>/task/*/schedstat, which is nanosecond on-CPU
time per thread, for the server and the client process. Cumulative traces are then
integrated over the setup interval and over each trial interval, where trial boundaries
come from the mtimes of the trial_<k>.recovered.bin files the client writes.
"""
import argparse, hashlib, json, math, os, pathlib, resource, signal, statistics, subprocess, sys, threading, time

HERE = pathlib.Path(__file__).resolve().parent
COMMON = pathlib.Path('/encore/runs/pir_completion_0916')
OLD = pathlib.Path('/encore/runs/followup_0917')
sys.path.insert(0, str(HERE))
from warm_minimal import verify, sha, save   # copied verbatim from the published harness

SAMPLE_S = 0.01


def task_cpu_ns(pid):
    total = 0
    try:
        for t in os.listdir('/proc/%d/task' % pid):
            with open('/proc/%d/task/%s/schedstat' % (pid, t)) as f:
                total += int(f.read().split()[0])
    except (FileNotFoundError, ProcessLookupError, OSError):
        return None
    return total


def stat_cpu_ticks(pid):
    try:
        with open('/proc/%d/stat' % pid) as f:
            parts = f.read().rsplit(')', 1)[1].split()
        return int(parts[11]) + int(parts[12])
    except (FileNotFoundError, IndexError, OSError):
        return None


class Sampler(threading.Thread):
    def __init__(self):
        super().__init__(daemon=True)
        self.pids = {}
        self.trace = {}
        self.stop = threading.Event()

    def watch(self, name, pid):
        self.trace.setdefault(name, [])
        self.pids[name] = pid

    def run(self):
        while not self.stop.wait(SAMPLE_S):
            now = time.time()
            for name, pid in list(self.pids.items()):
                ns = task_cpu_ns(pid)
                if ns is not None:
                    self.trace[name].append((now, ns))

    def at(self, name, t):
        pts = self.trace.get(name) or []
        if not pts:
            return None
        if t <= pts[0][0]:
            return pts[0][1]
        if t >= pts[-1][0]:
            return pts[-1][1]
        lo, hi = 0, len(pts) - 1
        while hi - lo > 1:
            mid = (lo + hi) // 2
            if pts[mid][0] <= t:
                lo = mid
            else:
                hi = mid
        t0, c0 = pts[lo]
        t1, c1 = pts[hi]
        if t1 == t0:
            return c1
        return c0 + (c1 - c0) * (t - t0) / (t1 - t0)


def run_case(binary, folder, records, width, dim0, distinct_count):
    folder.mkdir()
    input_file = folder / 'records.bin'
    with input_file.open('xb') as stream:
        for record in records:
            stream.write(record)
    count = min(len(records), distinct_count)
    if count > 1:
        distinct = [round(i * (len(records) - 1) / (count - 1)) for i in range(count)]
    else:
        distinct = [0]
    assert len(set(distinct)) == count
    targets = distinct
    socket = pathlib.Path('/tmp') / ('bcpu_%d_%s.sock' % (os.getpid(), folder.name))
    assert not socket.exists()
    common = [str(binary), '--socket', str(socket), '--record-count', str(len(records)),
              '--record-bytes', str(width), '--dim0', str(dim0), '--warmup-trials', '1',
              '--out', str(folder)]
    env4 = dict(os.environ, CUDA_VISIBLE_DEVICES='', RAYON_NUM_THREADS='4',
                OMP_NUM_THREADS='4', OPENBLAS_NUM_THREADS='4', MKL_NUM_THREADS='4')

    def limits():
        resource.setrlimit(resource.RLIMIT_AS, (int(os.environ.get('RLIMIT_AS_GB', '48')) << 30,) * 2)
        resource.setrlimit(resource.RLIMIT_CORE, (0, 0))

    server_cmd = ['taskset', '-c', '24-27'] + common + ['--role', 'server',
                  '--record-file', str(input_file), '--query-count', str(len(targets))]
    raw_client = common + ['--role', 'client', '--target-records', ','.join(map(str, targets))]
    client_cmd = ['taskset', '-c', '28-31'] + raw_client
    save(folder / 'CLIENT_COMMAND.json', raw_client)
    save(folder / 'PLAN.json', dict(server_command=server_cmd, client_command=client_cmd,
         input_sha256=sha(input_file), targets=targets, server_threads=4, client_threads=4,
         server_cpus=list(range(24, 28)), client_cpus=list(range(28, 32)),
         cpu_source='/proc/<pid>/task/*/schedstat field 0, ns of on-CPU time, summed over threads',
         sample_interval_s=SAMPLE_S))

    sampler = Sampler()
    sampler.start()
    timeline = {}
    finals = {}
    with (folder / 'server.log').open('x') as slog, (folder / 'client.log').open('x') as clog:
        server = subprocess.Popen(server_cmd, env=env4, stdout=slog, stderr=subprocess.STDOUT,
                                  preexec_fn=limits, start_new_session=True)
        client = None
        try:
            sampler.watch('server', server.pid)
            timeline['server_launch'] = time.time()
            deadline = time.monotonic() + int(os.environ.get('START_TIMEOUT_S', '1800'))
            while not (folder / 'READY.json').exists():
                assert server.poll() is None and time.monotonic() < deadline, 'Server startup failed/timed out'
                time.sleep(.05)
            timeline['server_ready'] = time.time()
            finals['server_peak_rss_kb'] = int(next(l for l in open('/proc/%d/status' % server.pid) if l.startswith('VmHWM')).split()[1])
            client = subprocess.Popen(client_cmd, env=env4, stdout=clog, stderr=subprocess.STDOUT,
                                      preexec_fn=limits, start_new_session=True)
            sampler.watch('client', client.pid)
            timeline['client_launch'] = time.time()
            assert client.wait(timeout=7200) == 0, 'Client failed'
            timeline['client_exit'] = time.time()
            finals['client_ns'] = None
            finals['server_ns'] = task_cpu_ns(server.pid)
            finals['server_ticks'] = stat_cpu_ticks(server.pid)
            assert server.wait(timeout=60) == 0, 'Server failed'
            timeline['server_exit'] = time.time()
        finally:
            for process in [client, server]:
                if process is not None and process.poll() is None:
                    os.killpg(process.pid, signal.SIGKILL)
                    process.wait()
            if socket.exists():
                socket.unlink()
            sampler.stop.set()
            sampler.join(timeout=5)

    result = verify(folder, records, width, len(targets) + 1)

    bounds = [(folder / ('trial_%d.recovered.bin' % k)).stat().st_mtime for k in range(len(targets) + 1)]
    per_trial = []
    for k in range(len(targets) + 1):
        start = timeline['client_launch'] if k == 0 else bounds[k - 1]
        end = bounds[k]
        row = dict(trial=k, warmup=(k == 0), interval_s=end - start)
        for who in ['server', 'client']:
            a = sampler.at(who, start)
            b = sampler.at(who, end)
            row['cpu_%s_s' % who] = None if (a is None or b is None) else (b - a) / 1e9
        per_trial.append(row)
    measured = [r for r in per_trial if not r['warmup']]

    def stats(key, rows):
        vals = [r[key] for r in rows if r[key] is not None]
        if not vals:
            return None
        return dict(mean=statistics.mean(vals), median=statistics.median(vals),
                    minimum=min(vals), maximum=max(vals), n=len(vals))

    a = sampler.at('server', timeline['server_launch'])
    b = sampler.at('server', timeline['server_ready'])
    setup_ns = None if (a is None or b is None) else (b - a)
    client_trace = sampler.trace.get('client') or []
    result['cpu'] = dict(
        server_peak_rss_kb=finals['server_peak_rss_kb'],
        timeline=timeline,
        sample_interval_s=SAMPLE_S,
        cpu_source='/proc/<pid>/task/*/schedstat field 0 (ns on-CPU), summed over threads',
        server_setup_cpu_s=None if setup_ns is None else setup_ns / 1e9,
        server_setup_wall_s=timeline['server_ready'] - timeline['server_launch'],
        server_whole_process_cpu_s=None if finals.get('server_ns') is None else finals['server_ns'] / 1e9,
        server_whole_process_cpu_s_from_proc_stat=None if finals.get('server_ticks') is None else finals['server_ticks'] / 100.0,
        client_whole_process_cpu_s=None if not client_trace else client_trace[-1][1] / 1e9,
        per_trial=per_trial,
        measured_server_cpu_s=stats('cpu_server_s', measured),
        measured_client_cpu_s=stats('cpu_client_s', measured),
        measured_interval_s=stats('interval_s', measured),
        note='Per-trial CPU differences the cumulative trace over the interval between consecutive trial-artefact mtimes, so a trial includes writing its own artefact. Setup is the server interval from launch to READY.json.')
    result['payload_bytes'] = {key: dict(
        mean=statistics.mean(r[key] for r in result['trials'] if not r['warmup']),
        minimum=min(r[key] for r in result['trials'] if not r['warmup']),
        maximum=max(r[key] for r in result['trials'] if not r['warmup']))
        for key in ['request_bytes', 'key_bytes', 'response_bytes']}
    result['server_setup'] = json.loads((folder / 'READY.json').read_text())
    result['input_sha256'] = sha(input_file)
    save(folder / 'VERIFIED.json', result)
    input_file.unlink()
    return result


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', type=pathlib.Path, required=True)
    ap.add_argument('--distinct', type=int, default=30)
    ap.add_argument('--only', default='')
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    os.sched_setaffinity(0, set(range(64)))

    proof = json.loads((OLD / 'client_cost_v2/compile_preflight_v1/COMPLETE.json').read_text())
    binary = pathlib.Path(proof['binary'])
    assert proof['status'] == 'PASS' and sha(binary) == proof['binary_sha256'], 'actor binary hash mismatch'

    sys.path.insert(0, str(COMMON / 'source'))
    from run_inspire_nq_batch import build_directory
    import numpy as np
    manifest = COMMON / 'inputs/saq_b2/EXPORT_COMPLETE.json'
    exported = json.loads(manifest.read_text())

    cases = []
    for stage, batch in [('cluster', 128), ('text', 32)]:
        name = '%s_%d' % (stage, batch)
        if args.only and args.only != name:
            continue
        store = exported['stores'][stage]
        buckets = (3 * batch + 1) // 2
        directories = build_directory(store['records'], buckets)
        bucket = max(range(buckets), key=lambda i: len(directories[i]))
        ids = directories[bucket]
        data = np.memmap(store['path'], mode='r', dtype='u1',
                         shape=(store['records'], store['record_bytes']))
        records = [bytes(data[int(i)]) for i in ids]
        limbs = (store['record_bytes'] * 8 + 14) // 15
        target = max(2048, min(len(ids), math.isqrt(len(ids) * limbs - 1) + 1))
        dim0 = 1 << (target - 1).bit_length()
        plan = dict(stage=stage, batch=batch, buckets=buckets, bucket=bucket, records=len(ids),
                    width=store['record_bytes'], dim0=dim0, manifest_sha256=sha(manifest),
                    source_store_sha256=store['sha256'],
                    directory_sha256=hashlib.sha256(ids.tobytes()).hexdigest())
        save(args.out / (name + '_PLAN.json'), plan)
        print(name, plan, flush=True)
        result = run_case(binary, args.out / name, records, store['record_bytes'], dim0, args.distinct)
        cases.append(dict(plan=plan, cpu=result['cpu'],
                          mean_and_median_seconds=result['mean_and_median_seconds'],
                          payload_bytes=result['payload_bytes'], server_setup=result['server_setup']))
        save(args.out / (name + '_COMPLETE.json'), dict(status='PASS', plan=plan, result=result))
        del records, data, directories
    save(args.out / 'COMPLETE.json', dict(status='PASS', finished=time.time(), cases=cases,
         cores='server 24-27, client 28-31, four RAYON/OMP threads each, inside the common 24-31 allocation',
         scope='One maximum-occupancy bucket per public shape, one server preprocessing, min(records,distinct) fixed distinct targets with fresh keys, one discarded warmup. Per-bucket measurements, not full-search latency.'))
    print('DONE')


if __name__ == '__main__':
    main()
