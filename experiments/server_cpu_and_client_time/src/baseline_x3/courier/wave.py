"""k concurrent real NQ PIR buckets with the published InsPIRe actor.

Every job is the harness case of warm_minimal.run_case / measure_update.py: one real bucket of
the public batch-code layout, padded to the public capacity, one actor server process and one
actor client process talking over a Unix socket, the same command line, the same environment
(4 RAYON/OMP threads, no GPU), the same RLIMIT_AS, and verify() from a verbatim copy of
warm_minimal.py as the full-response field-parity and record-byte-parity gate.

What differs from run_case, and why:
  * k jobs at once. Job j's server is pinned to its own 4 PHYSICAL cores (taskset) with memory
    bound to that socket (numactl --membind); its client runs on the SMT siblings of those cores.
    Client and server of one job alternate (request/response), so they never compute together.
  * a barrier: no client starts before every server of the wave has written READY.json, so the
    preprocessing of one job is never overlapped by another job's queries.
  * memory is read from /proc/<pid>/status (VmRSS/VmHWM) once per second and the definitive peak
    is ru_maxrss from wait4(); run_case polled smaps_rollup every 0.2 s instead.
  * CPU: setup CPU = sum of /proc/<pid>/task/*/schedstat at READY (the server is idle in accept());
    whole-process CPU = wait4() rusage; online per-trial CPU from a 50 ms schedstat trace.
  * a watchdog SIGKILLs this job's processes only, if MemAvailable < 40 GiB or a NUMA node has
    < 6 GiB free+file; oom_score_adj = 1000 makes these processes the OOM killer's first choice.
"""
import hashlib
import json
import math
import os
import resource
import signal
import subprocess
import sys
import threading
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

# copy for baseline_x3_0927: R points at this job's courier directory (src/ holds verbatim
# copies of warm_minimal.py and snap.py); nothing else changed.
R = Path('/encore/runs/baseline_x3_0927/courier')
sys.path.insert(0, str(R / 'src'))
from warm_minimal import verify, sha  # noqa: E402  verbatim copy of the published harness
COMMON = Path('/encore/runs/pir_completion_0916')
sys.path.insert(0, str(COMMON / 'source'))
from run_inspire_nq_batch import build_directory  # noqa: E402

BINARY = Path('/encore/runs/followup_0917/'
              'client_cost_v2/compile_preflight_v1/inspire_actor')
BINARY_SHA = '6e6010abc7b8499e205a0e2f0084e86af2e110ea10a6f0d7b6cc149cda9c87c8'
SLOTS = {0: [24, 28, 16, 20, 8, 12, 0, 4], 1: [56, 60, 48, 52, 40, 44, 32, 36]}
MEM_FLOOR_KIB = 40 << 20
NODE_FLOOR_KIB = 6 << 20
ENV4 = dict(os.environ, CUDA_VISIBLE_DEVICES='', RAYON_NUM_THREADS='4', OMP_NUM_THREADS='4',
            OPENBLAS_NUM_THREADS='4', MKL_NUM_THREADS='4')


def layout(j):
    node = j % 2
    base = SLOTS[node][j // 2]
    server = list(range(base, base + 4))
    return node, server, [c + 64 for c in server]


def cpulist(cpus):
    return ','.join(map(str, cpus))


def meminfo_kib():
    out = {}
    for line in Path('/proc/meminfo').read_text().splitlines():
        p = line.split()
        out[p[0].rstrip(':')] = int(p[1])
    return out


def node_free_file_kib(node):
    vals = {}
    for line in Path(f'/sys/devices/system/node/node{node}/meminfo').read_text().splitlines():
        p = line.split()
        vals[p[2].rstrip(':')] = int(p[3])
    return vals['MemFree'] + vals['FilePages'], vals['MemFree'], vals['AnonPages']


def schedstat_ns(pid):
    total = 0
    try:
        for t in os.listdir(f'/proc/{pid}/task'):
            with open(f'/proc/{pid}/task/{t}/schedstat') as f:
                total += int(f.read().split()[0])
    except (FileNotFoundError, ProcessLookupError, OSError):
        return None
    return total


def proc_status(pid):
    out = {}
    try:
        for line in Path(f'/proc/{pid}/status').read_text().splitlines():
            if line.startswith(('VmRSS:', 'VmHWM:', 'Threads:')):
                p = line.split()
                out[p[0].rstrip(':')] = int(p[1])
    except (FileNotFoundError, ProcessLookupError):
        return None
    return out


def numa_bytes(pid):
    per = {}
    try:
        for line in Path(f'/proc/{pid}/numa_maps').read_text().splitlines():
            page = 4096
            for tok in line.split():
                if tok.startswith('kernelpagesize_kB='):
                    page = int(tok.split('=')[1]) * 1024
            for tok in line.split():
                if tok[0] == 'N' and '=' in tok and tok[1:tok.index('=')].isdigit():
                    n, v = tok[1:].split('=')
                    per[n] = per.get(n, 0) + int(v) * page
    except (FileNotFoundError, ProcessLookupError):
        return None
    return per


def machine_busy_ticks():
    f = [int(x) for x in Path('/proc/stat').read_text().splitlines()[0].split()[1:]]
    return sum(f) - f[3] - f[4]


def freq_khz(cpu):
    try:
        return int(Path(f'/sys/devices/system/cpu/cpu{cpu}/cpufreq/scaling_cur_freq').read_text())
    except OSError:
        return None


def limits():
    resource.setrlimit(resource.RLIMIT_AS, (48 << 30, 48 << 30))
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    Path('/proc/self/oom_score_adj').write_text('1000')


def snapshot(label, path):
    subprocess.run(['/encore/base/micromamba/envs/encbench/bin/python', str(R / 'src/snap.py'),
                    label, str(path)], stdout=subprocess.DEVNULL)


def prepare(stage, bucket_ids):
    exported = json.loads((COMMON / 'inputs/saq_b2/EXPORT_COMPLETE.json').read_text())
    store = exported['stores'][stage]
    batch = 128 if stage == 'cluster' else 32
    nbuckets = (3 * batch + 1) // 2
    dirs = build_directory(store['records'], nbuckets)
    cap = int(max(map(len, dirs)))
    width = store['record_bytes']
    limbs = (width * 8 + 14) // 15
    data = np.memmap(store['path'], mode='r', dtype='u1', shape=(store['records'], width))
    jobs = []
    for b in bucket_ids:
        ids = dirs[b]
        arr = np.zeros((cap, width), dtype=np.uint8)
        arr[:len(ids)] = data[ids.astype(np.int64)]
        target = max(2048, min(cap, math.isqrt(cap * limbs - 1) + 1))
        dim0 = 1 << (target - 1).bit_length()
        jobs.append(dict(bucket=int(b), real_records=int(len(ids)), cap=cap, width=width, dim0=dim0,
                         directory_sha256=hashlib.sha256(np.asarray(ids, dtype='<u4').tobytes()).hexdigest(),
                         records_sha256=hashlib.sha256(arr.tobytes()).hexdigest(), records=arr))
    return dict(stage=stage, batch=batch, buckets=nbuckets, cap=cap, width=width,
                store_sha256=store['sha256'], store_path=store['path'], jobs=jobs)


def _verify_job(args):
    folder, width, cap, expected = args
    arr = np.memmap(Path(folder) / 'records.bin', mode='r', dtype='u1', shape=(cap, width))
    records = [bytes(row) for row in arr]
    del arr
    try:
        res = verify(Path(folder), records, width, expected)
    except AssertionError as e:
        return dict(status='FAIL', error=str(e))
    trials = res['trials']
    keep = ['trial', 'warmup', 'target', 'client_init_s', 'client_query_generate_with_fresh_keys_s',
            'client_request_serialize_s', 'client_request_write_until_response_received_s',
            'client_response_recover_ciphertext_s', 'client_decrypt_s', 'client_bytes_decode_s',
            'warm_single_bucket_wall_s', 'request_bytes', 'key_bytes', 'response_bytes',
            'whole_response_field_parity', 'record_byte_parity']
    slim = []
    for t in trials:
        row = {k: t[k] for k in keep if k in t}
        row.update({k: t['server'][k] for k in ('server_request_deserialize_s',
                    'server_evaluate_and_response_encode_s', 'server_response_write_s')})
        slim.append(row)
    return dict(status=res['status'], n_measured=res['n_measured'], n_distinct_targets=res['n_distinct_targets'],
                public_context_setup_s=res['public_context_setup_s'], trials=slim)


def all_proc_ticks():
    out = {}
    for d in os.listdir('/proc'):
        if not d.isdigit():
            continue
        try:
            with open(f'/proc/{d}/stat') as f:
                s = f.read()
        except OSError:
            continue
        rp = s.rindex(')')
        fields = s[rp + 2:].split()
        out[int(d)] = (s[s.index('(') + 1:rp], (int(fields[6]) & 0x00200000) != 0, int(fields[11]) + int(fields[12]))
    return out


class Monitor(threading.Thread):
    """1 s machine/job sampler + watchdog; optional 50 ms server CPU trace; 5 s foreign-CPU scan."""

    def __init__(self, jobs, interval, fast=None):
        super().__init__(daemon=True)
        self.jobs, self.interval, self.fast = jobs, interval, fast
        self.samples, self.fast_trace, self.foreign = [], {}, []
        self.stop_event = threading.Event()
        self.tripped = None

    def kill_all(self, reason):
        if self.tripped is None:
            self.tripped = dict(reason=reason, time=time.time())
        for job in self.jobs:
            for key in ('server', 'client'):
                p = job.get(key)
                if p is not None and not job.get(key + '_exited'):
                    try:
                        os.killpg(p.pid, signal.SIGKILL)
                    except ProcessLookupError:
                        pass

    def my_pids(self):
        pids = {os.getpid()}
        for job in self.jobs:
            for key in ('server', 'client'):
                if job.get(key) is not None:
                    pids.add(job[key].pid)
        return pids

    def run(self):
        hz = os.sysconf('SC_CLK_TCK')
        last_busy, last_t = machine_busy_ticks(), time.time()
        last_cpu = {}
        next_slow = next_foreign = 0.0
        prev_scan, prev_scan_t = all_proc_ticks(), time.time()
        while not self.stop_event.is_set():
            now = time.time()
            if self.fast is not None:
                for job in self.jobs:
                    p = job.get('server')
                    if p is not None and not job.get('server_exited'):
                        v = schedstat_ns(p.pid)
                        if v is not None:
                            self.fast_trace.setdefault(job['j'], []).append((now, v))
            if now >= next_slow:
                next_slow = now + self.interval
                m = meminfo_kib()
                nodes = [node_free_file_kib(n) for n in (0, 1)]
                dt = max(now - last_t, 1e-6)
                job_cores = 0.0
                row = dict(t=now, mem_available_kib=m['MemAvailable'],
                           node_free_file_kib=[x[0] for x in nodes], node_memfree_kib=[x[1] for x in nodes],
                           node_anon_kib=[x[2] for x in nodes], jobs={})
                for job in self.jobs:
                    entry = {}
                    for key in ('server', 'client'):
                        p = job.get(key)
                        if p is None or job.get(key + '_exited'):
                            continue
                        c = schedstat_ns(p.pid)
                        st = proc_status(p.pid)
                        if c is not None:
                            if p.pid in last_cpu:
                                job_cores += (c - last_cpu[p.pid]) / 1e9 / dt
                            last_cpu[p.pid] = c
                        entry[key] = dict(cpu_ns=c, rss_kib=(st or {}).get('VmRSS'), hwm_kib=(st or {}).get('VmHWM'))
                    entry['freq_khz'] = [freq_khz(c) for c in job['server_cpus']]
                    row['jobs'][job['j']] = entry
                me = schedstat_ns(os.getpid()) or 0
                if 'self' in last_cpu:
                    job_cores += (me - last_cpu['self']) / 1e9 / dt
                last_cpu['self'] = me
                busy = machine_busy_ticks()
                row['machine_busy_cores'] = (busy - last_busy) / hz / dt
                row['job_cores'] = job_cores
                last_busy, last_t = busy, now
                self.samples.append(row)
                if self.tripped is None:
                    if m['MemAvailable'] < MEM_FLOOR_KIB:
                        self.kill_all('MemAvailable %.1f GiB below floor' % (m['MemAvailable'] / 2**20))
                    elif min(x[0] for x in nodes) < NODE_FLOOR_KIB:
                        self.kill_all('NUMA node free+file below floor: %s' % [x[0] for x in nodes])
            if now >= next_foreign:
                next_foreign = now + 5.0
                scan, scan_t = all_proc_ticks(), time.time()
                mine = self.my_pids()
                user = kern = 0
                top = []
                for pid, (comm, kthread, ticks) in scan.items():
                    if pid in mine or pid not in prev_scan:
                        continue
                    d = ticks - prev_scan[pid][2]
                    if d <= 0:
                        continue
                    if kthread:
                        kern += d
                    else:
                        user += d
                        top.append((d, pid, comm))
                span = max(scan_t - prev_scan_t, 1e-6)
                top.sort(reverse=True)
                self.foreign.append(dict(t=scan_t, span_s=span, foreign_user_cores=user / hz / span,
                                         kernel_thread_cores=kern / hz / span,
                                         top=[dict(pid=p, comm=c, cores=d / hz / span) for d, p, c in top[:5]]))
                prev_scan, prev_scan_t = scan, scan_t
            self.stop_event.wait(self.fast if self.fast is not None else self.interval)


def reap(job, key):
    p = job[key]
    pid, status, ru = os.wait4(p.pid, os.WNOHANG)
    if pid == 0:
        return False
    code = os.waitstatus_to_exitcode(status)
    p.returncode = code
    job[key + '_exited'] = time.time()
    job[key + '_exit_code'] = code
    job[key + '_rusage'] = dict(utime_s=ru.ru_utime, stime_s=ru.ru_stime, maxrss_kib=ru.ru_maxrss)
    return True


def run_wave(prepared, wave_dir, distinct, passes, mode, timeout=2400):
    """mode 'setup': parity gate with `distinct` targets once; mode 'online': distinct x passes."""
    assert sha(BINARY) == BINARY_SHA
    wave_dir.mkdir(parents=True, exist_ok=False)
    snaps = wave_dir / 'SNAPSHOTS.jsonl'
    snapshot('before', snaps)
    jobs = []
    for j, pj in enumerate(prepared['jobs']):
        node, server_cpus, sib = layout(j)
        folder = wave_dir / f"job{j:02d}_b{pj['bucket']:03d}"
        folder.mkdir()
        (folder / 'records.bin').write_bytes(pj['records'].tobytes())
        cap = pj['cap']
        count = min(cap, distinct)
        base = [round(i * (cap - 1) / (count - 1)) for i in range(count)] if count > 1 else [0]
        assert len(set(base)) == count
        targets = base * passes
        socket = Path('/tmp') / f'par_{os.getpid()}_{wave_dir.name}_{j}.sock'
        assert not socket.exists()
        common = [str(BINARY), '--socket', str(socket), '--record-count', str(cap),
                  '--record-bytes', str(pj['width']), '--dim0', str(pj['dim0']), '--warmup-trials', '1',
                  '--out', str(folder)]
        server_cmd = ['taskset', '-c', cpulist(server_cpus), 'numactl', f'--membind={node}'] + common + [
            '--role', 'server', '--record-file', str(folder / 'records.bin'), '--query-count', str(len(targets))]
        client_cmd = ['taskset', '-c', cpulist(sib), 'numactl', f'--membind={node}'] + common + [
            '--role', 'client', '--target-records', ','.join(map(str, targets))]
        plan = dict(job=j, bucket=pj['bucket'], real_records=pj['real_records'], cap=cap, width=pj['width'],
                    dim0=pj['dim0'], node=node, server_cpus=server_cpus, client_cpus=sib, targets=targets,
                    server_command=server_cmd, client_command=client_cmd, directory_sha256=pj['directory_sha256'],
                    records_sha256=pj['records_sha256'], mode=mode)
        (folder / 'PLAN.json').write_text(json.dumps(plan, indent=2))
        jobs.append(dict(j=j, folder=folder, socket=socket, node=node, server_cpus=server_cpus, client_cpus=sib,
                         server_cmd=server_cmd, client_cmd=client_cmd, targets=targets, plan=plan))
    mon = Monitor(jobs, 1.0, fast=0.05 if mode == 'online' else None)
    for job in jobs:
        job['slog'] = (job['folder'] / 'server.log').open('x')
        job['t_launch'] = time.time()
        job['server'] = subprocess.Popen(job['server_cmd'], env=ENV4, stdout=job['slog'], stderr=subprocess.STDOUT,
                                         preexec_fn=limits, start_new_session=True)
    mon.start()
    failure = None
    deadline = time.time() + timeout
    pending = set(range(len(jobs)))
    while pending and failure is None:
        for j in list(pending):
            job = jobs[j]
            if (job['folder'] / 'READY.json').exists():
                try:
                    ready = json.loads((job['folder'] / 'READY.json').read_text())
                except json.JSONDecodeError:
                    continue
                job['t_ready_seen'] = time.time()
                job['ready'] = ready
                job['setup_cpu_ns_at_ready'] = schedstat_ns(job['server'].pid)
                job['status_at_ready'] = proc_status(job['server'].pid)
                job['numa_at_ready'] = numa_bytes(job['server'].pid)
                pending.discard(j)
            elif reap(job, 'server'):
                failure = f"server {j} exited {job['server_exit_code']} before READY"
        if mon.tripped:
            failure = 'watchdog: ' + mon.tripped['reason']
        if time.time() > deadline:
            failure = 'READY timeout'
        time.sleep(0.05)
    t_barrier = time.time()
    if failure is None:
        for job in jobs:
            job['clog'] = (job['folder'] / 'client.log').open('x')
            job['t_client_launch'] = time.time()
            job['client'] = subprocess.Popen(job['client_cmd'], env=ENV4, stdout=job['clog'],
                                             stderr=subprocess.STDOUT, preexec_fn=limits, start_new_session=True)
        live = {(j, key) for j in range(len(jobs)) for key in ('client', 'server')}
        deadline = time.time() + timeout
        while live and failure is None:
            for j, key in list(live):
                if reap(jobs[j], key):
                    live.discard((j, key))
                    if jobs[j][key + '_exit_code'] != 0:
                        failure = f'{key} {j} exit {jobs[j][key + "_exit_code"]}'
            if mon.tripped:
                failure = 'watchdog: ' + mon.tripped['reason']
            if time.time() > deadline:
                failure = 'client/server timeout'
            time.sleep(0.05)
    if failure is not None:
        mon.kill_all('failure: ' + failure)
        time.sleep(1)
        for job in jobs:
            for key in ('client', 'server'):
                if job.get(key) is not None and not job.get(key + '_exited'):
                    try:
                        os.wait4(job[key].pid, 0)
                    except ChildProcessError:
                        pass
                    job[key].returncode = -9
    mon.stop_event.set()
    mon.join(timeout=10)
    t_end = time.time()
    for job in jobs:
        for key in ('slog', 'clog'):
            if job.get(key):
                job[key].close()
        if job['socket'].exists():
            job['socket'].unlink()
    snapshot('after', snaps)

    verifications = {}
    if failure is None:
        tasks = [(str(job['folder']), pj['width'], pj['cap'], len(job['targets']) + 1)
                 for job, pj in zip(jobs, prepared['jobs'])]
        with ProcessPoolExecutor(max_workers=min(16, len(tasks))) as pool:
            for job, res in zip(jobs, pool.map(_verify_job, tasks)):
                verifications[job['j']] = res
    for job in jobs:
        rb = job['folder'] / 'records.bin'
        if rb.exists():
            rb.unlink()

    rows = []
    for job in jobs:
        ready = job.get('ready') or {}
        row = dict(j=job['j'], bucket=job['plan']['bucket'], node=job['node'], server_cpus=job['server_cpus'],
                   client_cpus=job['client_cpus'], t_launch=job['t_launch'], t_ready_seen=job.get('t_ready_seen'),
                   launch_to_ready_s=(job['t_ready_seen'] - job['t_launch']) if job.get('t_ready_seen') else None,
                   matrix_s=ready.get('matrix_s'), server_context_s=ready.get('server_context_s'),
                   offline_s=ready.get('database_dependent_offline_s'),
                   total_setup_s=(ready['matrix_s'] + ready['server_context_s'] + ready['database_dependent_offline_s'])
                   if ready else None,
                   ready_rss_kib=(ready.get('memory_kib') or {}).get('Rss'),
                   ready_memory_kib=ready.get('memory_kib'),
                   setup_cpu_s=(job['setup_cpu_ns_at_ready'] / 1e9) if job.get('setup_cpu_ns_at_ready') else None,
                   status_at_ready=job.get('status_at_ready'), numa_at_ready=job.get('numa_at_ready'),
                   t_client_launch=job.get('t_client_launch'),
                   server_exit=job.get('server_exit_code'), server_rusage=job.get('server_rusage'),
                   client_exit=job.get('client_exit_code'), client_rusage=job.get('client_rusage'),
                   server_exited=job.get('server_exited'), client_exited=job.get('client_exited'),
                   verify=verifications.get(job['j']))
        rows.append(row)
    fast = {str(j): tr for j, tr in mon.fast_trace.items()}
    wave = dict(status='PASS' if failure is None and all(v.get('status') == 'PASS' for v in verifications.values())
                and len(verifications) == len(jobs) else 'FAIL',
                failure=failure, watchdog=mon.tripped, stage=prepared['stage'], k=len(jobs), mode=mode,
                distinct=distinct, passes=passes, t_first_launch=min(j['t_launch'] for j in jobs),
                t_barrier=t_barrier, t_end=t_end, jobs=rows, monitor=mon.samples, foreign=mon.foreign,
                binary=str(BINARY), binary_sha256=BINARY_SHA, store_sha256=prepared['store_sha256'])
    (wave_dir / 'WAVE.json').write_text(json.dumps(wave))
    if fast:
        (wave_dir / 'FAST_TRACE.json').write_text(json.dumps(fast))
    return wave
