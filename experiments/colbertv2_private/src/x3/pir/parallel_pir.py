import concurrent.futures
import hashlib
import json
import math
import multiprocessing as mp
import os
from pathlib import Path
import resource
import signal
import shutil
import subprocess
import time

import numpy as np
import psutil

from run_inspire_nq_batch import build_directory, plan_requests, assemble_payload


def save(path, value):
    path = Path(path)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False))
    tmp.replace(path)


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(8 << 20), b''):
            h.update(block)
    return h.hexdigest()


def public_dim0(records, width):
    limbs = (width * 8 + 14) // 15
    balanced = math.isqrt(records * limbs - 1) + 1
    target = max(2048, min(records, balanced))
    return 1 << (target - 1).bit_length()


def initialize_worker(core_groups, threads):
    cores = core_groups.get()
    os.sched_setaffinity(0, cores)
    threads = len(cores) if threads == 0 else threads
    for name in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS',
                 'NUMEXPR_NUM_THREADS', 'RAYON_NUM_THREADS'):
        os.environ[name] = str(threads)
    os.environ['CUDA_VISIBLE_DEVICES'] = ''


def stop_process(process, created):
    if process.poll() is None:
        current = psutil.Process(process.pid)
        if current.create_time() == created:
            os.killpg(process.pid, signal.SIGKILL)
        process.wait()


def check_bucket(folder, targets, width, expected, cap):
    report = json.loads((folder / 'parity.json').read_text())
    assert report['status'] == 'PASS'
    assert report['record_bytes'] == width and report['input_records'] == cap
    assert report['measured_targets'] == targets
    trials = report['trials']
    assert len(trials) == len(targets)
    assert all(not row['warmup'] for row in trials)
    assert [row['local_record_id'] for row in trials] == targets
    for row in trials:
        assert row['whole_response_field_parity'] and row['decoded_record_byte_parity']
        assert row['fresh_client_and_secret_key_generation']
        assert row['serialized_upload_bytes'] == (row['serialized_key_payload_bytes']
                                                  + row['serialized_query_without_keys_bytes'])
    assert (folder / 'recovered.bin').read_bytes() == expected
    return report


def execute_bucket(task):
    out, binary, stage, bucket, ids, cap, meta, targets, deadline = task
    out, binary = Path(out), Path(binary)
    folder = out / stage / f'bucket_{bucket:05d}'
    folder.mkdir(parents=True, exist_ok=True)
    width = meta['record_bytes']
    store = np.memmap(meta['path'], dtype=np.uint8, mode='r',
                      shape=(meta['records'], width))
    expected = b''.join(bytes(store[int(ids[t])]) if t < len(ids) else bytes(width)
                        for t in targets)
    binding = dict(stage=stage, bucket=bucket, cap=cap, width=width,
                   targets=targets, directory_sha256=hashlib.sha256(ids.tobytes()).hexdigest(),
                   expected_sha256=hashlib.sha256(expected).hexdigest(), binary_sha256=sha(binary),
                   store_sha256=meta['sha256'], dim0=public_dim0(cap, width))
    complete = folder / 'COMPLETE.json'
    if complete.exists():
        prior = json.loads(complete.read_text())
        assert prior['binding'] == binding
        for name, digest in prior['artifacts'].items():
            assert sha(folder / name) == digest
        prior['reused'] = True
        return bucket, check_bucket(folder, targets, width, expected, cap), prior
    assert time.time() < deadline, 'Campaign deadline reached'
    assert shutil.disk_usage(out).free > 60 * 2**30, 'Disk reserve reached'
    # Each concurrent worker has its own ephemeral input; source stores are read-only.
    source = folder / 'input.records.bin'
    with source.open('wb') as f:
        for start in range(0, len(ids), 256):
            f.write(np.asarray(store[ids[start:start + 256]], dtype=np.uint8).tobytes())
        for _ in range(cap - len(ids)):
            f.write(bytes(width))
    assert source.stat().st_size == cap * width
    command = ['/usr/bin/time', '-v', '-o', str(folder / 'resources.txt'), str(binary),
               '--record-file', str(source), '--record-bytes', str(width),
               '--target-records', ','.join(map(str, targets)), '--dim0', str(binding['dim0']),
               '--warmup-trials', '0', '--out-report-json', str(folder / 'measurement.json'),
               '--out-parity-json', str(folder / 'parity.json'),
               '--out-recovered-file', str(folder / 'recovered.bin')]
    save(folder / 'INPUT.json', dict(binding=binding, input_sha256=sha(source),
                                    command=command, cpu_affinity=sorted(os.sched_getaffinity(0))))
    start = time.time()
    def limits():
        resource.setrlimit(resource.RLIMIT_AS, (48 << 30, 48 << 30))
        resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    with (folder / 'crypto.log').open('ab') as log:
        process = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT,
                                   start_new_session=True, preexec_fn=limits)
        proc = psutil.Process(process.pid)
        created = proc.create_time()
        save(folder / 'OWNER.json', dict(pid=process.pid, created=created,
                                        boot=psutil.boot_time(), command=command))
        try:
            code = process.wait(timeout=min(7200, max(1, deadline - time.time())))
        finally:
            stop_process(process, created)
    assert code == 0, f'Bucket failed: {folder}, exit {code}'
    report = check_bucket(folder, targets, width, expected, cap)
    names = ['INPUT.json', 'measurement.json', 'parity.json', 'recovered.bin', 'resources.txt']
    done = dict(status='PASS', binding=binding, reused=False, cold_bucket_wall_s=time.time() - start,
                artifacts={n: sha(folder / n) for n in names}, completed=time.time())
    save(complete, done)
    # Only our exact scratch file is removed after byte/hash verification.
    assert source.resolve().parent == folder.resolve()
    source.unlink()
    return bucket, report, done


def fetch_stage(out, binary, stage, requests, store_meta, bucket_count,
                workers=12, threads=4, cpus=None, deadline=None):
    out, binary = Path(out), Path(binary)
    out.mkdir(parents=True, exist_ok=True)
    cpus = list(range(64)) if cpus is None else cpus
    deadline = time.time() + 48 * 3600 if deadline is None else deadline
    assert len(requests) == 1, 'Measure one complete search at a time'
    start = time.perf_counter()
    memory_budget = math.ceil(1.2 * store_meta.get('pir_peak_rss_bytes', 32 * 2**30)) + 256 * 2**20
    memory_workers = (psutil.virtual_memory().available - 64 * 2**30) // memory_budget
    workers = min(workers, bucket_count, len(cpus) // max(2, threads), memory_workers)
    assert workers >= 1, 'RAM reserve'
    assert len(cpus) >= workers * threads
    assert shutil.disk_usage(out).free >= 60 * 2**30, 'Disk reserve'
    stage_dir = out / stage
    stage_dir.mkdir(exist_ok=True)
    directory = build_directory(store_meta['records'], bucket_count)
    cap = max(map(len, directory))
    plan_path = stage_dir / 'PLAN.json'
    if plan_path.exists():
        plan = json.loads(plan_path.read_text())
        assert plan['requests'] == requests and plan['cap'] == cap
    else:
        plan = plan_requests(requests, directory, cap)
        plan['store_meta'] = store_meta
        save(plan_path, plan)
    meta_size = store_meta['records'] * store_meta['record_bytes']
    assert Path(store_meta['path']).stat().st_size == meta_size
    tasks = [(str(out), str(binary), stage, b, ids, cap, store_meta,
              [r['local_record_id'] for r in plan['bucket_targets'][b]], deadline)
             for b, ids in enumerate(directory)]
    context = mp.get_context('spawn')
    groups = context.Queue()
    if threads == 0:
        core_groups = [list(map(int, part)) for part in np.array_split(cpus, workers)]
    else:
        core_groups = [cpus[i * threads:(i + 1) * threads] for i in range(workers)]
    for cores in core_groups:
        groups.put(cores)
    reports, completed, sample_rss = {}, {}, []
    pool = concurrent.futures.ProcessPoolExecutor(max_workers=workers, mp_context=context,
            initializer=initialize_worker, initargs=(groups, threads))
    futures = set()
    try:
        pending = iter(tasks)
        for _ in range(min(workers, len(tasks))):
            futures.add(pool.submit(execute_bucket, next(pending)))
        while futures:
            ready, futures = concurrent.futures.wait(futures, timeout=5,
                                 return_when=concurrent.futures.FIRST_COMPLETED)
            for future in ready:
                b, report, done = future.result()
                reports[b], completed[b] = report, done
                task = next(pending, None)
                if task is not None:
                    futures.add(pool.submit(execute_bucket, task))
            children = psutil.Process().children(recursive=True)
            rss = 0
            for proc in children:
                if proc.is_running():
                    try:
                        rss += proc.memory_info().rss
                    except psutil.NoSuchProcess:
                        pass
            sample_rss.append(rss)
            save(out / 'STATUS.json', dict(phase=stage, completed_buckets=len(reports),
                 total_buckets=bucket_count, workers=workers, threads=threads,
                 descendant_rss_bytes=rss, memory_available=psutil.virtual_memory().available,
                 disk_free=shutil.disk_usage(out).free, time=time.time()))
    except BaseException:
        for future in futures:
            future.cancel()
        # Only descendants of this campaign are owned here; exporters are separate jobs.
        children = psutil.Process().children(recursive=True)
        for proc in reversed(children):
            if proc.is_running():
                try:
                    proc.kill()
                except psutil.NoSuchProcess:
                    pass
        pool.shutdown(wait=False, cancel_futures=True)
        raise
    else:
        pool.shutdown(wait=True)
    all_trials, fingerprints, payloads = [], set(), []
    for b in range(bucket_count):
        report = reports[b]
        for trial in report['trials']:
            fp = trial['public_key_fingerprint64']
            assert fp not in fingerprints
            fingerprints.add(fp)
            all_trials.append(trial)
        payloads.append((stage_dir / f'bucket_{b:05d}' / 'recovered.bin').read_bytes())
    rows = [items[0] for items in plan['bucket_targets']]
    payload = assemble_payload(requests[0], rows, payloads, store_meta['record_bytes'])
    source_store = np.memmap(store_meta['path'], dtype=np.uint8, mode='r',
                             shape=(store_meta['records'], store_meta['record_bytes']))
    assert payload == b''.join(bytes(source_store[r]) for r in requests[0])
    output = out / f'{stage}.q0.bin'
    output.write_bytes(payload)
    fields = ['serialized_upload_bytes', 'serialized_key_payload_bytes',
              'serialized_query_without_keys_bytes', 'serialized_response_bytes',
              'client_query_gen_including_keys_wall_s',
              'client_init_wall_s', 'bucket_online_including_validation_wall_s',
              'serialization_and_server_deserialization_wall_s', 'server_online_wall_s',
              'crypto_decode_wall_s', 'byte_decode_and_parity_wall_s']
    result = dict(status='PASS', physical_queries=bucket_count,
        logical_queries=len(requests[0]), dummy_queries=bucket_count - len(requests[0]),
        cap=cap, record_bytes=store_meta['record_bytes'],
        dim0=public_dim0(cap, store_meta['record_bytes']),
        workers=workers, threads_per_worker=threads, cpus=cpus,
        worker_cpu_groups=core_groups, worker_memory_budget_bytes=memory_budget,
        concurrency_policy='At most32workers, at least2physicalcores each;64GiB memory reserve; '
                           '1.2 times maximum-bucket pilot RSS plus256MiB per worker. '
                           'Identical public-shape resource policy for all systems.',
        execution_wall_s=time.perf_counter() - start,
        reused_buckets=sum(row['reused'] for row in completed.values()),
        comparable_cold_latency=not any(row['reused'] for row in completed.values()),
        component_work_sums={f: sum(t[f] for t in all_trials) for f in fields},
        peak_sampled_descendant_rss_bytes=max(sample_rss, default=0),
        rss_scope='Sum of child RSS sampled every <=5s; shared mappings can be counted repeatedly; not client RSS.',
        payload_sha256=sha(output), all_public_key_fingerprints=sorted(fingerprints),
        bucket_proofs={str(b): sha(stage_dir / f'bucket_{b:05d}' / 'COMPLETE.json') for b in reports},
        scope='Measured cold bounded-memory stage including input preparation, true DB-dependent '
              'preprocessing, fresh per-bucket keys, serialized in-process request/response, '
              'decoding and verification. No warmup, network or all-resident online latency. '
              'Component sums are computational work, not parallel wall-clock latency.')
    save(stage_dir / 'COMPLETE.json', result)
    return result
