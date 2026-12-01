import argparse
import concurrent.futures
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import threading
import time
import traceback


SOURCE = Path(__file__).resolve().parent
BOOT = Path('/proc/sys/kernel/random/boot_id').read_text().strip()


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(1 << 22), b''):
            h.update(block)
    return h.hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def save(path, value):
    path = Path(path)
    temp = path.with_suffix(path.suffix + f'.tmp.{os.getpid()}.{threading.get_ident()}')
    temp.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')
    os.replace(temp, path)


def identity(pid):
    stat = Path(f'/proc/{pid}/stat').read_text().rsplit(')', 1)[1].split()
    return dict(pid=pid, start_ticks=int(stat[19]), boot_id=BOOT)


def alive(record):
    if record['boot_id'] != BOOT or not Path(f'/proc/{record["pid"]}/stat').exists():
        return False
    stat = Path(f'/proc/{record["pid"]}/stat').read_text().rsplit(')', 1)[1].split()
    return stat[0] != 'Z' and identity(record['pid']) == {key: record[key] for key in ('pid', 'start_ticks', 'boot_id')}


def resources(path):
    disk = shutil.disk_usage(path)
    mem = dict(line.split(':', 1) for line in Path('/proc/meminfo').read_text().splitlines())
    try:
        gpu = subprocess.run(['nvidia-smi', '--query-gpu=index,memory.used,memory.total,utilization.gpu',
                              '--format=csv,noheader,nounits'], capture_output=True, text=True, timeout=10)
        gpu_value = dict(gpu_csv=gpu.stdout.strip(), gpu_exit=gpu.returncode, gpu_stderr=gpu.stderr.strip())
    except subprocess.TimeoutExpired:
        gpu_value = dict(gpu_csv=None, gpu_exit=None, gpu_stderr='nvidia-smi read timed out')
    return dict(time=time.time(), disk_free_bytes=disk.free, memory_available=mem['MemAvailable'].strip(),
                **gpu_value)


def resolve(plan_path, path):
    result = Path(path)
    return result if result.is_absolute() else plan_path.parent / result


def verify_startup(plan, plan_path):
    manifest_path = SOURCE / 'SOURCE_MANIFEST.json'
    manifest = read(manifest_path)
    assert isinstance(manifest, dict) and manifest
    for name, expected in manifest.items():
        path = (SOURCE / name).resolve()
        assert path.is_relative_to(SOURCE)
        assert sha(path) == expected, name
    for required in ['run_native_campaign.py', 'PLAN.json', 'quality/native_common.py',
                     'quality/build_native_index.py', 'quality/search_native_index.py',
                     'audit/verify_native_quality_metrics.py', 'audit/verify_tiny_native_index.py',
                     'audit/COURIER_COMPARISON_INPUTS.json']:
        assert required in manifest, required
    assert plan_path.resolve() == (SOURCE / 'PLAN.json').resolve()
    assert len(plan['lanes']) == 2
    datasets = [dataset for lane in plan['lanes'] for dataset in lane['datasets']]
    assert len(datasets) == len(set(datasets)) == 6
    assert set(datasets) == {'nq', 'hotpotqa', 'msmarco', 'climate-fever', 'fever', 'dbpedia'}
    assert plan['disk_reserve_gib'] >= 60
    assert set(g['name'] for g in plan['gates']) == {'gpu_encoder_parity', 'independent_real_pilot', 'crypto_roundtrip'}
    proofs = []
    for gate in plan['gates']:
        assert gate['path'] and gate['sha256'] and gate['checks'], gate['name']
        path = resolve(plan_path, gate['path'])
        assert sha(path) == gate['sha256'], gate['name']
        value = read(path)
        for check in gate['checks']:
            actual = value
            for component in check['pointer'].strip('/').split('/'):
                actual = actual[int(component)] if isinstance(actual, list) else actual[component]
            if 'equals' in check:
                assert actual == check['equals'], (gate['name'], check)
            if 'minimum' in check:
                assert actual >= check['minimum'], (gate['name'], check)
        if gate['name'] == 'gpu_encoder_parity':
            assert value['producer_source']['sha256'] == manifest['quality/native_common.py']
        proofs.append(dict(name=gate['name'], path=str(path), sha256=gate['sha256']))
    prefix = resolve(plan_path, plan['faiss_prefix'])
    assert (prefix / 'lib/python3.11/site-packages/faiss').is_dir()
    assert (prefix / 'lib').is_dir()
    allowed = os.sched_getaffinity(0)
    for lane in plan['lanes']:
        assert set(lane['cpu_cores']).issubset(allowed)
        assert len(lane['cpu_cores']) == 4 and str(lane['gpu']) != '4'
    return dict(source=str(SOURCE), manifest=manifest, manifest_sha256=sha(manifest_path),
                plan_sha256=sha(plan_path), gates=proofs, faiss_prefix=str(prefix))


def launch(args):
    verify_startup(read(args.plan), args.plan)
    args.run_root.mkdir(parents=True, exist_ok=True)
    with (args.run_root / 'launch.lock').open('a+') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        owner_path = args.run_root / 'OWNER.json'
        if owner_path.exists() and alive(read(owner_path)):
            raise RuntimeError('campaign owner is already running')
        if owner_path.exists() and not args.resume:
            raise RuntimeError('existing campaign requires explicit --resume')
        command = [sys.executable, '-u', str(Path(__file__).resolve()), '--run-root', str(args.run_root), '--plan', str(args.plan)]
        if args.resume:
            command.append('--resume')
        with (args.run_root / f'manager_{int(time.time())}.log').open('wb') as log:
            process = subprocess.Popen(command, stdin=subprocess.DEVNULL, stdout=log,
                                       stderr=subprocess.STDOUT, start_new_session=True)
        record = identity(process.pid) | dict(command=command, source=str(SOURCE), launched=time.time())
        save(args.run_root / f'LAUNCH_{record["pid"]}.json', record)
        print(json.dumps(record), flush=True)


def manage(args):
    args.run_root.mkdir(parents=True, exist_ok=True)
    lock = (args.run_root / 'run.lock').open('a+')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    owner_path = args.run_root / 'OWNER.json'
    if owner_path.exists():
        previous = read(owner_path)
        assert not alive(previous), 'existing live owner'
        assert args.resume, 'existing owner requires explicit --resume'
        save(args.run_root / f'OWNER_PREVIOUS_{previous["pid"]}.json', previous)
    for running in args.run_root.glob('*/*.RUNNING.json'):
        previous_stage = read(running)
        if previous_stage.get('owner'):
            assert not alive(previous_stage['owner']), f'previous stage still running: {running}'
    plan = read(args.plan)
    startup = verify_startup(plan, args.plan)
    comparison = read(SOURCE / 'audit/COURIER_COMPARISON_INPUTS.json')
    save(owner_path, identity(os.getpid()) | dict(source=str(SOURCE), started=time.time(), startup=startup))
    save(args.run_root / 'STARTUP.json', startup | dict(resources=resources(args.run_root)))
    stop = threading.Event()
    states, state_lock = {}, threading.Lock()

    def update(dataset, **values):
        with state_lock:
            states.setdefault(dataset, {}).update(values)
            save(args.run_root / 'STATUS.json', dict(status='running', updated=time.time(),
                 stop_further_jobs=stop.is_set(), datasets=states,
                 scope='Finite native ColBERTv2 quality and numeric audits; PIR/E2E scheduled separately'))

    def reserve():
        if shutil.disk_usage(args.run_root).free < plan['disk_reserve_gib'] * (1 << 30):
            stop.set()
            save(args.run_root / 'DISK_STOP.json', dict(at=time.time(), reserve_gib=plan['disk_reserve_gib']))
        return not stop.is_set()

    def stage(dataset, lane, name, command, artifact):
        folder = args.run_root / dataset
        passed = folder / f'{name}.PASS.json'
        if passed.exists():
            saved = read(passed)
            assert saved['source_manifest_sha256'] == startup['manifest_sha256']
            assert artifact.exists() and sha(artifact) == saved['artifact_sha256']
            update(dataset, stage=name, status='resumed_completed_stage')
            return True
        if not reserve():
            update(dataset, stage=name, status='deferred_disk_reserve')
            return False
        prefix = startup['faiss_prefix']
        env = dict(os.environ)
        env.update(CUDA_VISIBLE_DEVICES=str(lane['gpu']), OMP_NUM_THREADS='4', MKL_NUM_THREADS='4',
                   OPENBLAS_NUM_THREADS='4', NUMEXPR_NUM_THREADS='4', TOKENIZERS_PARALLELISM='false',
                   PYTHONPATH=str(Path(prefix) / 'lib/python3.11/site-packages'),
                   LD_LIBRARY_PATH=str(Path(prefix) / 'lib'), HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1')
        argv = ['taskset', '-c', ','.join(map(str, lane['cpu_cores']))] + command
        invocation = dict(dataset=dataset, stage=name, argv=argv, cwd=str(SOURCE), started=time.time(),
                          environment={key: env[key] for key in ['CUDA_VISIBLE_DEVICES', 'OMP_NUM_THREADS',
                          'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'NUMEXPR_NUM_THREADS', 'TOKENIZERS_PARALLELISM',
                          'PYTHONPATH', 'LD_LIBRARY_PATH', 'HF_HUB_OFFLINE', 'TRANSFORMERS_OFFLINE']},
                          before=resources(args.run_root), source_manifest_sha256=startup['manifest_sha256'])
        update(dataset, stage=name, status='running')
        with (folder / f'{name}_{int(time.time())}.log').open('wb') as log:
            process = subprocess.Popen(argv, cwd=SOURCE, env=env, stdin=subprocess.DEVNULL,
                                       stdout=log, stderr=subprocess.STDOUT)
            invocation['owner'] = identity(process.pid) if Path(f'/proc/{process.pid}/stat').exists() else None
            save(folder / f'{name}.RUNNING.json', invocation)
            last_sample = time.monotonic()
            while process.poll() is None:
                if time.monotonic() - last_sample >= 60:
                    save(folder / 'RESOURCES.json', resources(args.run_root))
                    reserve()
                    last_sample = time.monotonic()
                time.sleep(2)
        invocation.update(exit_code=process.returncode, finished=time.time(), after=resources(args.run_root))
        save(folder / f'{name}.EXIT.json', invocation)
        if process.returncode or not artifact.exists():
            failure = invocation | dict(reason='nonzero exit or missing completion artifact')
            save(folder / 'FAILURE.json', failure)
            update(dataset, stage=name, status='failed')
            return False
        value = read(artifact)
        if name == 'encode':
            corpus_input = read(artifact.parent / 'INPUTS.json')
            assert not corpus_input['sample_only']
            assert value['documents'] == corpus_input['documents'] == corpus_input['corpus_stats']['n_docs']
            for name in ('query_ids.json', 'query_texts.json', 'qrels.json'):
                assert corpus_input['query_sha256'][name] == comparison['datasets'][dataset]['inputs'][name]['sha256']
            invocation['corpus'] = dict(dataset=corpus_input['dataset'], documents=value['documents'],
                                       docs_ordered_sha256=corpus_input['docs_ordered_sha256'],
                                       input_sha256=sha(artifact.parent / 'INPUTS.json'))
        if name == 'audit':
            assert value['status'] == 'PASS' and value['query_count'] == 400 and value['configuration_count'] == 24
        if name == 'search':
            assert value['query_count'] == 400 and value['configurations'] == 24
        invocation.update(artifact=str(artifact), artifact_sha256=sha(artifact))
        save(passed, invocation)
        update(dataset, stage=name, status='passed')
        return True

    def worker(lane):
        for dataset in lane['datasets']:
            folder = args.run_root / dataset
            folder.mkdir(exist_ok=True)
            if (folder / 'FAILURE.json').exists():
                update(dataset, status='prior_failure_preserved_no_retry')
                continue
            if not reserve():
                update(dataset, status='deferred_disk_reserve')
                continue
            index, search, audit = folder / 'index', folder / 'search', folder / 'audit'
            try:
                build_command = [sys.executable, '-u', str(SOURCE / 'quality/build_native_index.py'),
                    '--dataset', dataset, '--output', str(index), '--batch-size', '32',
                    '--gpu-memory-fraction', '0.20', '--min-free-gib', str(plan['disk_reserve_gib'])]
                search_command = [sys.executable, '-u', str(SOURCE / 'quality/search_native_index.py'),
                    '--index', str(index), '--output', str(search), '--gpu-memory-fraction', '0.20',
                    '--min-free-gib', str(plan['disk_reserve_gib'])]
                if args.resume and index.exists():
                    build_command.append('--resume')
                if args.resume and search.exists():
                    search_command.append('--resume')
                stages = [('encode', build_command, index / 'ENCODE_COMPLETE.json'),
                          ('search', search_command, search / 'SEARCH_COMPLETE.json'),
                          ('audit', [sys.executable, '-u', str(SOURCE / 'audit/verify_native_quality_metrics.py'),
                                     '--index', str(index), '--search', str(search), '--out', str(audit)]
                                    + comparison['datasets'][dataset]['append_audit_argv'], audit / 'VERIFIED.json')]
                for name, command, artifact in stages:
                    if not stage(dataset, lane, name, command, artifact):
                        break
                else:
                    save(folder / 'COMPLETE.json', dict(status='PASS', dataset=dataset, at=time.time(),
                         scope='Quality and independent saved-trace numerical audit only; not PIR/E2E.',
                         audit_sha256=sha(audit / 'VERIFIED.json')))
                    update(dataset, status='complete')
            except Exception as error:
                save(folder / 'FAILURE.json', dict(dataset=dataset, at=time.time(), error=repr(error), traceback=traceback.format_exc()))
                update(dataset, status='failed')

    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
        for result in pool.map(worker, plan['lanes']):
            pass
    expected = [dataset for lane in plan['lanes'] for dataset in lane['datasets']]
    complete = all((args.run_root / dataset / 'COMPLETE.json').exists() for dataset in expected)
    result = dict(status='PASS' if complete else 'INCOMPLETE', finished=time.time(), datasets=states,
                  source_manifest_sha256=startup['manifest_sha256'], plan_sha256=startup['plan_sha256'],
                  scope='All six quality datasets and independent numeric audits only. PIR/E2E is not claimed.')
    save(args.run_root / ('COMPLETE.json' if complete else 'FAILURE.json'), result)
    save(args.run_root / 'STATUS.json', result)
    return 0 if complete else 1


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--run-root', type=Path, required=True)
    p.add_argument('--plan', type=Path, default=SOURCE / 'PLAN.json')
    p.add_argument('--launch', action='store_true')
    p.add_argument('--resume', action='store_true')
    args = p.parse_args()
    args.run_root, args.plan = args.run_root.resolve(), args.plan.resolve()
    if args.launch:
        launch(args)
        return 0
    try:
        return manage(args)
    except Exception as error:
        args.run_root.mkdir(parents=True, exist_ok=True)
        save(args.run_root / f'STARTUP_FAILURE_{os.getpid()}.json', dict(at=time.time(), error=repr(error), traceback=traceback.format_exc()))
        raise


if __name__ == '__main__':
    sys.exit(main())
