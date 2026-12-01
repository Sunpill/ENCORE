import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import resource
import signal
import statistics
import subprocess
import sys
import time

from memory_monitor import ProcessTreeMemory

HERE = Path(__file__).resolve().parent
COMMON = Path('/encore/runs/pir_completion_0916')
OLD = Path('/encore/runs/eval_0916/selected_cost_run_1789488494')
REPO = Path('/encore/base/gpu_inspire/pm/research/InsPIRe')


def save(path, value):
    with Path(path).open('x') as stream:
        json.dump(value, stream, indent=2, allow_nan=False)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def compile_binary(out):
    deps = REPO/'target/release/deps'
    rustc = '/encore/base/.rustup/toolchains/nightly-2024-02-07-x86_64-unknown-linux-gnu/bin/rustc'
    cmd = [rustc, '--edition=2021', '--crate-name', 'inspire_actor', '-C', 'opt-level=3',
           '-C', 'target-cpu=native', '-L', 'dependency='+str(deps),
           '-L', 'native='+str(REPO/'target/release/build/inspire-da9f60cef11153e4/out'),
           '-l', 'stdc++', str(HERE/'inspire_actor.rs'), '-o', str(out/'inspire_actor')]
    libraries = {}
    for name in ['inspire', 'spiral_rs', 'clap', 'log', 'rand', 'rand_chacha', 'env_logger', 'serde_json']:
        paths = sorted(deps.glob('lib'+name+'-*.rlib'))
        assert paths and (len(paths) == 1 or name == 'env_logger'), (name, paths)
        chosen = paths[0]
        libraries[str(chosen)] = sha(chosen)
        cmd += ['--extern', name+'='+str(chosen)]
    with (out/'compile.log').open('x') as log:
        done = subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT, timeout=900)
    assert done.returncode == 0, 'Actor source build failed; no crypto measurements started'
    save(out/'BUILD.json', dict(command=cmd, dependencies=libraries,
        source_sha256=sha(HERE/'inspire_actor.rs'), binary_sha256=sha(out/'inspire_actor')))
    return out/'inspire_actor'


def encode15(record):
    result, word, count = [], 0, 0
    for byte in record:
        word |= byte << count
        count += 8
        while count >= 15:
            result.append(word & 32767)
            word >>= 15
            count -= 15
    if count:
        result.append(word)
    return result


def verify(folder, records, width, expected_trials):
    import numpy as np
    client = json.loads((folder/'CLIENT.json').read_text())
    assert len(client['trials']) == expected_trials
    assert len({r['public_key_fingerprint64'] for r in client['trials']}) == expected_trials
    rows, degree, limbs = client['db_rows'], client['degree'], client['record_limbs']
    for trial in client['trials']:
        target = trial['target']
        expected = np.zeros(client['response_limbs'], dtype='<u8')
        first = target % (rows*degree)
        for rid in range(first, len(records), rows*degree):
            offset = rid//(rows*degree)*limbs
            expected[offset:offset+limbs] = encode15(records[rid])
        actual = np.fromfile(folder/f"trial_{trial['trial']}.fields.u64", dtype='<u8')
        assert np.array_equal(actual, expected), 'Full response field parity failed'
        assert (folder/f"trial_{trial['trial']}.recovered.bin").read_bytes() == records[target], 'Recovered record bytes differ'
        assert trial['request_bytes'] >= trial['key_bytes'] > 0
        assert trial['response_bytes'] == trial['server']['response_bytes']
        trial['whole_response_field_parity'] = True
        trial['record_byte_parity'] = True
    measured = [r for r in client['trials'] if not r['warmup']]
    fields = [k for k,v in measured[0].items() if k.endswith('_s') and isinstance(v, float)]
    summary = {k: dict(mean=statistics.mean(r[k] for r in measured),
        median=statistics.median(r[k] for r in measured), minimum=min(r[k] for r in measured),
        maximum=max(r[k] for r in measured)) for k in fields}
    for k in ['server_request_deserialize_s', 'server_evaluate_and_response_encode_s', 'server_response_write_s']:
        summary[k] = dict(mean=statistics.mean(r['server'][k] for r in measured),
            median=statistics.median(r['server'][k] for r in measured),
            minimum=min(r['server'][k] for r in measured), maximum=max(r['server'][k] for r in measured))
    return dict(status='PASS', trials=client['trials'], n_measured=len(measured),
        n_distinct_targets=len({r['target'] for r in measured}), mean_and_median_seconds=summary,
        public_context_setup_s=client['client_public_context_s'],
        scope='Per-bucket warm direct client clock. One server bucket resident; fresh key per invocation; local IPC. Not summed full-search wall time. Offline, public context setup and parity validation reported separately.')


def run_case(binary, folder, records, width, dim0, bits=None):
    folder.mkdir()
    input_file = folder/'records.bin'
    input_file.write_bytes(b''.join(records))
    distinct = [round(i*(len(records)-1)/29) for i in range(30)] if bits else [0, len(records)//2, len(records)-1]
    assert len(set(distinct)) == (30 if bits else 3)
    targets = distinct*3
    socket = folder/'actor.sock'
    # sockaddr_un is short; the owned short alias is outside scientific data paths.
    if len(str(socket).encode()) >= 100:
        socket = Path('/tmp')/f'courier_actor_{os.getpid()}_{folder.name}.sock'
    assert not socket.exists()
    common = [str(binary), '--socket', str(socket), '--record-count', str(len(records)),
        '--record-bytes', str(width),
        '--dim0', str(dim0), '--warmup-trials', '1', '--out', str(folder)]
    env = dict(os.environ, CUDA_VISIBLE_DEVICES='', RAYON_NUM_THREADS='4',
        OMP_NUM_THREADS='4', OPENBLAS_NUM_THREADS='4', MKL_NUM_THREADS='4')
    def limits():
        resource.setrlimit(resource.RLIMIT_AS, (48 << 30, 48 << 30))
        resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    command = ['taskset', '-c', '4-7']+common+['--role', 'server', '--record-file', str(input_file), '--query-count', str(len(targets))]
    raw_client_command = common+['--role', 'client', '--target-records', ','.join(map(str, targets))]
    client_command = ['taskset', '-c', '0-3']+raw_client_command
    # resident_client validates the binary path as its first argument.
    client_json = folder/'CLIENT_COMMAND.json'
    save(client_json, raw_client_command)
    if bits:
        client_command = ['taskset', '-c', '0-3', sys.executable, str(HERE/'resident_client.py'),
            '--out', str(folder/'resident_client'), '--bits', str(bits),
            '--command-json', str(client_json), '--cores', '0,1,2,3']
    save(folder/'PLAN.json', dict(server_command=command, client_command=client_command,
        input_sha256=sha(input_file), targets=targets, source_scope='Actual public-hash maximum occupancy bucket; padded store bytes.'))
    with (folder/'server.log').open('x') as slog, (folder/'client.log').open('x') as clog:
        server = subprocess.Popen(command, env=env, stdout=slog, stderr=subprocess.STDOUT,
            preexec_fn=limits, start_new_session=True)
        client = None
        try:
            with ProcessTreeMemory(server.pid) as server_memory:
                deadline = time.monotonic()+1800
                while not (folder/'READY.json').exists():
                    assert server.poll() is None and time.monotonic()<deadline, 'Server startup failed/timed out'
                    time.sleep(.2)
                client = subprocess.Popen(client_command, env=env, stdout=clog, stderr=subprocess.STDOUT,
                    preexec_fn=limits, start_new_session=True)
                with ProcessTreeMemory(client.pid) as client_memory:
                    assert client.wait(timeout=7200) == 0, 'Client failed'
                    assert server.wait(timeout=60) == 0, 'Server failed'
            save(folder/'ISOLATED_MEMORY.json', dict(server=server_memory.report(),
                client=client_memory.report(), scope='Disjoint process trees; server monitoring begins immediately after spawn and includes preprocessing. No server memory counted as client. The client is both models plus public state plus one bucket crypto; not the parallel full-search peak.'))
        finally:
            for process in [client, server]:
                if process is not None and process.poll() is None:
                    os.killpg(process.pid, signal.SIGKILL)
                    process.wait()
            if socket.exists():
                socket.unlink()
    result = verify(folder, records, width, len(targets)+1)
    save(folder/'VERIFIED.json', result)
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--execute', action='store_true', required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    os.sched_setaffinity(0, set(range(8)))
    binary = compile_binary(args.out)
    # Obvious codec/field case gates every subsequent actual-data measurement.
    smoke = [bytes((j+i)%256 for i in range(32)) for j in range(16)]
    run_case(binary, args.out/'smoke', smoke, 32, 2048)
    sys.path.insert(0, str(COMMON/'source'))
    from run_inspire_nq_batch import build_directory
    import numpy as np
    cases = []
    for bits, manifest in [(1, OLD/'nq_b1_p256_export/EXPORT_COMPLETE.json'),
                           (2, COMMON/'inputs/saq_b2/EXPORT_COMPLETE.json')]:
        exported = json.loads(manifest.read_text())
        for stage in ['cluster', 'text']:
            store = exported['stores'][stage]
            dirs = build_directory(store['records'], 384)
            bucket = max(range(384), key=lambda i: len(dirs[i]))
            ids = dirs[bucket]
            data = np.memmap(store['path'], dtype=np.uint8, mode='r', shape=(store['records'], store['record_bytes']))
            records = [bytes(data[int(i)]) for i in ids]
            case = f'saq_b{bits}_{stage}'
            limbs = (store['record_bytes']*8+14)//15
            balanced = math.isqrt(len(ids)*limbs-1)+1
            target = max(2048, min(len(ids), balanced))
            dim0 = 1 << (target-1).bit_length()
            result = run_case(binary, args.out/case, records, store['record_bytes'], dim0, bits)
            cases.append(dict(case=case, bucket=bucket, manifest=str(manifest),
                manifest_sha256=sha(manifest), store_recorded_sha256=store['sha256'],
                full_store_rehashed=False, results=result))
    save(args.out/'COMPLETE.json', dict(status='PASS', cases=cases,
        scope='4 isolated maximum-bucket experiments, not 4 full private searches. Mean and median retain 90 real-bucket observations: 30 fixed distinct record targets x3 repetitions. These targets are not the 30 corpus-query indices used in the neural client benchmark.'))


if __name__ == '__main__':
    main()
