import argparse
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

from common import read, save, sha


SOURCE = Path(__file__).resolve().parent
CORPORA = Path('/encore/base/encbench/data')
ACTIVE = None


def identity(pid):
    raw = Path(f'/proc/{pid}/stat').read_text()
    fields = raw[raw.rfind(')') + 2:].split()
    return dict(pid=pid, start_ticks=int(fields[19]), boot_id=Path('/proc/sys/kernel/random/boot_id').read_text().strip(), pgid=os.getpgid(pid))


def stop_owned(process, owner):
    if process.poll() is not None:
        return
    assert identity(process.pid) == owner and owner['pgid'] == process.pid
    os.killpg(process.pid, signal.SIGTERM)
    try:
        process.wait(timeout=10)
    except subprocess.TimeoutExpired:
        assert identity(process.pid) == owner
        os.killpg(process.pid, signal.SIGKILL)
        process.wait()


def run(command, label, out, environment, timeout):
    global ACTIVE
    started = time.time()
    with (out / f'{label}.log').open('w') as log:
        process = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT,
            env=environment, stdin=subprocess.DEVNULL, start_new_session=True)
        owner = identity(process.pid)
        ACTIVE = (process, owner, label)
        entry = dict(command=command, started=started, owner=owner)
        save(out / f'{label}.RUNNING.json', entry)
        try:
            while process.poll() is None and time.time() - started < timeout:
                time.sleep(1)
        finally:
            stop_owned(process, owner)
            ACTIVE = None
        entry.update(finished=time.time(), exit_code=process.returncode)
        save(out / f'{label}.EXIT.json', entry)
        if process.returncode != 0:
            save(out / 'FAILURE.json', dict(stage=label, entry=entry, at=time.time()))
            raise RuntimeError(f'{label} failed; see preserved log')


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--run-root', type=Path, required=True)
    p.add_argument('--input-plan', type=Path, required=True)
    p.add_argument('--native-quality-root', type=Path, required=True)
    p.add_argument('--binary', type=Path, required=True)
    p.add_argument('--binary-sha256', required=True)
    p.add_argument('--pir-source', type=Path, required=True)
    p.add_argument('--source-manifest', type=Path, required=True)
    p.add_argument('--cores', default='24,25,26,27')
    p.add_argument('--datasets', nargs='+', choices=['nq', 'hotpotqa'], default=['nq', 'hotpotqa'])
    args = p.parse_args()
    out = args.run_root.resolve(); out.mkdir(parents=True, exist_ok=False)
    def interrupted(signum, frame):
        active = ACTIVE
        if active:
            process, owner, label = active
            stop_owned(process, owner)
        save(out / 'INTERRUPTED.json', dict(signal=signum, at=time.time(),
            child_owner=active[1] if active else None, stage=active[2] if active else None,
            scope='Only the recorded PID/start-time/boot-ID process group was stopped. All output artifacts preserved.'))
        raise SystemExit(128 + signum)
    signal.signal(signal.SIGTERM, interrupted)
    signal.signal(signal.SIGINT, interrupted)
    source_hashes = read(args.source_manifest)['files']
    for name, expected in source_hashes.items():
        assert sha(SOURCE / name) == expected, name
    assert sha(args.binary) == args.binary_sha256
    assert len(set(map(int, args.cores.split(',')))) == 4
    inputs = read(args.input_plan)
    plan = dict(datasets=args.datasets, bits=[1, 2], p=64, R=256, query_indices=[0, 200, 399], text_bytes=2048,
        privacy_mode='fresh_secret_per_physical_request', source_manifest_sha256=sha(args.source_manifest),
        input_plan_sha256=sha(args.input_plan), owner=identity(os.getpid()), corpus_bindings={})
    for dataset in args.datasets:
        native_path = args.native_quality_root / dataset / 'index/INPUTS.json'
        native = read(native_path)
        declared = inputs['protocol_aligned'][dataset]
        assert not native['sample_only'] and native['documents'] == native['corpus_stats']['n_docs'] == declared['N']
        assert native['query_sha256']['query_ids.json'] == declared['query_id_source']['sha256']
        plan['corpus_bindings'][dataset] = dict(native_INPUTS_sha256=sha(native_path),
            documents=native['documents'], corpus_sha256=native['docs_ordered_sha256'],
            query_ids_sha256=declared['query_id_source']['sha256'])
    save(out / 'PLAN.json', plan)
    environment = dict(os.environ)
    environment.update(CUDA_VISIBLE_DEVICES='', OMP_NUM_THREADS='4', OPENBLAS_NUM_THREADS='4', MKL_NUM_THREADS='4',
        NUMEXPR_NUM_THREADS='4', TOKENIZERS_PARALLELISM='false', HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1')
    prefix = ['taskset', '-c', args.cores, sys.executable, '-u']
    scorer = out / 'score_returned_saq'
    run(prefix + [str(SOURCE / 'build_scorer.py'), '--out', str(scorer)], 'build_scorer', out, environment, 600)
    scorer_sha = sha(scorer)
    completed = []
    for dataset in args.datasets:
        text_manifest = None
        for bits in [1, 2]:
            tag = f'{dataset}_b{bits}'
            export = out / f'{tag}_export'
            command = prefix + [str(SOURCE / 'export_courier_stores.py'), '--input-plan', str(args.input_plan),
                '--dataset', dataset, '--nbits', str(bits), '--corpus', str(CORPORA / dataset / 'docs_ordered.jsonl'),
                '--corpus-sha256', plan['corpus_bindings'][dataset]['corpus_sha256'], '--out', str(export)]
            if text_manifest:
                command += ['--reuse-text-manifest', str(text_manifest)]
            save(out / 'STATUS.json', dict(phase='export', current=tag, completed=completed, at=time.time()))
            run(command, tag + '_export', out, environment, 7200)
            text_manifest = export / 'EXPORT_COMPLETE.json'
            replay = out / f'{tag}_replay'
            command = prefix + [str(SOURCE / 'replay_courier_fresh.py'), '--manifest', str(text_manifest),
                '--out', str(replay), '--binary', str(args.binary), '--binary-sha256', args.binary_sha256,
                '--scorer', str(scorer), '--scorer-sha256', scorer_sha, '--pir-source', str(args.pir_source), '--cores', args.cores]
            save(out / 'STATUS.json', dict(phase='fresh_pir_and_cpu_ce', current=tag, completed=completed, at=time.time()))
            run(command, tag + '_replay', out, environment, 14400)
            complete = read(replay / 'COMPLETE.json')
            assert complete['status'] == 'PASS' and complete['queries'] == 3
            assert sha(replay / 'RESULTS.json') == complete['results_sha256']
            verification = out / f'{tag}_AUDIT.json'
            run(prefix + [str(SOURCE / 'verify_courier_replay.py'), '--manifest', str(text_manifest),
                '--replay', str(replay), '--pir-source', str(args.pir_source), '--out', str(verification)],
                tag + '_audit', out, environment, 1800)
            assert read(verification)['status'] == 'PASS'
            completed.append(dict(dataset=dataset, bits=bits, complete_sha256=sha(replay / 'COMPLETE.json'),
                audit_sha256=sha(verification)))
    for name, expected in source_hashes.items():
        assert sha(SOURCE / name) == expected
    save(out / 'COMPLETE.json', dict(status='PASS', cells=completed, at=time.time(),
        scope='Four finite full-corpus two-PIR mechanics/cost cells (NQ/Hotpot x SAQ1/2bit), three queries each, new fresh-key accounting and CPU CE. No automatic recurring work or manuscript modification.'))
    save(out / 'STATUS.json', dict(phase='complete', completed=completed, at=time.time()))


if __name__ == '__main__':
    main()
