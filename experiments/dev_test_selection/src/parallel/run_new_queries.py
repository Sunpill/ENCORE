import argparse
import csv
import json
import os
from pathlib import Path
import signal
import subprocess
import time

from common import save, sha

HERE = Path(__file__).resolve().parent
E = Path('/encore/runs/eval_0916')
SEARCH = E / 'quality_source_1789487068/search'
PY = '/encore/base/micromamba/envs/ce_eval/bin/python'
ENC_PY = '/encore/base/micromamba/envs/encbench/bin/python'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('dataset', choices=['nq', 'hotpotqa', 'climate-fever'])
    ap.add_argument('output', type=Path)
    ap.add_argument('--cpu', type=int, default=67)
    ap.add_argument('--gpu-uuid', default='GPU-2e66e161-cfbb-9bba-06d6-f272f37dbc68')
    args = ap.parse_args()
    import numpy as np
    out = args.output
    out.mkdir(exist_ok=False, parents=True)
    dataset = args.dataset
    frozen = HERE / 'FROZEN_QUERY_SETS.json'
    queries = json.loads(frozen.read_text())[dataset]
    original = E / 'quality_campaign_1789487160' / ('fresh_' + dataset)
    started = time.time()
    save(out / 'IDENTITY.json', dict(dataset=dataset, query_manifest_sha256=sha(frozen), source_manifest_sha256=sha(HERE / 'source_manifest.json'), cpu=args.cpu, gpu_uuid=args.gpu_uuid, host_RAM_budget_bytes=8 << 30, disk_budget_bytes=2 << 30, model='fresh actual FP32 DenseOn + fixed FP32 Ettin17M', scope=queries['scope'], started=started, pid=os.getpid()))

    def run(label, command):
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=args.gpu_uuid, OMP_NUM_THREADS='1', OMP_THREAD_LIMIT='1', MKL_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', TOKENIZERS_PARALLELISM='false', HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1', LD_LIBRARY_PATH='/encore/runs/campaign_0915/codec_deps/usr/lib/x86_64-linux-gnu')
        with (out / (label + '.log')).open('w') as log:
            child = subprocess.Popen(['taskset', '-c', str(args.cpu), *map(str, command)], stdout=log, stderr=subprocess.STDOUT, env=env, start_new_session=True)
            peak = 0
            save(out / 'STATUS.json', dict(phase=label, pid=os.getpid(), child_pid=child.pid, started=time.time()))
            try:
                while child.poll() is None:
                    p = Path('/proc') / str(child.pid) / 'status'
                    if p.exists():
                        rss = next((int(v.split()[1])*1024 for v in p.read_text().splitlines() if v.startswith('VmRSS:')), 0)
                        peak = max(peak, rss)
                        if rss > (7 << 30):
                            raise RuntimeError(label + ' exceeded 7 GiB child RSS budget')
                    time.sleep(1)
            finally:
                if child.poll() is None:
                    os.killpg(child.pid, signal.SIGTERM)
                    child.wait(timeout=30)
            assert child.returncode == 0, (label, child.returncode)
        save(out / (label + '.command.json'), dict(command=list(map(str, command)), pid=child.pid, returncode=child.returncode, peak_RSS=peak, finished=time.time()))

    prepared = out / 'prepared'
    run('prepare', [ENC_PY, '-u', HERE / 'prepare_new_queries.py', dataset, frozen, prepared])
    meta = json.loads((prepared / 'prepared.done.json').read_text())
    all_configs = json.loads((prepared / 'exact_candidates.json').read_text())['configs']

    def subset(name, qids):
        target = out / name
        target.mkdir()
        save(target / 'query_ids.json', qids)
        for filename in ['query_texts.json', 'qrels.json', 'exact_top10.json']:
            data = json.loads((prepared / filename).read_text())
            save(target / filename, {q: data[q] for q in qids})
        pools = json.loads((prepared / 'pool_metrics.json').read_text())
        save(target / 'pool_metrics.json', {policy: {q: values[q] for q in qids} for policy, values in pools.items()})
        save(target / 'prepared.done.json', dict(meta, NQ=len(qids), subset=name, full_prepared_sha256=sha(prepared / 'prepared.done.json')))
        return target

    dev = subset('development', queries['development'])
    test = subset('test', queries['test'])

    def score(label, prep, configs, cache=None):
        qids = json.loads((prep / 'query_ids.json').read_text())
        reduced = [dict(c, routed={q: c['routed'][q] for q in qids}) for c in configs]
        candidates = out / (label + '_candidates.json')
        save(candidates, dict(qids=qids, configs=reduced))
        command = [PY, '-u', HERE / 'score.py', prep, candidates, out / label]
        if cache:
            command += ['--extra-cache', cache]
        run(label, command)
        run(label + '_verify', [PY, HERE / 'verify_results.py', prep, candidates, out / label])
        return json.loads((out / label / 'results.json').read_text())

    first = score('FP32_DEVELOPMENT', dev, all_configs)
    cells = [r for r in first['results'] if r['policy'] == 'strict_cap1.5']
    metrics = ['mrr_at10', 'ndcg_at10']
    best = {k: max(r['means'][k] for r in cells) for k in metrics}
    feasible = [r for r in cells if all(best[k] - r['means'][k] <= .005 + 1e-12 for k in metrics)]
    chosen = min(feasible, key=lambda r: (r['p'], r['R'])) if feasible else min(cells, key=lambda r: (max(best[k] - r['means'][k] for k in metrics), r['p'], r['R']))
    p, budget = chosen['p'], chosen['R']
    save(out / 'FP32_DEV_SELECTION.json', dict(p=p, R=budget, metrics=chosen['means'], reference=best, tolerance=.005, jointly_feasible=bool(feasible), source_results_sha256=sha(out / 'FP32_DEVELOPMENT/results.json'), policy='joint p/R; minimum p then R within 0.5 percentage points of both dev maxima; otherwise minimum maximum regret; not latency optimality'))
    ids = json.loads((prepared / 'doc_ids.json').read_text())
    assignment = np.fromfile(prepared / 'assignment_strict_cap1.5.u32', np.uint32)
    probes = np.fromfile(prepared / 'probes.u32', np.uint32).reshape(400, 512)
    qids = queries['query_ids']
    saq = []
    for bits in [1, 2]:
        codec = original / f'codecs/strict_cap1.5__saq_b{bits}'
        save(out / f'CODEC_b{bits}.json', {suffix: dict(sha256=sha(str(codec) + suffix), bytes=Path(str(codec) + suffix).stat().st_size) for suffix in ['.parameters.bin', '.packed.bin', '.codec.json']})
        name = f'strict_cap1.5__saq_b{bits}__p{p}'
        target = out / name
        run(f'SAQ{bits}_SEARCH', [SEARCH, prepared, meta['N'], 400, 'strict_cap1.5', codec, prepared / 'probes.u32', p, target])
        result = json.loads(Path(str(target) + '.search.json').read_text())
        assert result['failure_count'] == 0 and result['all_wire_IDs_checked'] == meta['N']
        routed = {q: [] for q in qids}
        previous = [float('inf')] * 400
        with Path(str(target) + '.candidates.tsv').open() as f:
            for row in csv.DictReader(f, delimiter='\t'):
                qi, di = int(row['query_row']), int(row['document_row'])
                value = float(row['cosine_estimate'])
                assert np.isfinite(value) and value <= previous[qi] + 1e-7 and assignment[di] in probes[qi, :p]
                previous[qi] = value
                routed[qids[qi]].append(ids[di])
        assert all(len(v) == len(set(v)) == 256 for v in routed.values())
        saq.append(dict(name=name, policy='strict_cap1.5', selector=f'saq_b{bits}', p=p, routed=routed))
    del ids, assignment, probes
    second = score('BIT_DEVELOPMENT', dev, saq, out / 'FP32_DEVELOPMENT/scores.sqlite')
    eligible = [r for r in second['results'] if r['R'] == budget and all(chosen['means'][k] - r['means'][k] <= .005 + 1e-12 for k in metrics)]
    bit = min(int(r['selector'].replace('saq_b', '')) for r in eligible) if eligible else 32
    decision = dict(p=p, R=budget, bit=bit, compressed_choice_feasible=bool(eligible), tolerance=.005, FP32_development_selection_sha256=sha(out / 'FP32_DEV_SELECTION.json'), bit_development_results_sha256=sha(out / 'BIT_DEVELOPMENT/results.json'), selection_scope='Sequential FP32 p/R selection followed by bit1/2 at matched p/R; no claim of full p/R/bit grid optimum', test_query_ids_sha256=sha(test / 'query_ids.json'), frozen_before_test_scoring=True, frozen_time=time.time())
    save(out / 'FROZEN_DECISION.json', decision)
    test_configs = [r for r in all_configs if r['policy'] == 'strict_cap1.5' and r['p'] in {p, 512}] + saq
    last = score('TEST', test, test_configs)
    selected = next(r for r in last['results'] if r['p'] == p and r['R'] == budget and r['selector'] == ('exact_fp32' if bit == 32 else f'saq_b{bit}'))
    reference = next(r for r in last['results'] if r['p'] == 512 and r['R'] == 256 and r['selector'] == 'exact_fp32')
    size = sum(p.stat().st_size for p in out.rglob('*') if p.is_file() and not p.is_symlink())
    assert size < (2 << 30), size
    save(out / 'COMPLETE.json', dict(status='PASS', dataset=dataset, decision=decision, test_NQ=200, selected_test_metrics=selected['means'], reference_FP32_p512_R256=reference['means'], test_verified_sha256=sha(out / 'TEST/VERIFIED.json'), output_bytes=size, finished=time.time(), scope=queries['scope']))


if __name__ == '__main__':
    main()
