#!/usr/bin/env python3
"""Finite CPU component replay for the selected full-corpus SAQ settings.

No PIR is executed. A separate preparation process materializes only three
query-response fixtures per case from existing read-only stores. A fresh process
then performs actual CPU query encoding, routing, SAQ selection, and CPU CE.
Only --out is written; all outputs are exclusive-create. No model downloads.
"""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import resource
import signal
import statistics
import subprocess
import sys
import threading
import time
import traceback
from memory_monitor import ProcessTreeMemory


BASE = Path('/encore/base')
EVAL = BASE / 'runs/eval_0916'
OLD_COST = BASE / 'runs/campaign_0915/native_colbertv2_20260915_221131/courier_fresh_run_1789483235'
ENC_REV = 'cb9947ebccb33862d24e3c7ca2edb25e51acd887'
CE_REV = '9e4aa35321a6dd1a43ca313f500c4b4f7cfb5cc6'
ENC_SNAPSHOT = BASE / 'hf_cache/hub/models--lightonai--DenseOn/snapshots' / ENC_REV
CE_SNAPSHOT = BASE / 'hf_cache/hub/models--cross-encoder--ettin-reranker-17m-v1/snapshots' / CE_REV
CASES = {'nq_b2_p64_r32': ('nq', 2, 64), 'nq_b2_p128_r32': ('nq', 2, 128)}
QUERY_INDICES = [0, 200, 399]
SCORER_LIBRARY_DIR = BASE / 'runs/campaign_0915/codec_deps/usr/lib/x86_64-linux-gnu'
RUN_ARGS = None
OWN_OUTPUT = False


def read(path):
    return json.loads(Path(path).read_text())


def save(path, value):
    with Path(path).open('x') as f:
        json.dump(value, f, indent=2, allow_nan=False)
        f.write('\n')


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(8 << 20), b''):
            h.update(block)
    return h.hexdigest()


def configure(cores):
    os.environ.update(CUDA_VISIBLE_DEVICES='', HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1',
                      TOKENIZERS_PARALLELISM='false', OMP_NUM_THREADS='4',
                      OPENBLAS_NUM_THREADS='4', MKL_NUM_THREADS='4', NUMEXPR_NUM_THREADS='4')
    chosen = set(map(int, cores.split(',')))
    assert len(chosen) == 4 and chosen <= os.sched_getaffinity(0), 'Need four currently allowed CPU cores'
    os.sched_setaffinity(0, chosen)


def scorer_environment():
    # Keep the SAQ native loader path out of the ce_eval Python/model runtime.
    assert (SCORER_LIBRARY_DIR / 'libglog.so.1').is_file(), 'Missing SAQ native library directory'
    environment = dict(os.environ)
    prior = environment.get('LD_LIBRARY_PATH', '')
    environment['LD_LIBRARY_PATH'] = str(SCORER_LIBRARY_DIR) + (':' + prior if prior else '')
    return environment


def scorer_preflight(path):
    result = subprocess.run([str(path)], env=scorer_environment(), capture_output=True,
                            text=True, timeout=30)
    # No arguments: this scorer reaches main(), prints its interface, exits 2.
    # Missing shared libraries exit 127 before main().
    output = result.stdout + result.stderr
    assert result.returncode == 2 and 'RETURNED_CLUSTERS REQUESTED_CELLS' in output, (
        'SAQ executable preflight failed', result.returncode, output[-4000:])
    return dict(status='PASS', exit_code=result.returncode, native_library_directory=str(SCORER_LIBRARY_DIR),
                libglog_realpath=str((SCORER_LIBRARY_DIR / 'libglog.so.1').resolve()))


def load_encoder():
    import torch
    from sentence_transformers import SentenceTransformer
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    torch.manual_seed(20260916)
    torch.set_float32_matmul_precision('highest')
    assert (ENC_SNAPSHOT / 'model.safetensors').is_file()
    started = time.perf_counter()
    model = SentenceTransformer(str(ENC_SNAPSHOT), device='cpu', trust_remote_code=False)
    model.float().eval()
    assert {p.dtype for p in model.parameters()} == {torch.float32}
    assert model.max_seq_length == 512 and model.prompts['query'] == 'query: '
    return model, dict(snapshot=str(ENC_SNAPSHOT), revision=ENC_REV,
                      checkpoint_sha256=sha(ENC_SNAPSHOT / 'model.safetensors'),
                      model_load_and_hash_s=time.perf_counter() - started,
                      device='cpu', dtype='float32', prompt_name='query',
                      max_seq_length=512, normalize_embeddings=True, batch_size=1)


def encode(model, text):
    import numpy as np
    import torch
    with torch.inference_mode():
        q = model.encode([text], prompt_name='query', batch_size=1, convert_to_numpy=True,
                         normalize_embeddings=True, show_progress_bar=False)[0]
    assert q.shape == (768,) and q.dtype == np.float32 and np.isfinite(q).all()
    assert abs(float(np.linalg.norm(q)) - 1.) < 1e-5
    return q


def study_inputs(args, case):
    import numpy as np
    ds, bits, probes = CASES[case]
    study = args.study_root / ('fresh_' + ds)
    prepared = study / 'sweep_prepared'
    meta = read(prepared / 'prepared.done.json')
    complete = read(study / 'COMPLETE.json')
    selection = read(study / 'SELECTION.json')
    assert complete['status'] == 'PASS' and complete['precision'] == 'fresh_fp32'
    assert probes in [64, 128] and meta['NQ'] == 400 and meta['L'] == 4096 and meta['D'] == 768
    assert meta['N'] == meta['full_N'] and meta['probe_stride'] == 512
    public_hashes = {}
    names = ['query_ids.json', 'query_texts.json', 'centroids.npy', 'pca.npz', 'queries.npy',
             'queries_pca.f32', 'centroids_pca.f32', 'probes.u32']
    for name in names:
        actual = sha(prepared / name)
        assert actual == meta['artifacts'][name]['sha256'], name
        public_hashes[name] = actual
    centers = np.load(prepared / 'centroids.npy').astype(np.float32)
    centers /= np.linalg.norm(centers, axis=1, keepdims=True)
    queries = np.load(prepared / 'queries.npy')
    qpca = np.fromfile(prepared / 'queries_pca.f32', dtype='<f4').reshape(400, 768)
    # Same q @ basis transform as the archived prepare_fp32.py. PCA mean is
    # used to form the covariance, not subtracted during online projection.
    with np.load(prepared / 'pca.npz') as pca:
        basis = np.asarray(pca['basis'], np.float32).copy()
    assert basis.shape == (768, 768)
    error = float(np.max(np.abs(queries @ basis - qpca)))
    assert error < 2e-5, ('Cannot reproduce frozen uncentered PCA query transform', error)
    prefix = study / 'codecs' / f'strict_cap1.5__saq_b{bits}'
    codec = read(str(prefix) + '.codec.json')
    assert codec['N'] == meta['N'] and codec['D'] == 768 and codec['L'] == 4096
    assert codec['packed_roundtrip_mismatches'] == 0 and codec['serialized_all_bytes_equal']
    return dict(dataset=ds, bits=bits, p=probes, study=study, prepared=prepared, meta=meta,
                centers=centers, queries=queries, qpca=qpca, basis=basis,
                codec=codec, prefix=prefix, public_hashes=public_hashes,
                pca_transform=dict(key='basis', transpose=False, mean_subtraction=False,
                                   full_400_query_max_abs_error=error),
                qids=read(prepared / 'query_ids.json'), texts=read(prepared / 'query_texts.json'))


def route(centers, q, p):
    import numpy as np
    return np.lexsort((np.arange(4096), -(centers @ q)))[:p].astype('<u4')


def scorer_command(args, info, qpath, payload, cellpath, output):
    return [str(args.scorer), str(info['prefix']) + '.parameters.bin',
            str(info['prepared'] / 'centroids_pca.f32'), str(qpath), str(payload), str(cellpath),
            str(math.ceil(1.5 * info['meta']['N'] / 4096)),
            str(info['codec']['packed_record_bytes_with_ID']), str(info['meta']['N']), '32', str(output)]


def run_scorer(command, monitor=None):
    start = time.perf_counter()
    child = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                             env=scorer_environment())
    if monitor:
        monitor.child_pid = child.pid
    try:
        stdout, _ = child.communicate(timeout=180)
    except subprocess.TimeoutExpired:
        child.kill()
        child.communicate()
        raise
    finally:
        if monitor:
            monitor.child_pid = None
    assert child.returncode == 0, ('SAQ scorer failed', child.returncode, stdout[-4000:])
    return time.perf_counter() - start


def reference_candidates(info):
    path = Path('/encore/runs/efficient_followup_0917/quality/nq') / f'strict_cap1.5__saq_b{info["bits"]}__p{info["p"]}.candidates.tsv'
    result = {qi: [] for qi in QUERY_INDICES}
    with path.open() as f:
        assert next(f).strip() == 'query_row\tdocument_row\tcosine_estimate'
        for line in f:
            qi, pid, score = line.split()
            if int(qi) in result:
                result[int(qi)].append((int(pid), float(score)))
    assert all(len(v) == 256 for v in result.values())
    return {q: v[:32] for q, v in result.items()}, dict(path=str(path), sha256=sha(path))


def prepare_case(args):
    global OWN_OUTPUT
    import numpy as np
    out = args.out
    info = study_inputs(args, args.case)
    prepared = info['prepared']
    n = info['meta']['N']
    cap = math.ceil(1.5 * n / 4096)
    wire = info['codec']['packed_record_bytes_with_ID']
    response_bytes = info['p'] * (4 + cap * wire)
    assert response_bytes * 3 <= args.max_scratch_mib * (1 << 20), 'Finite scratch budget exceeded'
    out.mkdir(parents=True, exist_ok=False)
    OWN_OUTPUT = True
    membership_hashes = {}
    for name in ['member_order_strict_cap1.5.npy', 'member_boundaries_strict_cap1.5.npy']:
        membership_hashes[name] = sha(prepared / name)
        assert membership_hashes[name] == info['meta']['artifacts'][name]['sha256'], name
    order = np.load(prepared / 'member_order_strict_cap1.5.npy', mmap_mode='r')
    bounds = np.load(prepared / 'member_boundaries_strict_cap1.5.npy', mmap_mode='r')
    assert len(order) == n and len(bounds) == 4097 and bounds[-1] == n and np.diff(bounds).max() <= cap
    packed_path = Path(str(info['prefix']) + '.packed.bin')
    assert packed_path.stat().st_size == n * wire
    packed = np.memmap(packed_path, mode='r', dtype='u1', shape=(n, wire))
    # Text mapping is reused only after its full-corpus document ordering is bound
    # to the current prepared study. Only the required 256 records are read.
    text_manifest_path = args.text_root / (info['dataset'] + '_b1_export') / 'EXPORT_COMPLETE.json'
    text_manifest = read(text_manifest_path)
    assert text_manifest['documents'] == n and text_manifest['dataset'] == info['dataset']
    assert text_manifest['doc_ids_sha256'] == info['meta']['artifacts']['doc_ids.json']['sha256']
    store = text_manifest['stores']['text']
    assert store['record_bytes'] == 2048 and Path(store['path']).stat().st_size == n * 2048
    encoder, encmeta = load_encoder()
    refs, refmeta = reference_candidates(info)
    original_probes = np.fromfile(prepared / 'probes.u32', dtype='<u4').reshape(400, 512)
    rows = []
    for qi in QUERY_INDICES:
        qid = info['qids'][qi]
        q = encode(encoder, info['texts'][qid])
        cells = route(info['centers'], q, info['p'])
        projected = np.asarray(q @ info['basis'], '<f4')
        q.tofile(out / f'q{qi}.encoded.f32')
        projected.tofile(out / f'q{qi}.projected.f32')
        cells.tofile(out / f'q{qi}.cells.u32')
        payload = out / f'q{qi}.clusters.bin'
        with payload.open('xb') as target:
            for cell in cells:
                ids = order[int(bounds[cell]):int(bounds[cell + 1])]
                block = np.asarray(packed[ids])
                assert np.array_equal(block[:, :4].copy().view('<u4').reshape(-1), ids)
                target.write(int(len(ids)).to_bytes(4, 'little'))
                target.write(block.tobytes())
                target.write(bytes((cap - len(ids)) * wire))
        assert payload.stat().st_size == response_bytes
        output = out / f'q{qi}.prepared_ranking.json'
        command = scorer_command(args, info, out / f'q{qi}.projected.f32', payload,
                                 out / f'q{qi}.cells.u32', output)
        run_scorer(command)
        ranking = read(output)
        ids = ranking['candidate_ids']
        assert ranking['status'] == 'PASS' and len(ids) == len(set(ids)) == 32
        text_payload = out / f'q{qi}.texts.bin'
        with Path(store['path']).open('rb') as source, text_payload.open('xb') as target:
            for pid in ids:
                source.seek(pid * 2048)
                record = source.read(2048)
                assert len(record) == 2048
                record.rstrip(b'\0').decode('utf-8', errors='strict')
                target.write(record)
        original_ids = [pair[0] for pair in refs[qi]]
        rows.append(dict(query_index=qi, qid=qid, query_text=info['texts'][qid],
                         encoded_sha256=sha(out / f'q{qi}.encoded.f32'),
                         projected_sha256=sha(out / f'q{qi}.projected.f32'),
                         cells_sha256=sha(out / f'q{qi}.cells.u32'),
                         clusters_sha256=sha(payload), cluster_payload_B=response_bytes,
                         texts_sha256=sha(text_payload), text_payload_B=32 * 2048,
                         candidate_ids=ids, cpu_vs_frozen_gpu=dict(
                             query_max_abs_error=float(np.max(np.abs(q - info['queries'][qi]))),
                             probe_set_overlap=len(set(cells.tolist()) & set(original_probes[qi, :info['p']].tolist())),
                             probe_count=info['p'], candidate_overlap=len(set(ids) & set(original_ids)),
                             candidate_count=32, candidate_sequence_exact=(ids == original_ids))))
    save(out / 'INPUTS.json', dict(case=args.case, dataset=info['dataset'], bits=info['bits'], p=info['p'],
         R=32, N=n, query_indices=QUERY_INDICES, rows=rows, encoder=encmeta,
         scorer=dict(path=str(args.scorer), sha256=sha(args.scorer)),
         public_artifact_sha256=info['public_hashes'], pca_transform=info['pca_transform'],
         membership_sha256=membership_hashes, codec_sha256=sha(str(info['prefix']) + '.codec.json'),
         parameters_sha256=sha(str(info['prefix']) + '.parameters.bin'),
         packed_source=dict(path=str(packed_path), bytes=packed_path.stat().st_size,
             mtime_ns=packed_path.stat().st_mtime_ns, full_hash_recomputed=False,
             scope='Read only selected cluster members; selected IDs and byte hashes checked. No new full packed-file audit.'),
         text_source=dict(manifest=str(text_manifest_path), manifest_sha256=sha(text_manifest_path),
                          source_recorded_sha256=store['sha256'], full_hash_recomputed=False,
                          scope='Selected row reads from previously exported fixed text store, row mapping hash bound to current study.'),
         frozen_reference=refmeta, script_sha256=sha(__file__),
         scope='CPU-produced query responses prepared by a data-holding harness; no cryptographic retrieval. Preparation is excluded from measured client process.'))


class RSSMonitor:
    """Sample parent + one scorer child; sum is a descriptive RSS upper count.

    Shared pages can be counted twice and a 10ms sample can miss brief peaks.
    This is not PSS and is not the entire deployed cryptographic client.
    """
    def __init__(self):
        self.child_pid = None
        self.maximum_kib = 0
        self.stop_event = threading.Event()
        self.thread = threading.Thread(target=self.loop, daemon=True)

    @staticmethod
    def rss(pid):
        try:
            for line in Path(f'/proc/{pid}/status').read_text().splitlines():
                if line.startswith('VmRSS:'):
                    return int(line.split()[1])
        except (FileNotFoundError, ProcessLookupError):
            pass
        return 0

    def loop(self):
        while not self.stop_event.is_set():
            child = self.child_pid
            total = self.rss(os.getpid()) + (self.rss(child) if child else 0)
            self.maximum_kib = max(self.maximum_kib, total)
            self.stop_event.wait(.01)

    def __enter__(self):
        self.thread.start()
        return self

    def __exit__(self, *unused):
        self.stop_event.set()
        self.thread.join()


def measure_case(args):
    global OWN_OUTPUT
    import numpy as np
    import torch
    import sentence_transformers
    from sentence_transformers import CrossEncoder
    out = args.out
    inputs = read(out / 'INPUTS.json')
    assert inputs['script_sha256'] == sha(__file__) and inputs['case'] == args.case
    assert inputs['scorer']['sha256'] == sha(args.scorer)
    assert not (out / 'RESULTS.json').exists()
    OWN_OUTPUT = True
    with RSSMonitor() as monitor, ProcessTreeMemory() as pss_monitor:
        info = study_inputs(args, args.case)
        assert info['public_hashes'] == inputs['public_artifact_sha256']
        encoder, encoder_metadata = load_encoder()
        assert encoder_metadata['checkpoint_sha256'] == inputs['encoder']['checkpoint_sha256']
        ce_files = {str(p.relative_to(CE_SNAPSHOT)): sha(p) for p in sorted(CE_SNAPSHOT.rglob('*')) if p.is_file()}
        identity = read(info['study'] / 'A1/model_metadata.json')['model_identity']
        assert identity['revision'] == CE_REV and identity['model_files_sha256'] == ce_files
        started = time.perf_counter()
        ce = CrossEncoder(str(CE_SNAPSHOT), device='cpu', max_length=7999)
        ce_load_s = time.perf_counter() - started
        assert ce.max_length == ce.tokenizer.model_max_length == identity['max_length'] == 7999
        assert str(next(ce.model.parameters()).dtype) == 'torch.float32'
        # Only compact response fixtures are retained in this fresh process.
        for row in inputs['rows']:
            qi = row['query_index']
            for suffix, expected in [('encoded.f32', 'encoded_sha256'), ('projected.f32', 'projected_sha256'),
                                     ('cells.u32', 'cells_sha256'), ('clusters.bin', 'clusters_sha256'),
                                     ('texts.bin', 'texts_sha256')]:
                assert sha(out / f'q{qi}.{suffix}') == row[expected]
        sys.path.insert(0, '/encore/runs/pir_completion_0916/source')
        from run_inspire_nq_batch import build_directory
        public_dirs = [build_directory(4096, 384), build_directory(records=info['meta']['N'], buckets=384)]
        observations, first_hashes = [], {}
        for repetition in range(-1, args.repetitions):
            # One full warmup query per case, then three fixed queries per repeat.
            rows = inputs['rows'][:1] if repetition == -1 else inputs['rows']
            for row in rows:
                qi = row['query_index']
                raw_text = (out / f'q{qi}.texts.bin').read_bytes()
                started = time.perf_counter()
                q = encode(encoder, row['query_text'])
                encoded = time.perf_counter()
                cells = route(info['centers'], q, info['p'])
                routed = time.perf_counter()
                projected = np.asarray(q @ info['basis'], '<f4')
                rotated = time.perf_counter()
                # Fixtures were built from these actual CPU outputs; never fall
                # back to cached GPU vectors when correspondence does not hold.
                assert hashlib.sha256(q.astype('<f4').tobytes()).hexdigest() == row['encoded_sha256']
                assert hashlib.sha256(cells.tobytes()).hexdigest() == row['cells_sha256']
                assert hashlib.sha256(projected.tobytes()).hexdigest() == row['projected_sha256']
                label = f'q{qi}.rep{repetition}'
                qpath = out / (label + '.query.f32')
                projected.tofile(qpath)
                ranking_path = out / (label + '.SAQ.json')
                command = scorer_command(args, info, qpath, out / f'q{qi}.clusters.bin',
                                         out / f'q{qi}.cells.u32', ranking_path)
                scorer_s = run_scorer(command, monitor)
                ranking = read(ranking_path)
                assert ranking['status'] == 'PASS' and ranking['candidate_ids'] == row['candidate_ids']
                ce_started = time.perf_counter()
                texts = [raw_text[j * 2048:(j + 1) * 2048].rstrip(b'\0').decode('utf-8', errors='strict') for j in range(32)]
                pairs = [(row['query_text'], text) for text in texts]
                decoded = time.perf_counter()
                scores = np.asarray(ce.predict(pairs, batch_size=32, show_progress_bar=False), np.float32).reshape(-1)
                predicted = time.perf_counter()
                assert len(scores) == 32 and np.isfinite(scores).all()
                ids = row['candidate_ids']
                top = sorted(range(32), key=lambda j: (-float(scores[j]), ids[j]))[:10]
                ranked = time.perf_counter()
                score_hash = hashlib.sha256(scores.astype('<f4').tobytes()).hexdigest()
                if qi in first_hashes:
                    assert score_hash == first_hashes[qi], 'CPU repeated CE scores differ'
                else:
                    first_hashes[qi] = score_hash
                observation = dict(query_index=qi, qid=row['qid'], repetition=repetition,
                    query_encode_s=encoded-started, route_s=routed-encoded, query_rotation_s=rotated-routed,
                    saq_process_wall_s=scorer_s, saq_internal_load_score_select_s=ranking['score_and_load_s'],
                    text_decode_pairs_s=decoded-ce_started, ce_predict_s=predicted-decoded,
                    final_ranking_s=ranked-predicted, ce_total_s=ranked-ce_started,
                    component_sum_s=(rotated-started)+scorer_s+(ranked-ce_started),
                    pool_size=ranking['pool_size'], candidate_ids_sha256=hashlib.sha256(np.asarray(ids, '<u4').tobytes()).hexdigest(),
                    scores_sha256=score_hash, top10=[ids[j] for j in top], top10_scores=[float(scores[j]) for j in top],
                    python_peak_RSS_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                    scorer_child_peak_RSS_KiB=resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss)
                save(out / (label + '.OBSERVATION.json'), observation)
                if repetition >= 0:
                    observations.append(observation)
                print(json.dumps(dict(case=args.case, **observation)), flush=True)
        fields = ['query_encode_s', 'route_s', 'query_rotation_s', 'saq_process_wall_s',
                  'saq_internal_load_score_select_s', 'ce_predict_s', 'ce_total_s', 'component_sum_s']
        summaries = {field: dict(mean=statistics.mean(x[field] for x in observations), median=statistics.median(x[field] for x in observations),
                                minimum=min(x[field] for x in observations), maximum=max(x[field] for x in observations))
                     for field in fields}
        report = dict(status='PASS', case=args.case, dataset=info['dataset'], bits=info['bits'], p=info['p'], R=32,
            N=info['meta']['N'], query_indices=QUERY_INDICES, repetitions=args.repetitions,
            observations=observations, summaries_seconds=summaries,
            inputs_sha256=sha(out / 'INPUTS.json'), script_sha256=sha(__file__),
            encoder=encoder_metadata, ce=dict(snapshot=str(CE_SNAPSHOT), revision=CE_REV, max_length=7999,
                    dtype='float32', batch_size=32, model_files_sha256=ce_files, load_s=ce_load_s),
            environment=dict(host=platform.node(), python=platform.python_version(), torch=torch.__version__,
                sentence_transformers=sentence_transformers.__version__, cpu_affinity=sorted(os.sched_getaffinity(0)),
                torch_threads=torch.get_num_threads(), interop_threads=torch.get_num_interop_threads(),
                cpu_model=next(line.split(':', 1)[1].strip() for line in Path('/proc/cpuinfo').read_text().splitlines() if line.startswith('model name'))),
            cpu_vs_frozen_gpu=[dict(query_index=row['query_index'], **row['cpu_vs_frozen_gpu']) for row in inputs['rows']],
            python_peak_RSS_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
            scorer_child_peak_RSS_KiB=resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss,
            sampled_python_plus_scorer_RSS_KiB=monitor.maximum_kib,
            client_tree_memory=pss_monitor.report(),
            public_directory_payload_bytes=sum(a.nbytes for directory in public_dirs for a in directory),
            memory_scope='Public PBC directories are resident. Crypto/network/LLM still excluded. Fresh measurement process per case, including model/public state and setup/validation high-water. Python and scorer peaks are individual, not additive concurrent peaks. 10ms sampled concurrent RSS sum double-counts shared pages and can miss brief peaks. Excludes crypto/PIR query state, networking and LLM; not whole-client RSS.',
            timing_scope='Warm CPU components on a shared server, three fixed queries and three repetitions by default. Actual CPU query encoding feeds cosine routing and full PCA rotation, then official SAQ on harness-materialized cluster responses, then 17M CPU CE on matching 2048-byte text responses. Scorer process wall includes launch, public parameter and payload file load; internal time includes scorer load/scan/selection. Component sum excludes fixture retrieval, crypto, network, model setup, hashes and validation. It is not continuous end-to-end private retrieval latency.',
            evidence_scope='Response fixtures are selected from existing archived stores by a trusted preparation harness. No new PIR or full-source hash audit. CPU-vs-GPU differences reported rather than silently replacing CPU vectors. Three fixed queries are a descriptive sample, not population latency statistics.',
            completed=time.time())
    save(out / 'RESULTS.json', report)


def orchestrate(args):
    global OWN_OUTPUT
    args.out.mkdir(parents=True, exist_ok=False)
    OWN_OUTPUT = True
    os.nice(10)
    assert args.scorer.is_file()
    loader_check = scorer_preflight(args.scorer)
    save(args.out / 'PLAN.json', dict(cases=args.cases, query_indices=QUERY_INDICES, repetitions=args.repetitions,
         cores=args.cores, study_root=str(args.study_root), text_root=str(args.text_root),
         scorer=str(args.scorer), scorer_sha256=sha(args.scorer), script_sha256=sha(__file__),
         argv=sys.argv, scorer_preflight=loader_check, max_scratch_mib_per_case=args.max_scratch_mib,
         limitations='CPU component replay with isolated response preparation, not PIR or whole-client benchmark. No GPUs, downloads, original artifact edits or full corpus copies.'))
    completed = []
    for case in args.cases:
        memory = dict(line.split(':', 1) for line in Path('/proc/meminfo').read_text().splitlines())
        assert int(memory['MemAvailable'].split()[0]) > 128 * (1 << 20), 'Shared host memory reserve'
        assert os.statvfs(args.out).f_bavail * os.statvfs(args.out).f_frsize > 60 * (1 << 30), 'Shared disk reserve'
        out = args.out / case
        common = [sys.executable, '-u', str(Path(__file__).resolve()), '--out', str(out), '--case', case,
                  '--study-root', str(args.study_root), '--text-root', str(args.text_root),
                  '--scorer', str(args.scorer), '--cores', args.cores, '--repetitions', str(args.repetitions),
                  '--max-scratch-mib', str(args.max_scratch_mib), '--query-indices', args.query_indices]
        for stage in ['prepare', 'measure']:
            with (args.out / f'{case}.{stage}.log').open('x') as log:
                child = subprocess.Popen(common + ['--stage', stage], stdout=log, stderr=subprocess.STDOUT,start_new_session=True)
                try:
                    code = child.wait(timeout=1800)
                except subprocess.TimeoutExpired:
                    os.killpg(child.pid,signal.SIGKILL)
                    child.wait()
                    raise RuntimeError(f'{case}/{stage} exceeded 30-minute finite timeout')
            assert code == 0, f'{case}/{stage} failed; see local output log'
        result = read(out / 'RESULTS.json')
        assert result['status'] == 'PASS' and len(result['observations']) == 3 * args.repetitions
        completed.append(dict(case=case, results_sha256=sha(out / 'RESULTS.json')))
        # Only generated bulky cluster-response fixtures inside this case are
        # removed. Their hashes and all small inputs/rankings/results persist.
        for qi in QUERY_INDICES:
            payload = (out / f'q{qi}.clusters.bin').resolve()
            assert payload.parent == out.resolve() and payload.is_file()
            payload.unlink()
    save(args.out / 'COMPLETE.json', dict(status='PASS', completed=completed, finished=time.time()))


def main():
    global RUN_ARGS, QUERY_INDICES
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--query-indices', default='0,200,399')
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--study-root', type=Path, default=EVAL / 'quality_campaign_1789487160')
    ap.add_argument('--text-root', type=Path, default=OLD_COST)
    ap.add_argument('--scorer', type=Path, default=EVAL / 'selected_cost_run_1789488494/score_returned_saq')
    ap.add_argument('--cores', required=True, help='Four currently allowed CPU IDs, comma separated')
    ap.add_argument('--cases', nargs='+', choices=CASES, default=list(CASES))
    ap.add_argument('--repetitions', type=int, default=3)
    ap.add_argument('--max-scratch-mib', type=int, default=1024)
    ap.add_argument('--stage', choices=['run', 'prepare', 'measure'], default='run')
    ap.add_argument('--case', choices=CASES)
    args = ap.parse_args()
    RUN_ARGS = args
    QUERY_INDICES = list(map(int, args.query_indices.split(',')))
    assert len(QUERY_INDICES) == 3 and len(set(QUERY_INDICES)) == 3 and all(0 <= q < 400 for q in QUERY_INDICES)
    assert 1 <= args.repetitions <= 3 and 64 <= args.max_scratch_mib <= 1536
    args.out = args.out.resolve()
    configure(args.cores)
    if args.stage == 'run':
        orchestrate(args)
    else:
        assert args.case is not None
        (prepare_case if args.stage == 'prepare' else measure_case)(args)


if __name__ == '__main__':
    try:
        main()
    except (Exception, KeyboardInterrupt) as exc:
        # Reporting must never mask the original traceback or failure exit.
        if RUN_ARGS is not None and OWN_OUTPUT:
            try:
                destination = RUN_ARGS.out / 'FAILED.json'
                if destination.exists():
                    destination = RUN_ARGS.out / f'FAILED_{time.time_ns()}.json'
                save(destination, dict(status='FAIL', stage=RUN_ARGS.stage, case=RUN_ARGS.case,
                     exception_type=type(exc).__name__, reason=str(exc), traceback=traceback.format_exc(),
                     argv=sys.argv, time=time.time(), script_sha256=sha(__file__)))
            except Exception as reporting_error:
                print(f'Failure-report write also failed: {reporting_error}', file=sys.stderr)
        raise
