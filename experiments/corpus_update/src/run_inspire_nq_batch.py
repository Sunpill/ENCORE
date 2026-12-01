"""Prepare or explicitly execute isolated InsPIRe NQ B1 p256/R256 retrieval.

Default is PREPARE ONLY: no compilation, crypto, model inference, or job wait.
--execute --gates-only runs two measured real-record gates and then stops.
--execute performs all 384 buckets in each stage for queries 0,200,399, then CE.
No YPIR process/result is a prerequisite. Original sources/stores stay read-only.
"""
import argparse
import fcntl
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import resource
import secrets
import shutil
import signal
import subprocess
import sys
import time
import traceback

for _key in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS',
             'NUMEXPR_NUM_THREADS', 'RAYON_NUM_THREADS'):
    os.environ[_key] = '4'
os.environ.update(CUDA_VISIBLE_DEVICES='', TOKENIZERS_PARALLELISM='false',
                  HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1')
sys.dont_write_bytecode = True
import numpy as np
from pbc_layout_audit import h3, vector_hashes, maximum_matching

H = Path('/encore/base')
E = H / 'runs/eval_0916'
OLD = E / 'selected_cost_run_1789488494'
SOURCE = E / 'selected_cost_source_1789488494'
PASSED = H / 'runs/followon_realrecords_0916/results'
MANIFEST = OLD / 'nq_b1_p256_export/EXPORT_COMPLETE.json'
MANIFEST_SHA = 'b56983ecd069d26902da1807ff59253fdc54f769f11274eac413dfdfc5f055ca'
SCORER = OLD / 'score_returned_saq'
SCORER_LIBRARY_DIR = H / 'runs/campaign_0915/codec_deps/usr/lib/x86_64-linux-gnu'
SCORER_SHA = '71091e7823c3f80686d53dac3dd6d4fcdbcd49e8a920894f28c2653eb94f05e4'
PASSED_BINARY_SHA = '751056f4bb25821d91d050276816fffc44f5759aaa803d6c4d3901cd14ca659d'
MEASURED_SOURCE_SHA = '05428baa62dbb4a40cda2534712afa5f6d52e1d5d8a1c1907f1e64cf7b0a21e6'
QUERY_INDICES = [0, 200, 399]
ACTIVE = None


def require(value, message):
    if not value:
        raise ValueError(message)


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def save(path, value):
    path = Path(path)
    temporary = path.with_name(path.name + '.tmp')
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    temporary.replace(path)


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1 << 20), b''):
            digest.update(block)
    return digest.hexdigest()


def build_directory(records, buckets):
    """Same public h3 edges/dedup/sorted-ID directory as the previous wrapper."""
    require(0 < records < 2 ** 32 and buckets > 0, 'invalid directory geometry')
    pieces = [[] for _ in range(buckets)]
    for start in range(0, records, 131072):
        ids = np.arange(start, min(records, start + 131072), dtype=np.uint64)
        a, b, c = vector_hashes(ids, buckets)
        keep_b, keep_c = b != a, (c != a) & (c != b)
        destinations = np.concatenate((a, b[keep_b], c[keep_c]))
        values = np.concatenate((ids, ids[keep_b], ids[keep_c])).astype('<u4')
        order = np.argsort(destinations, kind='stable')
        sorted_values = values[order]
        counts = np.bincount(destinations, minlength=buckets)
        offsets = np.concatenate(([0], np.cumsum(counts)))
        for bucket in range(buckets):
            pieces[bucket].append(sorted_values[offsets[bucket]:offsets[bucket + 1]].copy())
    directory = [np.sort(np.concatenate(parts)).astype('<u4') for parts in pieces]
    for values in directory:
        require(len(values) < 2 or np.all(values[1:] > values[:-1]), 'directory duplicates/order')
    return directory


def plan_requests(requests, dirs, cap, randbelow=secrets.randbelow):
    buckets = len(dirs)
    require(buckets > 0 and cap == max(map(len, dirs)), 'capacity is not the public maximum')
    plans = [[] for _ in range(buckets)]
    for requested in requests:
        require(len(requested) == len(set(requested)), 'duplicate logical requests')
        require(all(isinstance(x, (int, np.integer)) and x >= 0 for x in requested), 'invalid IDs')
        edges = [tuple(dict.fromkeys(h3(int(rid), buckets))) for rid in requested]
        matched = maximum_matching(edges, buckets)
        require(all(b >= 0 for b in matched), 'PBC matching failed: stop without dropping targets')
        owners = {bucket: pos for pos, bucket in enumerate(matched)}
        require(len(owners) == len(requested), 'matching duplicate bucket')
        for bucket, values in enumerate(dirs):
            pos = owners.get(bucket)
            if pos is None:
                local = int(randbelow(cap))
                require(0 <= local < cap, 'dummy sampler outside public capacity')
                item = dict(local_record_id=local, global_record_id=None, requested_position=None)
            else:
                rid = int(requested[pos])
                local = int(np.searchsorted(values, rid))
                require(local < len(values) and int(values[local]) == rid, 'target missing from public bucket')
                item = dict(local_record_id=local, global_record_id=rid, requested_position=pos)
            plans[bucket].append(item)
    return dict(requests=[[int(x) for x in row] for row in requests],
                buckets=buckets, cap=int(cap), bucket_targets=plans)


def assemble_payload(requested, bucket_rows, payloads, width):
    require(width > 0 and len(bucket_rows) == len(payloads), 'payload dimensions')
    require(len(requested) == len(set(requested)), 'duplicate requested IDs')
    output = [None] * len(requested)
    for row, payload in zip(bucket_rows, payloads, strict=True):
        require(len(payload) == width, 'short record payload')
        pos, rid = row['requested_position'], row['global_record_id']
        if pos is None:
            require(rid is None, 'dummy carries a requested ID')
            continue
        require(isinstance(pos, int) and 0 <= pos < len(requested), 'bad requested position')
        require(requested[pos] == rid and output[pos] is None, 'duplicate/misbound requested record')
        output[pos] = payload
    require(all(value is not None for value in output), 'missing requested response')
    return b''.join(output)


def owned_path(out, path):
    resolved = Path(path).resolve()
    require(resolved.is_relative_to(out.resolve()) and resolved != out.resolve(), 'path escapes new output')
    return resolved


def proc_identity(pid):
    try:
        base = Path('/proc') / str(pid)
        stat = (base / 'stat').read_text().rsplit(')', 1)[1].split()
        cmd = (base / 'cmdline').read_bytes().replace(b'\0', b' ').decode('utf-8', 'replace').strip()
        return dict(pid=pid, start_ticks=int(stat[19]),
                    boot_id=Path('/proc/sys/kernel/random/boot_id').read_text().strip(), cmdline=cmd)
    except FileNotFoundError:
        return None


def stop_owned():
    global ACTIVE
    if ACTIVE is not None:
        process, identity = ACTIVE
        current = proc_identity(process.pid)
        if current and all(current[k] == identity[k] for k in ('pid', 'start_ticks', 'boot_id')):
            try:
                os.killpg(process.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
        process.wait()
        ACTIVE = None


def scorer_environment():
    # Restrict the legacy native loader path to SAQ subprocesses, not Python/CE.
    require((SCORER_LIBRARY_DIR / 'libglog.so.1').is_file(), 'Missing SAQ native library directory')
    environment = dict(os.environ)
    prior = environment.get('LD_LIBRARY_PATH', '')
    environment['LD_LIBRARY_PATH'] = str(SCORER_LIBRARY_DIR) + (':' + prior if prior else '')
    return environment


def scorer_preflight(out, deadline):
    require(time.time() < deadline, 'finite campaign deadline exceeded')
    result = subprocess.run([str(SCORER)], env=scorer_environment(), capture_output=True,
                            text=True, timeout=min(30, max(1, deadline - time.time())))
    output = result.stdout + result.stderr
    require(result.returncode == 2 and 'RETURNED_CLUSTERS REQUESTED_CELLS' in output,
            f'SAQ loader preflight failed: rc={result.returncode}: {output[-4000:]}')
    save(out / 'SCORER_PREFLIGHT.json', dict(status='PASS', exit_code=result.returncode,
         native_library_directory=str(SCORER_LIBRARY_DIR),
         libglog_realpath=str((SCORER_LIBRARY_DIR / 'libglog.so.1').resolve())))


def run_child(command, folder, name, deadline, timeout=3600, env=None):
    global ACTIVE
    require(time.time() < deadline, 'finite campaign deadline exceeded')
    def limits():
        resource.setrlimit(resource.RLIMIT_AS, (48 << 30, 48 << 30))
        resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    started = time.time()
    with (folder / (name + '.log')).open('xb') as log:
        process = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT,
                                   start_new_session=True, preexec_fn=limits, env=env)
        identity = proc_identity(process.pid)
        require(identity is not None, 'child exited before identity could be captured')
        ACTIVE = (process, identity)
        save(folder / (name + '.OWNER.json'), identity)
        try:
            rc = process.wait(timeout=min(timeout, max(1, deadline - time.time())))
        except BaseException:
            stop_owned()
            raise
        finally:
            if process.poll() is not None:
                ACTIVE = None
    result = dict(command=command, returncode=rc, external_wall_s=time.time() - started,
                  started=started, finished=time.time())
    save(folder / (name + '.EXIT.json'), result)
    require(rc == 0, f'{name} failed with return code {rc}')
    return result


def resource_gate(out, deadline):
    while True:
        require(time.time() < deadline, 'finite campaign deadline exceeded')
        memory = dict(line.split(':', 1) for line in Path('/proc/meminfo').read_text().splitlines())
        available = int(memory['MemAvailable'].split()[0]) / (1 << 20)
        free = shutil.disk_usage(out).free / (1 << 30)
        if available >= 128 and free >= 60:
            return
        save(out / 'STATUS.json', dict(phase='waiting_for_shared_resources',
             available_memory_GiB=available, free_disk_GiB=free, time=time.time()))
        time.sleep(min(30, max(1, deadline - time.time())))


def compile_measured(out, deadline):
    folder = out / 'measured_build'
    folder.mkdir(exist_ok=True)
    binary = folder / 'inspire_record_measured'
    proof = folder / 'COMPLETE.json'
    source = Path(__file__).with_name('inspire_record_measured.rs')
    require(sha(source) == MEASURED_SOURCE_SHA, 'measured Rust source changed')
    if proof.exists():
        require(read(proof)['source_sha256'] == sha(source) and
                read(proof)['binary_sha256'] == sha(binary), 'resumed build changed')
        return binary
    old = read(PASSED / 'BUILD_PLAN.json')
    require(read(PASSED / 'COMPLETE.json')['status'] == 'PASS', 'previous real-record gate missing')
    require(sha(PASSED / 'inspire_record_gate') == PASSED_BINARY_SHA, 'passed binary changed')
    for item in old['dependencies'].values():
        require(sha(item['path']) == item['sha256'], 'passed dependency changed')
    command = old['command'][:]
    command[command.index('-o') + 1] = str(binary)
    command[-1] = str(source)
    # A failed compile attempt is preserved; retries get a separate log name.
    attempt = len(list(folder.glob('compile*.log')))
    save(folder / 'PLAN.json', dict(command=command, source_sha256=sha(source),
                                  parent_build_sha256=sha(PASSED / 'BUILD_PLAN.json')))
    run_child(command, folder, f'compile{attempt}', deadline, 600)
    save(proof, dict(status='PASS', binary_sha256=sha(binary), source_sha256=sha(source)))
    return binary


def verify_gate_outputs(folder, targets, width, expected, cap):
    parity = read(folder / 'parity.json')
    require(parity['status'] == 'PASS' and parity['record_bytes'] == width and
            parity['input_records'] == cap and parity['measured_targets'] == targets,
            'parity target/shape mismatch')
    require(parity['db_rows'] == 2048 and parity['record_limbs'] == (width * 8 + 14) // 15,
            'unexpected InsPIRe geometry/codec')
    trials = parity['trials']
    require(len(trials) == len(targets) + 1 and trials[0]['warmup'] and
            all(not row['warmup'] for row in trials[1:]), 'warmup accounting mismatch')
    require([row['local_record_id'] for row in trials[1:]] == targets, 'target order mismatch')
    for row in trials:
        require(row['whole_response_field_parity'] and row['decoded_record_byte_parity'] and
                row['fresh_client_and_secret_key_generation'], 'correctness/key gate failed')
        require(row['serialized_upload_bytes'] == row['serialized_key_payload_bytes'] +
                row['serialized_query_without_keys_bytes'] and row['serialized_response_bytes'] > 0,
                'actual wire accounting mismatch')
    fingerprints = [row['public_key_fingerprint64'] for row in trials]
    require(len(set(fingerprints)) == len(fingerprints), 'duplicate public packing-key fingerprint')
    payload = (folder / 'recovered.bin').read_bytes()
    require(payload == expected and len(payload) == len(targets) * width,
            'independent original-byte comparison failed')
    return parity


def execute_bucket(out, binary, stage, bucket, ids, cap, width, store, targets, deadline):
    parent = out / stage / f'bucket_{bucket:03d}'
    parent.mkdir(parents=True, exist_ok=True)
    complete = parent / 'COMPLETE.json'
    expected = b''.join(bytes(store[int(ids[t])]) if t < len(ids) else bytes(width) for t in targets)
    binding = dict(stage=stage, bucket=bucket, real_records=len(ids), cap=cap, width=width,
                   directory_sha256=hashlib.sha256(ids.astype('<u4').tobytes()).hexdigest(),
                   targets=targets, binary_sha256=sha(binary), expected_sha256=hashlib.sha256(expected).hexdigest())
    if complete.exists():
        done = read(complete)
        require(done['binding'] == binding, 'resumed bucket binding differs')
        folder = owned_path(out, done['attempt_folder'])
        for name, digest in done['artifacts'].items():
            require(sha(folder / name) == digest, 'completed bucket artifact changed')
        return folder, verify_gate_outputs(folder, targets, width, expected, cap), done
    resource_gate(out, deadline)
    attempt = len(list(parent.glob('attempt_*')))
    folder = parent / f'attempt_{attempt:03d}'
    folder.mkdir(exist_ok=False)
    source_file = out / 'scratch' / 'bucket.records.bin'
    source_file.parent.mkdir(exist_ok=True)
    # Only this run's ephemeral fixed-name file is replaced; prior results remain.
    with source_file.open('wb') as output:
        for start in range(0, len(ids), 256):
            output.write(np.asarray(store[ids[start:start + 256]], dtype=np.uint8).tobytes())
        for _ in range(cap - len(ids)):
            output.write(bytes(width))
    require(source_file.stat().st_size == cap * width, 'bucket input size mismatch')
    bucket_sha = sha(source_file)
    command = ['/usr/bin/time', '-v', '-o', str(folder / 'resources.txt'), str(binary),
               '--record-file', str(source_file), '--record-bytes', str(width),
               '--target-records', ','.join(map(str, targets)), '--dim0', '2048',
               '--out-report-json', str(folder / 'measurement.json'),
               '--out-parity-json', str(folder / 'parity.json'),
               '--out-recovered-file', str(folder / 'recovered.bin')]
    save(folder / 'INPUT.json', dict(binding=binding, padded_bucket_sha256=bucket_sha,
                                   command=command, time=time.time()))
    invocation = run_child(command, folder, 'crypto', deadline)
    parity = verify_gate_outputs(folder, targets, width, expected, cap)
    artifacts = {name: sha(folder / name) for name in
                 ('INPUT.json', 'measurement.json', 'parity.json', 'recovered.bin', 'resources.txt', 'crypto.EXIT.json')}
    done = dict(status='PASS', binding=binding, padded_bucket_sha256=bucket_sha,
                attempt_folder=str(folder), artifacts=artifacts, invocation=invocation,
                independent_original_byte_comparison=True, time=time.time())
    save(complete, done)
    owned_path(out, source_file).unlink()
    return folder, parity, done


def actual_costs(trials):
    integer_fields = ['serialized_upload_bytes', 'serialized_key_payload_bytes',
                      'serialized_query_without_keys_bytes', 'serialized_response_bytes']
    timing_fields = ['client_query_gen_including_keys_wall_s',
                     'serialization_and_server_deserialization_wall_s', 'server_online_wall_s',
                     'crypto_decode_wall_s', 'byte_decode_and_parity_wall_s']
    return {name: sum(row[name] for row in trials) for name in integer_fields + timing_fields}


def fetch_stage(out, binary, stage, requests, manifest, deadline):
    store_meta = manifest['stores'][stage]
    records, width = store_meta['records'], store_meta['record_bytes']
    stage_dir = out / stage
    stage_dir.mkdir(exist_ok=True)
    directory = build_directory(records, 384)
    cap = max(map(len, directory))
    require(cap == (47 if stage == 'cluster' else 21277), 'fresh public capacity differs from passed gate')
    plan_path = stage_dir / 'PLAN.json'
    if plan_path.exists():
        plan = read(plan_path)
        require(plan['requests'] == requests and plan['cap'] == cap and plan['buckets'] == 384,
                'resumed logical request plan changed')
    else:
        plan = plan_requests(requests, directory, cap)
        plan['matching_scope'] = 'Deterministic maximum matching; same public h3 graph, not old 500-kick RNG'
        plan['directory_u32_bytes'] = 4 * sum(map(len, directory))
        plan['padded_store_bytes'] = 384 * cap * width
        save(plan_path, plan)
    store = np.memmap(store_meta['path'], dtype=np.uint8, mode='r', shape=(records, width))
    per_query_payloads = [[] for _ in requests]
    per_query_trials = [[] for _ in requests]
    fingerprints, bucket_results = set(), []
    for bucket, ids in enumerate(directory):
        save(out / 'STATUS.json', dict(phase=stage, completed_buckets=bucket,
                                     total_buckets=384, time=time.time()))
        rows = plan['bucket_targets'][bucket]
        targets = [row['local_record_id'] for row in rows]
        folder, parity, done = execute_bucket(out, binary, stage, bucket, ids, cap, width,
                                             store, targets, deadline)
        payload = (folder / 'recovered.bin').read_bytes()
        for row in parity['trials']:
            fp = row['public_key_fingerprint64']
            require(fp not in fingerprints, 'packing-key fingerprint repeated across stage buckets')
            fingerprints.add(fp)
        for pos, trial in enumerate(parity['trials'][1:]):
            per_query_payloads[pos].append(payload[pos * width:(pos + 1) * width])
            per_query_trials[pos].append(trial)
        bucket_results.append(dict(bucket=bucket, complete_sha256=sha(stage_dir / f'bucket_{bucket:03d}/COMPLETE.json'),
                                   invocation=done['invocation'],
                                   offline=read(folder / 'measurement.json')['offline']))
    queries = []
    for pos, requested in enumerate(requests):
        rows = [item[pos] for item in plan['bucket_targets']]
        payload = assemble_payload(requested, rows, per_query_payloads[pos], width)
        # Last independent binding: assembled order is the original requested ID order.
        require(payload == b''.join(bytes(store[rid]) for rid in requested), 'assembled source byte mismatch')
        target = out / f'{stage}.q{pos}.bin'
        target.write_bytes(payload)
        queries.append(dict(query_index=QUERY_INDICES[pos], payload_sha256=sha(target),
                            real_requested_records=len(requested), dummy_queries=384 - len(requested),
                            physical_queries=384, **actual_costs(per_query_trials[pos])))
    result = dict(status='PASS', queries=queries, measured_physical_queries=384 * len(requests),
                  warmup_physical_queries=384, all_public_key_fingerprints=sorted(fingerprints),
                  buckets=bucket_results, cap=cap, record_bytes=width, plan_sha256=sha(plan_path),
                  cost_scope='Measured actual serialized vectors and per-trial online clocks. Warmup excluded. '
                             'Offline preparation once per bucket, shared by three requests. Cold wall includes warmup/input/validation.',
                  offline_once_per_bucket_ms={name: sum(row['offline'][name] for row in bucket_results)
                                             for name in ('encodeTimeMs', 'serverTimeMs')})
    save(stage_dir / 'COMPLETE.json', result)
    return result


def validate_inputs(manifest):
    require(manifest['layout'] == 'official_saq_fixed_clusters_v1' and manifest['policy'] == 'strict_cap1.5'
            and manifest['dataset'] == 'nq' and manifest['p'] == 256 and manifest['R'] == 256
            and manifest['nbits'] == 1 and manifest['documents'] == 2681468, 'unsupported NQ manifest')
    for item in manifest['validated_inputs'].values():
        require(sha(item['path']) == item['sha256'], 'validated input changed')
    for item in manifest['stores'].values():
        require(Path(item['path']).stat().st_size == item['records'] * item['record_bytes'] and
                sha(item['path']) == item['sha256'], 'exported source store changed')
    require(sha(manifest['query_ids']) == manifest['query_ids_sha256'] and
            sha(manifest['query_texts']) == manifest['query_texts_sha256'], 'query IDs/texts changed')
    require(sha(SCORER) == SCORER_SHA, 'returned-payload SAQ scorer changed')


def run_gates(out, binary, manifest, deadline):
    results = []
    for stage in ('cluster', 'text'):
        meta = manifest['stores'][stage]
        directory = build_directory(meta['records'], 384)
        cap = max(map(len, directory))
        bucket = max(range(384), key=lambda b: len(directory[b]))
        store = np.memmap(meta['path'], dtype=np.uint8, mode='r',
                          shape=(meta['records'], meta['record_bytes']))
        targets = [0, cap // 2, cap - 1]
        # Real maximum-size buckets preserve the measured geometry of the passed gate.
        folder, parity, done = execute_bucket(out, binary, 'gate_' + stage, bucket,
            directory[bucket], cap, meta['record_bytes'], store, targets, deadline)
        results.append(dict(stage=stage, folder=str(folder), measured_trials=parity['trials'][1:],
                            actual_costs=actual_costs(parity['trials'][1:]),
                            proof_sha256=sha(folder.parent / 'COMPLETE.json')))
    save(out / 'MEASURED_GATES_COMPLETE.json', dict(status='PASS', results=results,
         scope='Two real maximum-size buckets, three selected records each. '
               'Direct wire/per-trial clocks; no full PBC batch or CE pipeline claim.'))


def routing(out, manifest):
    qids = read(manifest['query_ids'])
    queries = np.memmap(manifest['queries'], dtype='<f4', mode='r', shape=(400, 768))
    probes = np.fromfile(manifest['probes'], dtype='<u4').reshape(400, manifest['probe_stride'])
    q_original = np.load(manifest['routing_queries'])
    centers = np.load(manifest['routing_centroids'])
    centers = centers / np.linalg.norm(centers, axis=1, keepdims=True)
    rows, requests = [], []
    for qi in QUERY_INDICES:
        started = time.perf_counter()
        scores = centers @ q_original[qi]
        cells = np.lexsort((np.arange(manifest['cells']), -scores))[:256].tolist()
        require(set(cells) == set(probes[qi, :256].tolist()), 'CPU routing differs from frozen probe set')
        np.asarray(cells, dtype='<u4').tofile(out / f'q{qi}.cells.u32')
        np.asarray(queries[qi], dtype='<f4').tofile(out / f'q{qi}.query.f32')
        requests.append(cells)
        rows.append(dict(query_index=qi, qid=qids[qi], route_wall_s=time.perf_counter() - started))
    save(out / 'ROUTING.json', rows)
    return rows, requests


def rank_returned(out, manifest, deadline):
    rankings, requests = [], []
    for pos, qi in enumerate(QUERY_INDICES):
        folder = out / f'q{qi}_ranking'
        folder.mkdir(exist_ok=True)
        destination = folder / 'RANKING.json'
        if not destination.exists():
            command = [str(SCORER), manifest['parameters'], manifest['centroids'],
                str(out / f'q{qi}.query.f32'), str(out / f'cluster.q{pos}.bin'),
                str(out / f'q{qi}.cells.u32'), str(manifest['capacity']),
                str(manifest['packed_record_bytes']), str(manifest['documents']), '256', str(destination)]
            attempt = len(list(folder.glob('scorer*.log')))
            run_child(command, folder, f'scorer{attempt}', deadline, 1800,
                      env=scorer_environment())
        ranking = read(destination)
        require(ranking['status'] == 'PASS', 'returned-cluster scoring failed')
        candidates = ranking['candidate_ids']
        require(len(candidates) == len(set(candidates)) <= 256, 'invalid scorer candidates')
        selected, used = list(candidates), set(candidates)
        for rid in range(manifest['documents']):
            if len(selected) == 256:
                break
            if rid not in used:
                selected.append(rid)
                used.add(rid)
        require(len(selected) == 256, 'R256 public fill failed')
        rankings.append(ranking)
        requests.append(selected)
    # Frozen trace is consulted only after all requests derive from returned bytes.
    reference = manifest['recorded_candidates']
    require(sha(reference['path']) == reference['recorded_sha256'], 'frozen candidate trace changed')
    expected = {qi: [] for qi in QUERY_INDICES}
    with Path(reference['path']).open() as stream:
        require(next(stream).strip() == 'query_row\tdocument_row\tcosine_estimate', 'candidate trace header')
        for line in stream:
            query, rid, score = line.split()
            if int(query) in expected:
                expected[int(query)].append((int(rid), float(score)))
    for qi, ranking in zip(QUERY_INDICES, rankings, strict=True):
        require(ranking['candidate_ids'] == [rid for rid, _ in expected[qi]], 'original candidate order differs')
        require(np.array_equal(np.asarray(ranking['cosine_estimates'], np.float32),
                               np.asarray([score for _, score in expected[qi]], np.float32)),
                'original float32 estimates differ')
    save(out / 'CANDIDATE_PARITY.json', dict(status='PASS', query_indices=QUERY_INDICES,
          exact_original_candidate_sequences=True, exact_original_float32_estimates=True))
    return rankings, requests


def run_ce(out, manifest, rankings, requests):
    original = SOURCE / 'ce_client_component.py'
    recorded = read(SOURCE / 'SOURCE_MANIFEST.json')['files']['ce_client_component.py']
    require(sha(original) == recorded, 'original CPU CE component changed')
    copied = out / 'ce_client_component.py'
    if copied.exists():
        require(sha(copied) == recorded, 'copied CE component changed')
    else:
        shutil.copyfile(original, copied)
    module_spec = importlib.util.spec_from_file_location('isolated_inspire_ce', copied)
    module = importlib.util.module_from_spec(module_spec)
    module_spec.loader.exec_module(module)
    client = module.CrossEncoderClient(model_size='17m', batch_size=32)
    meta = manifest['ce_model_metadata']
    require(sha(meta['path']) == meta['sha256'], 'CE expected model metadata changed')
    expected = read(meta['path'])['model_identity']
    require(client.metadata['model_files_sha256'] == expected['model_files_sha256'] and
            client.metadata['revision'] == expected['revision'] and
            client.metadata['max_length'] == expected['max_length'] == expected['tokenizer_max_length'],
            'CE model identity differs')
    qids, texts = read(manifest['query_ids']), read(manifest['query_texts'])
    output = []
    for pos, qi in enumerate(QUERY_INDICES):
        payload = (out / f'text.q{pos}.bin').read_bytes()
        result = client.rank(texts[qids[qi]], requests[pos], payload,
                             genuine_doc_ids=rankings[pos]['candidate_ids'])
        save(out / f'q{qi}.CE.json', result)
        output.append(result)
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--execute', action='store_true', help='Actually run the explicitly selected campaign')
    parser.add_argument('--gates-only', action='store_true', help='Only compile and two measured real bucket gates')
    parser.add_argument('--cores', default='52,53,54,55')
    args = parser.parse_args()
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    with (out / 'runner.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        config = dict(source_sha256=sha(__file__), measured_source_sha256=MEASURED_SOURCE_SHA,
                      pbc_source_sha256=sha(Path(__file__).with_name('pbc_layout_audit.py')),
                      manifest=str(MANIFEST), manifest_sha256=MANIFEST_SHA, scorer_sha256=SCORER_SHA,
                      passed_gate=str(PASSED), queries=QUERY_INDICES, p=256, R=256, buckets_per_stage=384,
                      cores=args.cores, stages=['cluster', 'text'], gates_only=args.gates_only,
                      fixed_public_shapes=True, child_memory_limit_GiB=48, memory_reserve_GiB=128,
                      disk_reserve_GiB=60, max_duration_days=7,
                      dependency='No YPIR job or result dependency. Uses immutable SAQ/text export/scorer only.',
                      estimated_full_campaign_hours=33,
                      cost_scope='Cold sequential bucket staging; cached query vectors; combined server/client process. '
                                 'Three requests share each bucket preprocessing. No WAN/resident latency claim.')
        plan_path = out / 'PLAN.json'
        if plan_path.exists():
            require(read(plan_path)['config'] == config, 'output belongs to a different runner/configuration')
        else:
            save(plan_path, dict(config=config, created=time.time()))
        if not args.execute:
            save(out / 'STATUS.json', dict(phase='prepared_only', execution_started=False, time=time.time()))
            print(json.dumps(dict(status='PREPARED_ONLY', plan=str(plan_path),
                                  scope='No experiment launched. Explicit --execute required.')))
            return
        cores = set(map(int, args.cores.split(',')))
        require(len(cores) == 4 and cores <= os.sched_getaffinity(0), 'need exactly four permitted cores')
        os.sched_setaffinity(0, cores)
        if os.getpriority(os.PRIO_PROCESS, 0) < 10:
            os.nice(10 - os.getpriority(os.PRIO_PROCESS, 0))
        started_path = out / 'STARTED.json'
        if not started_path.exists():
            save(started_path, dict(time=time.time(), deadline=time.time() + 7 * 86400))
        deadline = read(started_path)['deadline']
        save(out / 'OWNER.json', proc_identity(os.getpid()))
        def interrupted(signum, frame):
            stop_owned()
            save(out / 'INTERRUPTED.json', dict(signal=signum, time=time.time()))
            raise SystemExit(128 + signum)
        signal.signal(signal.SIGTERM, interrupted)
        signal.signal(signal.SIGINT, interrupted)
        try:
            require(sha(MANIFEST) == MANIFEST_SHA, 'NQ export manifest changed')
            manifest = read(MANIFEST)
            save(out / 'STATUS.json', dict(phase='validating_frozen_inputs', time=time.time()))
            resource_gate(out, deadline)
            validate_inputs(manifest)
            scorer_preflight(out, deadline)
            binary = compile_measured(out, deadline)
            run_gates(out, binary, manifest, deadline)
            if args.gates_only:
                save(out / 'COMPLETE.json', dict(status='PASS', scope='measured_real_bucket_gates_only',
                    gate_proof_sha256=sha(out / 'MEASURED_GATES_COMPLETE.json'), time=time.time()))
                save(out / 'STATUS.json', dict(phase='complete', scope='gates_only', time=time.time()))
                return
            routes, cells = routing(out, manifest)
            first = fetch_stage(out, binary, 'cluster', cells, manifest, deadline)
            rankings, text_requests = rank_returned(out, manifest, deadline)
            second = fetch_stage(out, binary, 'text', text_requests, manifest, deadline)
            require(set(first['all_public_key_fingerprints']).isdisjoint(second['all_public_key_fingerprints']),
                    'packing-key fingerprint repeated between stages')
            resource_gate(out, deadline)
            save(out / 'STATUS.json', dict(phase='fresh_cpu_ce_on_returned_text', time=time.time()))
            ce_results = run_ce(out, manifest, rankings, text_requests)
            rows = []
            for pos, qi in enumerate(QUERY_INDICES):
                stages = [first['queries'][pos], second['queries'][pos]]
                rows.append(dict(query_index=qi, qid=routes[pos]['qid'],
                    candidate_ids=rankings[pos]['candidate_ids'], text_requests=text_requests[pos],
                    top10=ce_results[pos]['top10'], top10_scores=ce_results[pos]['top10_scores'],
                    route_wall_s=routes[pos]['route_wall_s'], saq_score_and_load_s=rankings[pos]['score_and_load_s'],
                    ce_total_s=ce_results[pos]['total_s'], stages=stages,
                    actual_serialized_upload_B=sum(s['serialized_upload_bytes'] for s in stages),
                    actual_serialized_response_B=sum(s['serialized_response_bytes'] for s in stages)))
            save(out / 'RESULTS.json', dict(rows=rows, measured_physical_queries=2304,
                experimental_warmup_physical_queries=768, total_crypto_invocations_excluding_preflight_gates=3072,
                exact_original_candidates=True, actual_variant='InsPIRe interpolation + InspiRING + RGSW',
                key_scope='Fresh Client and secret generation on every invocation; public key fingerprint uniqueness checked. '
                          'Fingerprint is noncryptographic and is not a security proof.',
                cost_scope=config['cost_scope']))
            save(out / 'COMPLETE.json', dict(status='PASS', queries=3,
                results_sha256=sha(out / 'RESULTS.json'), measured_physical_queries=2304,
                scope='Actual 384-bucket-per-stage InsPIRe PBC retrieval, returned-record SAQ and fresh CPU17M CE. '
                      'No full400-query quality, WAN, resident latency or cryptographic security proof claim.', time=time.time()))
            save(out / 'STATUS.json', dict(phase='complete', time=time.time()))
        except BaseException as exc:
            stop_owned()
            save(out / 'FAILED.json', dict(error=repr(exc), traceback=traceback.format_exc(), time=time.time()))
            save(out / 'STATUS.json', dict(phase='failed', error=repr(exc), time=time.time()))
            raise


if __name__ == '__main__':
    main()
