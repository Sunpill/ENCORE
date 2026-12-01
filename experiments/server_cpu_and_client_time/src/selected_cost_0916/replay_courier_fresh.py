import argparse
import hashlib
import os
from pathlib import Path
import resource
import subprocess
import sys
import time

import numpy as np

from common import read, save, sha


def rank_source(path, query_indices):
    wanted = set(query_indices)
    output = {qi: [] for qi in wanted}
    with Path(path).open() as stream:
        assert next(stream).strip() == 'query_row\tdocument_row\tcosine_estimate'
        for line in stream:
            qi, docid, score = line.split()
            if int(qi) in wanted:
                output[int(qi)].append((int(docid), float(score)))
    return output


def memory_available_gib():
    values = dict(line.split(':', 1) for line in Path('/proc/meminfo').read_text().splitlines())
    return int(values['MemAvailable'].split()[0]) / (1 << 20)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--manifest', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--binary', type=Path, required=True)
    p.add_argument('--binary-sha256', required=True)
    p.add_argument('--scorer', type=Path, required=True)
    p.add_argument('--scorer-sha256', required=True)
    p.add_argument('--pir-source', type=Path, required=True)
    p.add_argument('--query-indices', type=int, nargs='+', default=[0, 200, 399])
    p.add_argument('--threads', type=int, default=4)
    p.add_argument('--cores', default='24,25,26,27')
    p.add_argument('--subpass', type=int, default=1)
    p.add_argument('--memory-budget-gib', type=float, default=64.)
    p.add_argument('--min-available-gib', type=float, default=128.)
    p.add_argument('--transcript-limit', type=int, default=0)
    args = p.parse_args()
    out = args.out.resolve(); out.mkdir(parents=True, exist_ok=False)
    os.sched_setaffinity(0, set(map(int, args.cores.split(','))))
    assert len(os.sched_getaffinity(0)) == args.threads == 4
    sys.path.insert(0, str(args.pir_source.resolve()))
    from fresh_pir import fetch, verify_unique_keys
    from native_private_replay import geometry
    from ce_client_component import CrossEncoderClient
    manifest = read(args.manifest)
    assert manifest['layout'] == 'official_saq_fixed_clusters_v1'
    assert manifest['policy'] == 'strict_cap1.5' and 1 <= manifest['p'] <= manifest['probe_stride'] and manifest['R'] == 256
    assert manifest['stores']['text']['record_bytes'] == 2048
    assert sha(args.binary) == args.binary_sha256 and sha(args.scorer) == args.scorer_sha256
    for item in manifest['validated_inputs'].values():
        assert sha(item['path']) == item['sha256']
    for store in manifest['stores'].values():
        assert sha(store['path']) == store['sha256']
    assert sha(manifest['query_ids']) == manifest['query_ids_sha256']
    assert sha(manifest['query_texts']) == manifest['query_texts_sha256']
    qids = read(manifest['query_ids']); texts = read(manifest['query_texts'])
    assert len(qids) == 400 and len(args.query_indices) == len(set(args.query_indices))
    assert all(0 <= qi < 400 for qi in args.query_indices)
    queries = np.memmap(manifest['queries'], mode='r', dtype='<f4', shape=(400, 768))
    probes = np.fromfile(manifest['probes'], dtype='<u4').reshape(400, manifest['probe_stride'])
    q_original = np.load(manifest['routing_queries'])
    centers = np.load(manifest['routing_centroids'])
    centers = centers / np.linalg.norm(centers, axis=1, keepdims=True)
    requested_cells, routing_rows = [], []
    for qi in args.query_indices:
        started = time.perf_counter()
        scores = centers @ q_original[qi]
        cells = np.lexsort((np.arange(manifest['cells']), -scores))[:manifest['p']].tolist()
        route_s = time.perf_counter() - started
        assert set(cells) == set(probes[qi, :manifest['p']].tolist()), 'CPU routing differs from frozen GPU probe set; inspect numeric boundary before continuing'
        np.asarray(cells, '<u4').tofile(out / f'q{qi}.cells.u32')
        np.asarray(queries[qi], '<f4').tofile(out / f'q{qi}.query.f32')
        requested_cells.append(cells)
        routing_rows.append(dict(query_index=qi, qid=qids[qi], cells=cells, route_s=route_s))
    shapes = {name: geometry(manifest['stores'][name]['records'], manifest['stores'][name]['record_bytes'], batch, args.subpass)
              for name, batch in [('cluster', manifest['p']), ('text', 256)]}
    assert set(shapes) == {'cluster', 'text'}
    for shape in shapes.values():
        assert shape['estimated_subpass_memory_B_conservative'] <= args.memory_budget_gib * (1 << 30)
    assert memory_available_gib() >= args.min_available_gib
    save(out / 'INPUTS.json', dict(manifest_sha256=sha(args.manifest), shapes=shapes, routing=routing_rows,
        scorer_sha256=args.scorer_sha256, binary_sha256=args.binary_sha256, script_sha256=sha(__file__),
        fresh_pir_sha256=sha(args.pir_source / 'fresh_pir.py'),
        scope='Full-corpus official SAQ/cosine, cached normalized query vectors, fresh key per physical query, two PIR stages followed by fresh CPU CE.'))
    save(out / 'STATUS.json', dict(phase='cluster_pir', time=time.time()))
    first = fetch('cluster', requested_cells, shapes['cluster'], manifest, args, out)
    rankings, text_requests = [], []
    for pos, qi in enumerate(args.query_indices):
        command = [str(args.scorer), manifest['parameters'], manifest['centroids'],
            str(out / f'q{qi}.query.f32'), str(out / f'cluster.q{pos}.bin'), str(out / f'q{qi}.cells.u32'),
            str(manifest['capacity']), str(manifest['packed_record_bytes']), str(manifest['documents']), '256',
            str(out / f'q{qi}.SAQ_RANKING.json')]
        started = time.perf_counter()
        with (out / f'q{qi}.scorer.log').open('w') as log:
            process = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT)
        save(out / f'q{qi}.SCORER_INVOCATION.json', dict(command=command, exit_code=process.returncode,
            external_wall_s=time.perf_counter()-started, binary_sha256=args.scorer_sha256))
        assert process.returncode == 0
        ranking = read(out / f'q{qi}.SAQ_RANKING.json')
        assert ranking['status'] == 'PASS'
        candidates = ranking['candidate_ids']
        assert len(candidates) == len(set(candidates)) <= 256
        requested = candidates.copy(); used = set(candidates)
        for pid in range(manifest['documents']):
            if len(requested) == 256:
                break
            if pid not in used:
                requested.append(pid); used.add(pid)
        assert len(requested) == 256
        rankings.append(ranking); text_requests.append(requested)
    # The frozen trace is consulted only after returned records determine every request.
    reference_path = manifest['recorded_candidates']['path']
    assert sha(reference_path) == manifest['recorded_candidates']['recorded_sha256']
    reference = rank_source(reference_path, args.query_indices)
    maximum_estimate_error = 0.
    for qi, ranking in zip(args.query_indices, rankings, strict=True):
        expected = reference[qi]
        assert ranking['candidate_ids'] == [x[0] for x in expected], 'Returned-payload candidates differ from original official SAQ trace'
        error = np.max(np.abs(np.asarray(ranking['cosine_estimates'], np.float32) - np.asarray([x[1] for x in expected], np.float32)), initial=0.)
        maximum_estimate_error = max(maximum_estimate_error, float(error))
        assert error == 0., 'Estimator float32 differs from frozen trace'
    assert memory_available_gib() >= args.min_available_gib
    save(out / 'STATUS.json', dict(phase='text_pir', time=time.time()))
    second = fetch('text', text_requests, shapes['text'], manifest, args, out)
    key_count = verify_unique_keys([first, second])
    save(out / 'STATUS.json', dict(phase='fresh_cpu_cross_encoder', time=time.time()))
    model = CrossEncoderClient(model_size='17m', batch_size=32)
    expected_model = read(manifest['ce_model_metadata']['path'])
    assert sha(manifest['ce_model_metadata']['path']) == manifest['ce_model_metadata']['sha256']
    identity = expected_model['model_identity']
    assert model.metadata['model_files_sha256'] == identity['model_files_sha256']
    assert model.metadata['revision'] == identity['revision']
    assert model.metadata['max_length'] == identity['max_length'] == identity['tokenizer_max_length']
    rows = []
    for pos, (qi, ranking, ids) in enumerate(zip(args.query_indices, rankings, text_requests, strict=True)):
        raw = (out / f'text.q{pos}.bin').read_bytes()
        ce = model.rank(texts[qids[qi]], ids, raw, genuine_doc_ids=ranking['candidate_ids'])
        save(out / f'q{qi}.CE.json', ce)
        stages = [first['queries'][pos], second['queries'][pos]]
        rows.append(dict(query_index=qi, qid=qids[qi], candidate_ids=ranking['candidate_ids'],
            requested_text_ids=ids, top10=ce['top10'], top10_scores=ce['top10_scores'],
            cluster_payload_sha256=sha(out / f'cluster.q{pos}.bin'), text_payload_sha256=hashlib.sha256(raw).hexdigest(),
            serialized_online_upload_B=sum(x['serialized_query_B'] for x in stages),
            serialized_response_B=sum(x['serialized_response_B'] for x in stages),
            packing_key_upload_B=sum(x['packing_key_upload_B'] for x in stages),
            route_s=routing_rows[pos]['route_s'], saq_score_and_load_s=ranking['score_and_load_s'],
            ce_total_s=ce['total_s'], stages=stages))
    save(out / 'RESULTS.json', dict(rows=rows, exact_original_candidate_sequences=True,
        max_original_estimator_float32_error=maximum_estimate_error, fresh_physical_key_count=key_count))
    save(out / 'COMPLETE.json', dict(status='PASS', results_sha256=sha(out / 'RESULTS.json'),
        queries=len(rows), documents=manifest['documents'], nbits=manifest['nbits'],
        fresh_physical_key_count=key_count, source_sha256=sha(__file__),
        python_peak_RSS_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        scope='Fresh-key two-stage cryptographic retrieval, returned-record official SAQ ranking, fresh CPU CE on returned 2048-byte texts. Cached query encoding; combined Rust server/client process; cold staged preprocessing. Not resident latency, WAN traffic, whole-client RSS, or a cryptographic security proof. CE cache equality is not claimed after byte-prefix truncation.',
        completed=time.time()))
    save(out / 'STATUS.json', dict(phase='complete', time=time.time()))
    print(out / 'COMPLETE.json')


if __name__ == '__main__':
    main()
