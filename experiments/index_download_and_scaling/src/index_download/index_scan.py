"""Download-the-index baseline on the 400-query subsets: the client holds the whole SAQ2 code file and scans it.

Per corpus and per primary build (pub_s1, leg_s2, leg_s3 = the paper's three runs):
  1. re-encode the strict_cap1.5 SAQ2 codes with the build's encoder seed; packed sha256 must equal codec_search.done.json;
  2. exhaustive scan = the frozen search binary over all 4,096 clusters in 8 probe chunks of 512 (p=512 each),
     per-chunk top-256 merged by estimate (ties: document row) -> global top-256;
  3. top-32 -> Ettin 17M cross-encoder with the campaign's score signature and caches -> nDCG@10, MRR@10, Crecall@32.
Once per corpus (deterministic): exhaustive FP32 cosine top-32 over all N -> same cross-encoder (non-private two-stage).
Metric code is score_seed.py's. usage: index_scan.py DATASET OUTDIR
"""
import csv
import hashlib
import json
import math
import os
import shutil
import sqlite3
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

SEEDS = Path('/encore/runs/quality_seeds_0930')
RUNS = Path('/encore/runs')
QUALITY = RUNS / 'campaign_0915/quality'
CAMPAIGN = RUNS / 'eval_0916/quality_campaign_1789487160'
CORPUS = Path('/encore/base/encbench/data')
SRC = RUNS / 'eval_0916/quality_source_1789487068'
LIB = str(RUNS / 'campaign_0915/codec_deps/usr/lib/x86_64-linux-gnu')
ENCODER = SEEDS / 'bin/saq_aligned_seed'
TAGS = ['pub_s1', 'leg_s2', 'leg_s3']
L, STRIDE, R = 4096, 512, 32
CPUS = os.environ.get('SCAN_CPUS', '24-27')
FLOOR = 20 << 30
GPU_UUID = 'GPU-4ed2b07d-8b87-040c-7d41-069f56a7e760'


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(8 << 20), b''):
            h.update(block)
    return h.hexdigest()


def save(path, value):
    tmp = Path(str(path) + '.tmp')
    tmp.write_text(json.dumps(value, indent=1))
    tmp.replace(path)


def log(**kv):
    print(json.dumps(kv), flush=True)


def text_prefix(text):
    return text.encode('utf-8')[:2048].decode('utf-8', errors='ignore')


def metrics(rels, ranked, candidates):
    relevant = {d: g for d, g in rels.items() if g > 0}
    weight = [1 / math.log2(i + 2) for i in range(10)]
    ideal = sum(a * b for a, b in zip(sorted(relevant.values(), reverse=True), weight))
    grades = [relevant.get(d, 0) for d in ranked[:10]]
    return dict(ndcg_at10=sum(a * b for a, b in zip(grades, weight)) / ideal,
                mrr_at10=next((1 / (i + 1) for i, g in enumerate(grades) if g > 0), 0.),
                qrels_candidate_recall=len(set(candidates) & set(relevant)) / len(relevant))


def run(cmd, env):
    t0 = time.time()
    p = subprocess.run([str(c) for c in cmd], env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    if p.returncode:
        raise RuntimeError(f'{cmd[0]} exit {p.returncode}: {p.stdout[-2000:]}')
    return time.time() - t0, p.stdout


def scan(ds, tag, work):
    saved = work / f'{tag}.scan.json'
    if saved.exists():
        return json.loads(saved.read_text())
    build = SEEDS / 'work/builds' / ds / tag
    prepared = build / 'prepared'
    meta = json.loads((prepared / 'prepared.done.json').read_text())
    done = json.loads((build / 'codec_search.done.json').read_text())
    want = done['codecs']['strict_cap1.5__saq_b2']
    n, nq = meta['N'], meta['NQ']
    ids = json.loads((prepared / 'doc_ids.json').read_text())
    env = dict(os.environ, LD_LIBRARY_PATH=LIB, COURIER_SAQ_SEED=str(done['saq_srand_seed']), OMP_NUM_THREADS='4')
    d = work / tag
    shutil.rmtree(d, ignore_errors=True)
    d.mkdir(parents=True)
    assert shutil.disk_usage(d).free > FLOOR, 'free space below 20 GiB'
    prefix = d / 'strict_cap1.5__saq_b2'
    enc_s, out = run(['taskset', '-c', CPUS, ENCODER, 'encode', prepared, n, 768, L, 'strict_cap1.5', 2, prefix], env)
    assert f"saq_srand_seed {done['saq_srand_seed']}" in out
    assert sha(str(prefix) + '.packed.bin') == want['packed_sha256'], 'codes differ from the published build'
    best = [[] for _ in range(nq)]
    scan_s = []
    for k in range(L // STRIDE):
        chunk = d / f'probes_chunk{k}.u32'
        np.tile(np.arange(k * STRIDE, (k + 1) * STRIDE, dtype=np.uint32), (nq, 1)).tofile(chunk)
        target = d / f'chunk{k}'
        s, _ = run(['taskset', '-c', CPUS, SRC / 'search', prepared, n, nq, 'strict_cap1.5', prefix, chunk, STRIDE, target], env)
        scan_s.append(s)
        sm = json.loads(Path(str(target) + '.search.json').read_text())
        assert sm['failure_count'] == 0
        with Path(str(target) + '.candidates.tsv').open() as f:
            for row in csv.DictReader(f, delimiter='\t'):
                best[int(row['query_row'])].append((-float(row['cosine_estimate']), int(row['document_row'])))
        Path(str(target) + '.candidates.tsv').unlink()
    routed = [[ids[di] for _, di in sorted(b)[:256]] for b in best]
    assert all(len(r) == len(set(r)) == 256 for r in routed)
    shutil.rmtree(d)
    log(phase='scanned', dataset=ds, tag=tag, encode_s=round(enc_s, 1), scan_s=[round(x, 2) for x in scan_s])
    result = dict(routed=routed, encode_s=enc_s, scan_s=scan_s, packed_bytes=want['packed_file_bytes'],
                  record_bytes_with_id=want['packed_record_bytes_with_ID'], N=n, saq_seed=done['saq_srand_seed'],
                  scan_cpus=CPUS)
    save(saved, result)
    return result


def fp32_top(ds, k=R):
    import torch
    prepared = SEEDS / 'work/builds' / ds / TAGS[0] / 'prepared'
    meta = json.loads((prepared / 'prepared.done.json').read_text())
    n, nq = meta['N'], meta['NQ']
    vec = np.memmap(prepared / 'vectors_pca.f32', dtype=np.float32, mode='r', shape=(n, 768))
    q = torch.from_numpy(np.fromfile(prepared / 'queries_pca.f32', dtype=np.float32).reshape(nq, 768)).cuda()
    top_s = torch.full((nq, k), -math.inf, dtype=torch.float32, device='cuda')
    top_i = torch.zeros((nq, k), dtype=torch.int64, device='cuda')
    for lo in range(0, n, 1 << 18):
        block = torch.from_numpy(np.ascontiguousarray(vec[lo:lo + (1 << 18)])).cuda()
        s = q @ block.T
        s_all = torch.cat([top_s, s], 1)
        i_all = torch.cat([top_i, torch.arange(lo, lo + block.shape[0], device='cuda').expand(nq, -1)], 1)
        top_s, idx = s_all.topk(k, dim=1)
        top_i = i_all.gather(1, idx)
    ids = json.loads((prepared / 'doc_ids.json').read_text())
    out = []
    for qi in range(nq):
        pairs = sorted(zip((-top_s[qi]).tolist(), top_i[qi].tolist()))
        out.append([ids[i] for _, i in pairs])
    return out


def main():
    ds, outdir = sys.argv[1], Path(sys.argv[2])
    out = outdir / ds
    out.mkdir(parents=True, exist_ok=True)
    work = outdir.parent / 'work' / ds
    started = time.time()
    source = QUALITY / ds
    qids = json.loads((source / 'query_ids.json').read_text())
    qtext = json.loads((source / 'query_texts.json').read_text())
    qrels = json.loads((source / 'qrels.json').read_text())

    scans = {}
    for tag in TAGS:
        prepared = SEEDS / 'work/builds' / ds / tag / 'prepared'
        assert json.loads((prepared / 'query_ids.json').read_text()) == qids
        scans[tag] = scan(ds, tag, work)
        scans[tag]['routed'] = dict(zip(qids, scans[tag]['routed']))

    import fcntl
    lock = (outdir.parent / 'gpu.lock').open('w')
    fcntl.flock(lock, fcntl.LOCK_EX)
    import torch
    from sentence_transformers import CrossEncoder
    assert 'GPU-' + str(torch.cuda.get_device_properties(0).uuid) == GPU_UUID
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    exact = dict(zip(qids, fp32_top(ds)))
    dense10 = json.loads((SEEDS / 'work/builds' / ds / TAGS[0] / 'prepared/exact_top10.json').read_text())
    agree = np.mean([len(set(exact[q][:10]) & set(dense10[q])) / 10 for q in qids])
    log(phase='fp32_exhaustive', dataset=ds, top10_agreement_with_published=float(agree))
    assert agree > 0.99, agree

    needed = {q: sorted({d for t in TAGS for d in scans[t]['routed'][q][:R]} | set(exact[q])) for q in qids}
    wanted = {d for v in needed.values() for d in v}
    texts = {}
    with (CORPUS / ds / 'docs_ordered.jsonl').open() as f:
        for line in f:
            row = json.loads(line)
            if row['id'] in wanted:
                texts[row['id']] = text_prefix(row['t'])
    assert wanted == texts.keys()

    old = json.loads((source / 'ettin-reranker-17m-v1/model_metadata.json').read_text())
    keys = ('model', 'revision', 'cached_revision', 'snapshot', 'model_files_sha256', 'dtype', 'max_length',
            'tokenizer_max_length', 'query_sha256', 'prefix_mode', 'special_tokens')
    identity = {k: old[k] for k in keys}
    identity_hash = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
    ce = CrossEncoder(identity['snapshot'], device='cuda:0')
    ce.model.eval()
    assert ce.max_length == identity['max_length']
    caches = [SEEDS / 'results/cells' / ds / 'scores.sqlite', source / 'ettin-reranker-17m-v1/scores.sqlite',
              CAMPAIGN / f'fresh_{ds}' / 'A1/scores.sqlite', CAMPAIGN / f'fresh_{ds}' / 'A2/scores.sqlite',
              RUNS / 'efficient_followup_0917/quality' / ds / 'quality/scores.sqlite',
              RUNS / 'r32_sweep_0922/bitsweep' / ds / 'R32/scores.sqlite']
    caches = [sqlite3.connect(f'file:{p}?mode=ro&immutable=1', uri=True) for p in caches if p.exists()]
    value, pending = {}, []
    cached = 0
    for q in qids:
        for d in needed[q]:
            sig = hashlib.sha256((identity_hash + '\0' + qtext[q] + '\0' + texts[d]).encode()).hexdigest()
            hit = next((r[0] for c in caches for r in [c.execute('SELECT value FROM score WHERE signature=?', (sig,)).fetchone()] if r), None)
            if hit is None:
                pending.append((q, d))
            else:
                value[q, d] = hit
                cached += 1
    for lo in range(0, len(pending), 4096):
        batch = pending[lo:lo + 4096]
        scores = ce.predict([(qtext[q], texts[d]) for q, d in batch], batch_size=64, show_progress_bar=False)
        assert np.isfinite(scores).all()
        value.update({pair: float(s) for pair, s in zip(batch, scores)})
    log(phase='scored', dataset=ds, cached=cached, new=len(pending))

    def evaluate(cands):
        per = {}
        for q in qids:
            docs = cands[q][:R]
            ranked = sorted(docs, key=lambda d: (-value[q, d], d))
            per[q] = metrics(qrels[q], ranked, docs)
        return {k: float(np.mean([per[q][k] for q in qids])) for k in next(iter(per.values()))}, per

    result = dict(dataset=ds, qids=qids, R=R, runs={})
    for tag in TAGS:
        means, per = evaluate(scans[tag]['routed'])
        s = scans[tag]
        result['runs'][tag] = dict(means=means, saq_seed=s['saq_seed'], encode_s=s['encode_s'], scan_s=s['scan_s'],
                                   scan_s_per_query=sum(s['scan_s']) / len(qids), packed_bytes=s['packed_bytes'],
                                   record_bytes_with_id=s['record_bytes_with_id'], N=s['N'],
                                   candidates={q: s['routed'][q][:R] for q in qids})
    result['saq2_exhaustive_mean'] = {k: float(np.mean([result['runs'][t]['means'][k] for t in TAGS]))
                                      for k in result['runs'][TAGS[0]]['means']}
    result['fp32_exhaustive'], _ = evaluate(exact)
    result['fp32_exhaustive_candidates'] = exact
    result['elapsed_s'] = time.time() - started
    save(out / 'INDEX_SCAN.json', result)
    log(phase='complete', dataset=ds, saq2_exhaustive=result['saq2_exhaustive_mean'], fp32_exhaustive=result['fp32_exhaustive'])


if __name__ == '__main__':
    main()
