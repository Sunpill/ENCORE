"""GPU latency of one search's R=32 cross-encoder pass, per model, at the paper's setting.

Same candidates and 2 KiB texts as ce_ladder_r32.py; one query at a time (batch of 32 pairs),
FP32, max_length 7999, one warmup query then the mean over five queries, on one GPU.
"""
import argparse
import json
import sys
import time
from pathlib import Path

SRC = Path('/encore/runs/eval_0916/quality_source_1789487068')
sys.path.insert(0, str(SRC))
from common import ROOT, text_prefix  # noqa: E402

CAMPAIGN = Path('/encore/runs/eval_0916/quality_campaign_1789487160')
R32 = Path('/encore/runs/r32_sweep_0922/bitsweep')
ARM = {'nq': 'fresh_nq', 'hotpotqa': 'fresh_hotpotqa', 'msmarco': 'fresh_msmarco', 'fever': 'fresh_fever',
       'climate-fever': 'fresh_climate-fever', 'dbpedia': 'fresh_dbpedia'}
SELECTED_P = {'nq': 128, 'hotpotqa': 128, 'msmarco': 64, 'fever': 128, 'climate-fever': 64, 'dbpedia': 128}
MODELS = {'17m': 'cross-encoder/ettin-reranker-17m-v1',
          '150m': 'cross-encoder/ettin-reranker-150m-v1',
          '400m': 'cross-encoder/ettin-reranker-400m-v1'}
R = 32
TIMING_QUERIES = 5


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('dataset')
    ap.add_argument('output', type=Path)
    a = ap.parse_args()
    a.output.mkdir(parents=True, exist_ok=True)
    import numpy as np
    import torch
    from sentence_transformers import CrossEncoder
    torch.backends.cuda.matmul.allow_tf32 = False
    max_length = json.loads((SRC / 'PLAN.json').read_text())['scorer']['max_length']
    prepared = CAMPAIGN / ARM[a.dataset] / 'sweep_prepared'
    qids = json.loads((prepared / 'query_ids.json').read_text())
    qtext = json.loads((prepared / 'query_texts.json').read_text())
    cands = json.loads((R32 / a.dataset / 'R32_candidates.json').read_text())
    config = [c for c in cands['configs'] if c['name'] == f'strict_cap1.5__saq_b2__p{SELECTED_P[a.dataset]}'][0]
    timed = qids[:TIMING_QUERIES + 1]
    routed = {q: config['routed'][q][:R] for q in timed}
    wanted = {d for docs in routed.values() for d in docs}
    sys.path.insert(0, str(ROOT / 'encbench'))
    from bench import data
    texts = {did: text_prefix(text) for _, did, text in data.iter_docs(a.dataset) if did in wanted}
    assert wanted == texts.keys()
    gpu = torch.cuda.get_device_name(0)
    result = dict(dataset=a.dataset, p=SELECTED_P[a.dataset], R=R, gpu=gpu, max_length=max_length, dtype='torch.float32', models={})
    for tag, model_id in MODELS.items():
        ce = CrossEncoder(model_id, device='cuda:0', max_length=max_length)
        ce.model.eval()
        times = []
        with torch.no_grad():
            for qi, q in enumerate(timed):
                batch = [(qtext[q], texts[d]) for d in routed[q]]
                torch.cuda.synchronize()
                t1 = time.perf_counter()
                ce.predict(batch, batch_size=R, show_progress_bar=False)
                torch.cuda.synchronize()
                dt = time.perf_counter() - t1
                if qi > 0:
                    times.append(dt)
        result['models'][tag] = dict(model=model_id, gpu_seconds_per_query_R32=float(np.mean(times)), values=times)
        print(json.dumps(dict(dataset=a.dataset, model=tag, gpu_s_per_query=round(float(np.mean(times)), 4))), flush=True)
        del ce
        torch.cuda.empty_cache()
    (a.output / 'gpu_timing.json').write_text(json.dumps(result, indent=1))
    (a.output / 'GPU_COMPLETE.json').write_text(json.dumps(dict(status='PASS', dataset=a.dataset, finished=time.time())))


if __name__ == '__main__':
    main()
