"""Shared constants and helpers for the ColBERTv2 three-build job (colbert_x3_0930)."""
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

ROOT = Path('/encore/runs/colbert_x3_0930')
SRC = ROOT / 'src'
PUB = SRC / 'published'
PIR = SRC / 'pir'
WORK = ROOT / 'work'
RESULTS = ROOT / 'results'
LOGS = ROOT / 'logs'
GIB = 1 << 30
FLOOR_GIB = 80
SEEDS = {1: 20260915, 2: 20260916, 3: 20260917}
DATASETS = ['nq', 'climate-fever', 'fever', 'hotpotqa', 'dbpedia', 'msmarco']
DATA = Path('/encore/base/encbench/data')
RUNS_ROOT = Path('/encore/runs')
NATIVE = RUNS_ROOT / 'campaign_0915/native_colbertv2_20260915_221131'
QUERY_DIR = RUNS_ROOT / 'campaign_0915/quality/protocol_aligned/datasets'
PUBLISHED_INDEX = {d: NATIVE / 'quality_run_1789479563' / d / 'index' for d in DATASETS}
# the NQ search ran on the recovery copy, which is the one that owns the inverted files
PUBLISHED_INDEX['nq'] = RUNS_ROOT / 'eval_0916/native_quality_recovery_1789489041/nq/index'
PUBLISHED_RESULTS = {d: RUNS_ROOT / 'eval_0916/fast_native_parallel_run_1789555608/completed'
                     / d / 'search/RESULTS.json' for d in DATASETS}
GPU_UUID = {5: 'GPU-5f7b28a5-501a-06c6-f0c2-8deef48d2abe',
            6: 'GPU-224a38c7-fbb9-b46a-e2a0-1ecc8926c528',
            7: 'GPU-4ed2b07d-8b87-040c-7d41-069f56a7e760'}
CONFIGS = ['b1_p2_r256', 'b1_p2_r8192', 'b2_p2_r256', 'b2_p2_r8192']


def sha(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(1 << 22), b''):
            h.update(block)
    return h.hexdigest()


def sha_bytes(data):
    return hashlib.sha256(data).hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def save(path, value):
    path = Path(path)
    temp = path.with_name(path.name + f'.tmp.{os.getpid()}')
    temp.write_text(json.dumps(value, indent=2, allow_nan=False))
    os.replace(temp, path)


def free_gib(path=ROOT):
    return shutil.disk_usage(path).free / GIB


def assert_floor(path=ROOT):
    free = free_gib(path)
    if free < FLOOR_GIB:
        raise RuntimeError(f'free space {free:.1f} GiB is below the {FLOOR_GIB} GiB floor; not writing')
    return free


def doc_maxlen(dataset):
    return 180 if dataset == 'msmarco' else 300


def query_maxlen(dataset):
    return 64 if dataset == 'climate-fever' else 32


def gpu_placement(out=None, tag='gpu'):
    """Where did CUDA actually put this process. GPU 4 is skipped by CUDA so indices cannot be trusted."""
    want = os.environ.get('CUDA_VISIBLE_DEVICES', '')
    rows = subprocess.run(['nvidia-smi', '--query-compute-apps=gpu_uuid,pid', '--format=csv,noheader'],
                          capture_output=True, text=True).stdout.splitlines()
    mine = [r.strip() for r in rows if r.strip().endswith(', ' + str(os.getpid()))]
    record = dict(requested=want, pid=os.getpid(), rows=mine, time=time.time())
    ok = bool(mine) and want in set(GPU_UUID.values()) and all(r.startswith(want + ',') for r in mine)
    record['ok'] = ok
    if out is not None:
        save(Path(out) / f'GPU_PLACEMENT_{tag}_{os.getpid()}.json', record)
    print(json.dumps(record), flush=True)
    if not ok:
        print('GPU placement is not the requested card; exiting', flush=True)
        os._exit(3)
    return record


def numerics(threads=4):
    import faiss
    import torch
    torch.set_num_threads(threads)
    faiss.omp_set_num_threads(threads)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False


def published_modules():
    sys.path.insert(0, str(PUB))
    import build_native_index
    import native_common
    assert Path(build_native_index.__file__).parent == PUB
    assert Path(native_common.__file__).parent == PUB
    return build_native_index, native_common
