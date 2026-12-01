import argparse
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import shutil
import time


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(8 << 20), b''):
            h.update(block)
    return h.hexdigest()


def save(path, value):
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(value, indent=2))
    tmp.replace(path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('dataset')
    ap.add_argument('output', type=Path)
    ap.add_argument('--limit', type=int)
    args = ap.parse_args()
    import numpy as np
    import torch
    from safetensors import safe_open
    from sentence_transformers import SentenceTransformer

    args.output.mkdir(parents=True, exist_ok=False)
    source = Path('/encore/runs/campaign_0915/quality') / args.dataset
    snapshot = Path('/encore/base/hf_cache/hub/models--lightonai--DenseOn/snapshots/cb9947ebccb33862d24e3c7ca2edb25e51acd887')
    manifest = json.loads((source / 'input_manifest.json').read_text())
    count = args.limit or manifest['N']
    assert count <= manifest['N']
    torch.set_num_threads(4)
    torch.manual_seed(20260916)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision('highest')
    model = SentenceTransformer(str(snapshot), device='cuda:0', trust_remote_code=False)
    model.float().eval()
    assert {p.dtype for p in model.parameters()} == {torch.float32}
    assert model.max_seq_length == 512 and model.prompts['document'] == 'document: '
    assert model.prompts['query'] == 'query: '
    sd = model[0].auto_model.state_dict()
    with safe_open(snapshot / 'model.safetensors', framework='pt', device='cpu') as f:
        assert set(f.keys()) == set(sd), (set(f.keys()) - set(sd), set(sd) - set(f.keys()))
        for key in f.keys():
            assert torch.equal(f.get_tensor(key).float(), sd[key].float().cpu()), key
    metadata = dict(dataset=args.dataset, N=count, full_N=manifest['N'], gate=bool(args.limit),
                    snapshot=str(snapshot), checkpoint_sha256=sha(snapshot/'model.safetensors'),
                    source_manifest_sha256=sha(source/'input_manifest.json'),
                    source_corpus=manifest['corpus_path'], source_corpus_sha256=manifest['corpus_sha256'],
                    output_dtype='float32', model_dtype='torch.float32', autocast=False, tf32=False,
                    max_seq_length=512, pooling='CLS', normalize_embeddings=True, batch_size=64,
                    prompts=model.prompts, checkpoint_all_tensors_equal=True,
                    versions={k:importlib.metadata.version(k) for k in ['torch','transformers','sentence-transformers']},
                    script_sha256=sha(__file__), started=time.time(), chunks=[])
    save(args.output/'IDENTITY.json', {k:v for k,v in metadata.items() if k!='chunks'})
    ids = json.loads((source/'doc_ids.json').read_text())
    qids = json.loads((source/'query_ids.json').read_text())
    texts = json.loads((source/'query_texts.json').read_text())

    def encode(values, prompt):
        with torch.inference_mode(), torch.autocast('cuda', enabled=False):
            v = model.encode(values, prompt_name=prompt, batch_size=64, convert_to_numpy=True,
                             normalize_embeddings=True, show_progress_bar=False)
        assert v.dtype == np.float32 and v.shape == (len(values),768)
        assert np.isfinite(v).all() and np.max(np.abs(np.linalg.norm(v,axis=1)-1)) < 1e-5
        return v

    query = encode([texts[q] for q in qids], 'query')
    np.save(args.output/'queries.npy', query)
    metadata['queries_sha256'] = sha(args.output/'queries.npy')
    metadata['query_max_abs_difference_from_old'] = float(np.max(np.abs(query-np.load(source/'queries.npy'))))
    docs, done = [], 0
    corpus_hash = hashlib.sha256()

    def flush():
        nonlocal done
        assert shutil.disk_usage(args.output).free > (100 << 30), 'Disk headroom below 100 GiB'
        v = encode(docs, 'document')
        index = len(metadata['chunks'])
        path = args.output/f'emb_{index:06d}.npy'
        np.save(path, v)
        if index == 0:
            old = np.load(manifest['chunks'][0]['path'], mmap_mode='r')[:len(v)].astype(np.float32)
            old /= np.linalg.norm(old,axis=1,keepdims=True)
            cosine = np.sum(old*v,axis=1)
            rounded = v.astype(np.float16).astype(np.float32)
            metadata['precision_control'] = dict(mean_cosine_with_old=float(cosine.mean()),
                min_cosine_with_old=float(cosine.min()), max_fp16_rounding_error=float(np.abs(v-rounded).max()),
                components_changed_by_fp16=int(np.count_nonzero(v!=rounded)), sample_docs=len(v))
            assert float(cosine.mean()) > .995, metadata['precision_control']
            assert np.count_nonzero(v!=rounded) > 0
        done += len(docs)
        metadata['chunks'].append(dict(path=str(path), rows=len(docs), bytes=path.stat().st_size, sha256=sha(path)))
        save(args.output/'STATUS.json',dict(phase='encoding',pid=os.getpid(),done=done,N=count,
                                          docs_per_second=done/(time.time()-metadata['started']),updated=time.time()))
        save(args.output/'CHUNKS.json', metadata['chunks'])
        print(json.dumps(dict(done=done,N=count,chunk=index)),flush=True)
        docs.clear()

    with Path(manifest['corpus_path']).open('rb') as f:
        for row, line in enumerate(f):
            if row >= count:
                break
            corpus_hash.update(line)
            item = json.loads(line)
            assert item['i'] == row and item['id'] == ids[row]
            docs.append(item['t'])
            if len(docs) == 25000:
                flush()
        if docs:
            flush()
    assert done == count
    if not args.limit:
        assert corpus_hash.hexdigest() == manifest['corpus_sha256']
    metadata.update(finished=time.time(), encoded_rows=done, input_bytes_sha256=corpus_hash.hexdigest(),
                    gpu_peak_allocated_bytes=torch.cuda.max_memory_allocated(), status='PASS')
    save(args.output/'COMPLETE.json', metadata)
    save(args.output/'STATUS.json',dict(phase='complete',done=done,N=count,updated=time.time()))


if __name__ == '__main__':
    main()
