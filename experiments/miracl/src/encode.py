"""DenseOn FP32 embeddings of MIRACL-en with the published encoder settings (eval_0916 encoder_full_source
encode_fp32.py): snapshot cb9947eb, model.float(), no autocast, no TF32, max_seq_length 512, prompts 'document: ' and
'query: ', normalized, batch 64, chunks of 25,000 rows. Any number of workers (one per GPU) scan the corpus and each takes
the next chunk nobody holds (claims/NNNNNN with the holder's pid; a dead holder's claim is taken over), so a worker can join
or stop at any time; a chunk is done when emb_NNNNNN.ok exists, so a restart resumes. The first worker also encodes the
queries. usage: encode.py ROOT WORKER        (run with CUDA_VISIBLE_DEVICES set to one GPU)"""
import hashlib, importlib.metadata, json, os, shutil, sys, time
from pathlib import Path

import numpy as np
import torch
from safetensors import safe_open
from sentence_transformers import SentenceTransformer

SNAPSHOT = Path("/encore/base/hf_cache/hub/models--lightonai--DenseOn/snapshots/cb9947ebccb33862d24e3c7ca2edb25e51acd887")
CHUNK = 25000
FLOOR = 30 << 30


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(8 << 20), b""):
            h.update(block)
    return h.hexdigest()


def save(path, value):
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(value, indent=1))
    tmp.replace(path)


def claim(claims, name):
    d = claims / name
    try:
        d.mkdir()
    except FileExistsError:
        try:
            os.kill(int((d / "pid").read_text()), 0)
            return False
        except (FileNotFoundError, ValueError, ProcessLookupError):
            pass
    (d / "pid").write_text(str(os.getpid()))
    return True


def main():
    root, worker = Path(sys.argv[1]), sys.argv[2]
    data, out, claims = root / "data", root / "emb", root / "emb" / "claims"
    claims.mkdir(parents=True, exist_ok=True)
    n = json.loads((data / "CONVERT.json").read_text())["N"]
    chunks = -(-n // CHUNK)

    torch.set_num_threads(4)
    torch.manual_seed(20260916)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")
    gpu = "GPU-" + str(torch.cuda.get_device_properties(0).uuid)
    assert torch.cuda.device_count() == 1 and gpu == os.environ["EXPECT_GPU_UUID"], (gpu, os.environ.get("EXPECT_GPU_UUID"))
    model = SentenceTransformer(str(SNAPSHOT), device="cuda:0", trust_remote_code=False)
    model.float().eval()
    assert {p.dtype for p in model.parameters()} == {torch.float32}
    assert model.max_seq_length == 512 and model.prompts["document"] == "document: " and model.prompts["query"] == "query: "
    sd = model[0].auto_model.state_dict()
    with safe_open(SNAPSHOT / "model.safetensors", framework="pt", device="cpu") as f:
        assert set(f.keys()) == set(sd)
        for key in f.keys():
            assert torch.equal(f.get_tensor(key).float(), sd[key].float().cpu()), key
    identity = dict(snapshot=str(SNAPSHOT), checkpoint_sha256=sha(SNAPSHOT / "model.safetensors"), output_dtype="float32",
                    model_dtype="torch.float32", autocast=False, tf32=False, max_seq_length=512, pooling="CLS",
                    normalize_embeddings=True, batch_size=64, prompts=model.prompts, checkpoint_all_tensors_equal=True,
                    versions={k: importlib.metadata.version(k) for k in ["torch", "transformers", "sentence-transformers"]},
                    script_sha256=sha(__file__), chunk_rows=CHUNK, gpu_uuid=gpu, gpu_name=torch.cuda.get_device_name(0))
    save(out / f"IDENTITY_worker{worker}.json", identity)

    def encode(values, prompt):
        with torch.inference_mode(), torch.autocast("cuda", enabled=False):
            v = model.encode(values, prompt_name=prompt, batch_size=64, convert_to_numpy=True,
                             normalize_embeddings=True, show_progress_bar=False)
        assert v.dtype == np.float32 and v.shape == (len(values), 768)
        assert np.isfinite(v).all() and np.max(np.abs(np.linalg.norm(v, axis=1) - 1)) < 1e-5
        return v

    if not (out / "queries.ok").exists() and claim(claims, "queries"):
        qids = json.loads((data / "query_ids.json").read_text())
        texts = json.loads((data / "query_texts.json").read_text())
        np.save(out / "queries.npy", encode([texts[q] for q in qids], "query"))
        save(out / "queries.ok", dict(NQ=len(qids), sha256=sha(out / "queries.npy")))

    started, done, mine = time.time(), 0, False
    docs = []
    with (data / "docs_ordered.jsonl").open("rb") as f:
        for row, line in enumerate(f):
            c = row // CHUNK
            if row % CHUNK == 0:
                mine = not (out / f"emb_{c:06d}.ok").exists() and claim(claims, f"{c:06d}")
            if not mine:
                continue
            item = json.loads(line)
            assert item["i"] == row
            docs.append(item["t"])
            if len(docs) == min(CHUNK, n - c * CHUNK):
                assert shutil.disk_usage(out).free > FLOOR, "free space below 30 GiB"
                v = encode(docs, "document")
                if c == 0:
                    assert np.count_nonzero(v != v.astype(np.float16).astype(np.float32)) > 0
                path = out / f"emb_{c:06d}.npy"
                np.save(out / f"tmp_{c:06d}.npy", v)
                (out / f"tmp_{c:06d}.npy").replace(path)
                save(out / f"emb_{c:06d}.ok", dict(rows=len(docs), bytes=path.stat().st_size, sha256=sha(path), worker=worker))
                done += len(docs)
                docs.clear()
                total = len(list(out.glob("emb_*.ok")))
                save(out / f"STATUS_worker{worker}.json", dict(pid=os.getpid(), chunks_done_all=total, chunks=chunks,
                                                                docs_this_worker=done, docs_per_second=done / (time.time() - started),
                                                                updated=time.time()))
                print(json.dumps(dict(chunk=c, done=done, per_s=round(done / (time.time() - started), 1), all=total)), flush=True)
    print("worker done", worker, flush=True)


if __name__ == "__main__":
    main()
