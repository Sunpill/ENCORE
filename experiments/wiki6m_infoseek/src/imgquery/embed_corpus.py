"""Embed Wiki6M records with the jina-clip-v2 text tower (bf16, Matryoshka 768, L2-normalized).
record = (title + " " + content) cut to a 2,048-byte UTF-8 prefix, the same text Stage 2 returns.
Worker k of n takes lines i with i % n == k. usage: embed_corpus.py GZ K N OUTDIR"""
import gzip, json, shutil, sys, time
from pathlib import Path
import numpy as np, torch
from transformers import AutoModel

SNAP = "/encore/base/hf_cache/hub/models--jinaai--jina-clip-v2/snapshots/e10d47f5691d0454a0fb5d13f46f2199b74cb436"
PART = 250_000
FLOOR = 32 << 30  # the MS MARCO job stops itself below 25 GiB


def record(o):
    return (o["wikipedia_title"] + " " + o["wikipedia_content"]).encode("utf-8")[:2048].decode("utf-8", "ignore")


def main():
    gz, k, n, out = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), Path(sys.argv[4])
    out.mkdir(parents=True, exist_ok=True)
    m = AutoModel.from_pretrained(SNAP, trust_remote_code=True, torch_dtype=torch.bfloat16).to("cuda").eval()
    rows, ids, texts, part, total, t0 = [], [], [], 0, 0, time.time()

    def flush():
        nonlocal rows, ids, texts, part
        with torch.no_grad():
            e = np.asarray(m.encode_text(texts, truncate_dim=768, batch_size=64), dtype=np.float32)
        e /= np.linalg.norm(e, axis=1, keepdims=True)
        while shutil.disk_usage(out).free < FLOOR:
            print("waiting for disk", flush=True); time.sleep(60)
        np.save(out / f"emb_{k:02d}_{part:03d}.npy", e.astype(np.float16))
        np.save(out / f"rows_{k:02d}_{part:03d}.npy", np.asarray(rows, dtype=np.int64))
        (out / f"ids_{k:02d}_{part:03d}.json").write_text(json.dumps(ids))
        print(json.dumps(dict(worker=k, part=part, docs=len(rows), done=sum_done + len(rows), sec=round(time.time() - t0))), flush=True)
        part += 1
        rows, ids, texts = [], [], []

    sum_done = 0
    with gzip.open(gz, "rt", encoding="utf-8") as f:
        for i, line in enumerate(f):
            total += 1
            if i % n != k:
                continue
            o = json.loads(line)
            rows.append(i); ids.append(o["wikidata_id"]); texts.append(record(o))
            if len(rows) == PART:
                n_part = len(rows); flush(); sum_done += n_part
    if rows:
        n_part = len(rows); flush(); sum_done += n_part
    (out / f"DONE_{k:02d}.json").write_text(json.dumps(dict(worker=k, of=n, docs=sum_done, lines=total, parts=part,
                                                         sec=round(time.time() - t0), dtype="bf16", truncate_dim=768)))


if __name__ == "__main__":
    main()
