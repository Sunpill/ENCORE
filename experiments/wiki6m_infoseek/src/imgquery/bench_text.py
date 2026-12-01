import gzip, json, sys, time
import numpy as np, torch
from transformers import AutoModel

SNAP = "/encore/base/hf_cache/hub/models--jinaai--jina-clip-v2/snapshots/e10d47f5691d0454a0fb5d13f46f2199b74cb436"


def record(o):
    return (o["wikipedia_title"] + " " + o["wikipedia_content"]).encode("utf-8")[:2048].decode("utf-8", "ignore")


texts = []
with gzip.open(sys.argv[1], "rt", encoding="utf-8") as f:
    for line in f:
        texts.append(record(json.loads(line)))
        if len(texts) == 2048:
            break

out = {}
for name, dtype in [("fp32", torch.float32), ("bf16", torch.bfloat16)]:
    m = AutoModel.from_pretrained(SNAP, trust_remote_code=True, torch_dtype=dtype).to("cuda").eval()
    with torch.no_grad():
        m.encode_text(texts[:64], truncate_dim=768, batch_size=64)
        torch.cuda.synchronize(); t = time.time()
        e = m.encode_text(texts, truncate_dim=768, batch_size=64)
        torch.cuda.synchronize()
    out[name] = np.asarray(e, dtype=np.float32)
    print(name, "docs/s", round(len(texts) / (time.time() - t), 1), "peak GB", round(torch.cuda.max_memory_allocated() / 2**30, 2), flush=True)
    del m; torch.cuda.empty_cache()
a, b = out["fp32"], out["bf16"]
a /= np.linalg.norm(a, axis=1, keepdims=True); b /= np.linalg.norm(b, axis=1, keepdims=True)
cos = (a * b).sum(1)
print("fp32 vs bf16 cosine min/mean", cos.min(), cos.mean())
s32, s16 = a[:200] @ a.T, b[:200] @ b.T
top32, top16 = np.argsort(-s32, 1)[:, :10], np.argsort(-s16, 1)[:, :10]
print("top10 overlap (doc-doc)", np.mean([len(set(x) & set(y)) / 10 for x, y in zip(top32, top16)]))
lens = [len(t.encode()) for t in texts]
print("record bytes mean/median", np.mean(lens), np.median(lens))
