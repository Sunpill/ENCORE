"""Throughput and agreement of the fused-attention image tower against the unfused one on 1,024 images of shard 0.
usage: bench_embed.py"""
import io, json, time
import numpy as np, torch
import pyarrow.parquet as pq
from PIL import Image
from transformers import AutoModel
from common import SHARDS, SNAP
from embed_images import Shard, fuse_attention

blobs = [v["bytes"] for v in pq.read_table(SHARDS[0], columns=["image"]).column("image").to_pylist()[:1024]]
out = {}
for fused in (False, True):
    m = AutoModel.from_pretrained(SNAP, trust_remote_code=True, torch_dtype=torch.bfloat16).to("cuda").eval()
    if fused:
        out["patched"] = fuse_attention(m)
    loader = torch.utils.data.DataLoader(Shard(blobs, m.get_preprocess()), batch_size=64, num_workers=6)
    embs, t0 = [], None
    with torch.no_grad():
        for i, (pv, _) in enumerate(loader):
            if i == 1:
                torch.cuda.synchronize(); t0 = time.time()
            e = m.get_image_features(pv.to("cuda", dtype=torch.bfloat16))[:, :768].float()
            embs.append(torch.nn.functional.normalize(e, dim=1).cpu().numpy())
    torch.cuda.synchronize()
    out["fused" if fused else "naive"] = dict(img_per_s=round(960 / (time.time() - t0), 1), peak_gib=round(torch.cuda.max_memory_allocated() / 2**30, 1))
    out["e_fused" if fused else "e_naive"] = np.concatenate(embs)
    del m; torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
cos = (out.pop("e_naive") * out.pop("e_fused")).sum(1)
out.update(min_cos=float(cos.min()), mean_cos=float(cos.mean()))
print(json.dumps(out), flush=True)
