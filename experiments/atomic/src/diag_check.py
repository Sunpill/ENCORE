"""Where does the embed --check gap (min cos 0.9976 against encode_image) come from? 64 images of shard 0 through
(a) our batch path, fused attention; (b) our batch path, naive attention; (c) encode_image, naive; (d) encode_image, fused;
(e) our preprocessing fed in encode_image's order. usage: diag_check.py"""
import io, json
import numpy as np, torch
import pyarrow.parquet as pq
from PIL import Image
from transformers import AutoModel
from common import SHARDS, SNAP
from embed_images import Shard, fuse_attention

torch.backends.cuda.matmul.allow_tf32 = False
blobs = [v["bytes"] for v in pq.read_table(SHARDS[0], columns=["image"]).column("image").to_pylist()[:64]]
imgs = [Image.open(io.BytesIO(x)).convert("RGB") for x in blobs]


def ours(m, order=None):
    pv = torch.stack([Shard(blobs, m.get_preprocess())[i][0] for i in range(64)])
    idx = np.arange(64) if order is None else order
    with torch.no_grad():
        e = m.get_image_features(pv[idx].to("cuda", dtype=torch.bfloat16))[:, :768].float()
    e = torch.nn.functional.normalize(e, dim=1).cpu().numpy()
    out = np.empty_like(e); out[idx] = e
    return out, pv


m = AutoModel.from_pretrained(SNAP, trust_remote_code=True, torch_dtype=torch.bfloat16).to("cuda").eval()
r = {}
r["b_ours_naive"], pv = ours(m)
r["c_encode_naive"] = np.asarray(m.encode_image(imgs, truncate_dim=768, batch_size=64))
batch = m.get_preprocess()(imgs)
pvb = batch.pixel_values if hasattr(batch, "pixel_values") else batch["pixel_values"]
order = np.argsort([-len(str(i)) for i in imgs])
r["e_ours_encode_order"], _ = ours(m, order)
fuse_attention(m)
r["a_ours_fused"], _ = ours(m)
r["d_encode_fused"] = np.asarray(m.encode_image(imgs, truncate_dim=768, batch_size=64))
out = dict(pixel_max_abs_diff_single_vs_batch_preprocess=float((pv - pvb.cpu().float()).abs().max()),
           pixel_dtype_batch=str(pvb.dtype), pixel_dtype_ours=str(pv.dtype))
keys = sorted(r)
for x in keys:
    nrm = np.linalg.norm(r[x], axis=1)
    out[f"norm {x}"] = [round(float(nrm.min()), 6), round(float(nrm.max()), 6)]
for i, x in enumerate(keys):
    for y in keys[i + 1:]:
        dot = (r[x] * r[y]).sum(1)
        cos = dot / np.linalg.norm(r[x], axis=1) / np.linalg.norm(r[y], axis=1)
        out[f"min dot / min cos {x} vs {y}"] = [round(float(dot.min()), 6), round(float(cos.min()), 6)]
print(json.dumps(out, indent=1), flush=True)
