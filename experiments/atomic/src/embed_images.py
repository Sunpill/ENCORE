"""Embed AToMiC images with the jina-clip-v2 image tower (bf16, Matryoshka 768, L2-normalized), the computation of its
encode_image (model.get_preprocess(), get_image_features, truncate, normalize) with WebP decoding and preprocessing in
DataLoader workers. Worker k of n takes shards i with i % n == k; one output part per shard.
An image that fails to decode is embedded as a black image and listed in DONE_k.json.
usage: embed_images.py K N OUTDIR [--check]"""
import io, json, shutil, sys, time
from pathlib import Path
import numpy as np, torch
import pyarrow.parquet as pq
from PIL import Image
from transformers import AutoModel
from common import ROW_STRIDE, SHARDS, SNAP

FLOOR = 20 << 30
BATCH = 64


def sdpa_forward(self, x, rel_pos_bias=None, attn_mask=None):
    """The EVA Attention.forward of jina-clip-implementation with its no-xformers branch (explicit softmax(q k^T) v)
    computed by torch's scaled_dot_product_attention; the same function, a fused kernel."""
    if self.relative_position_bias_table is not None or rel_pos_bias is not None or attn_mask is not None:
        return self._naive_forward(x, rel_pos_bias, attn_mask)
    f = torch.nn.functional
    b, n, _ = x.shape
    if self.subln:
        q = f.linear(input=x, weight=self.q_proj.weight, bias=self.q_bias).reshape(b, n, self.num_heads, -1).permute(0, 2, 1, 3)
        k = f.linear(input=x, weight=self.k_proj.weight, bias=None).reshape(b, n, self.num_heads, -1).permute(0, 2, 1, 3)
        v = f.linear(input=x, weight=self.v_proj.weight, bias=self.v_bias).reshape(b, n, self.num_heads, -1).permute(0, 2, 1, 3)
    else:
        qkv_bias = None
        if self.q_bias is not None:
            qkv_bias = torch.cat((self.q_bias, torch.zeros_like(self.v_bias, requires_grad=False), self.v_bias))
        qkv = f.linear(input=x, weight=self.qkv.weight, bias=qkv_bias).reshape(b, n, 3, self.num_heads, -1).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
    if self.rope:
        q = torch.cat((q[:, :, :1, :], self.rope(q[:, :, 1:, :])), -2).type_as(v)
        k = torch.cat((k[:, :, :1, :], self.rope(k[:, :, 1:, :])), -2).type_as(v)
    x = f.scaled_dot_product_attention(q, k, v, scale=self.scale).transpose(1, 2).reshape(b, n, -1)
    return self.proj_drop(self.proj(self.inner_attn_ln(x)))


def fuse_attention(model):
    import types
    patched = 0
    for mod in model.vision_model.modules():
        if type(mod).__name__ == "Attention" and hasattr(mod, "rope") and not mod.xattn:
            mod._naive_forward = mod.forward
            mod.forward = types.MethodType(sdpa_forward, mod)
            patched += 1
    return patched


class Shard(torch.utils.data.Dataset):
    def __init__(self, blobs, proc):
        self.blobs, self.proc = blobs, proc

    def __len__(self):
        return len(self.blobs)

    def __getitem__(self, i):
        try:
            img, bad = Image.open(io.BytesIO(self.blobs[i])).convert("RGB"), 0
        except Exception:
            img, bad = Image.new("RGB", (512, 512)), 1
        return self.proc([img])["pixel_values"][0], bad


def main():
    k, n, out = int(sys.argv[1]), int(sys.argv[2]), Path(sys.argv[3])
    out.mkdir(parents=True, exist_ok=True)
    torch.backends.cuda.matmul.allow_tf32 = False
    m = AutoModel.from_pretrained(SNAP, trust_remote_code=True, torch_dtype=torch.bfloat16).to("cuda").eval()
    proc = m.get_preprocess()
    if "--check" in sys.argv:
        ref_model = AutoModel.from_pretrained(SNAP, trust_remote_code=True, torch_dtype=torch.bfloat16).to("cuda").eval()
    print(json.dumps(dict(fused_attention_modules=fuse_attention(m))), flush=True)
    mine = [i for i in range(len(SHARDS)) if i % n == k]
    t0, docs, failed = time.time(), 0, []
    for si in mine:
        if (out / f"ids_{k:02d}_{si:03d}.json").exists():  # written last, so its shard is complete
            docs += len(json.loads((out / f"ids_{k:02d}_{si:03d}.json").read_text()))
            continue
        t = pq.read_table(SHARDS[si], columns=["image_id", "image"])
        ids = t.column("image_id").to_pylist()
        blobs = [v["bytes"] for v in t.column("image").to_pylist()]
        del t
        loader = torch.utils.data.DataLoader(Shard(blobs, proc), batch_size=BATCH, num_workers=6, prefetch_factor=4)
        embs = []
        with torch.no_grad():
            for b, (pv, bad) in enumerate(loader):
                e = m.get_image_features(pv.to("cuda", dtype=torch.bfloat16))[:, :768].float()
                embs.append(torch.nn.functional.normalize(e, p=2, dim=1).cpu().numpy())
                failed += [ids[b * BATCH + j] for j in np.flatnonzero(bad.numpy())]
        e = np.concatenate(embs)
        assert len(e) == len(ids)
        if "--check" in sys.argv and si == mine[0]:
            ref = np.asarray(ref_model.encode_image([Image.open(io.BytesIO(x)).convert("RGB") for x in blobs[:64]], truncate_dim=768, batch_size=64))
            print(json.dumps(dict(check_vs_unfused_encode_image_max_abs_diff=float(np.abs(ref - e[:64]).max()),
                                  check_min_cos=float(((ref * e[:64]).sum(1) / np.linalg.norm(ref, axis=1)).min()))), flush=True)  # encode_image normalizes in bf16, norms 1 +- 0.0025
            del ref_model
            torch.cuda.empty_cache()
        while shutil.disk_usage(out).free < FLOOR:
            print("waiting for disk", flush=True); time.sleep(60)
        np.save(out / f"tmp_emb_{k:02d}_{si:03d}.npy", e.astype(np.float16))
        (out / f"tmp_emb_{k:02d}_{si:03d}.npy").rename(out / f"emb_{k:02d}_{si:03d}.npy")
        np.save(out / f"rows_{k:02d}_{si:03d}.npy", si * ROW_STRIDE + np.arange(len(ids), dtype=np.int64))
        (out / f"tmp_ids_{k:02d}_{si:03d}.json").write_text(json.dumps(ids))
        (out / f"tmp_ids_{k:02d}_{si:03d}.json").rename(out / f"ids_{k:02d}_{si:03d}.json")
        docs += len(ids)
        print(json.dumps(dict(worker=k, shard=si, docs=docs, failed=len(failed), sec=round(time.time() - t0),
                              img_per_s=round(docs / (time.time() - t0), 1))), flush=True)
    (out / f"DONE_{k:02d}.json").write_text(json.dumps(dict(worker=k, of=n, shards=mine, docs=docs, failed=failed,
                                                         sec=round(time.time() - t0), dtype="bf16", truncate_dim=768)))


if __name__ == "__main__":
    main()
