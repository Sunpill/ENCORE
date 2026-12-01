"""Sharded multi-GPU corpus encoding.

The parent spawns one worker subprocess per GPU (this module with --worker).
Docs (all of docs_ordered.jsonl, or a subset given by an .npy of doc indices) are cut
into fixed chunks of --chunk-docs; worker w encodes chunks with c % n_workers == w.
Each finished chunk is written atomically with a .done marker, so a killed job resumes
by re-encoding only unfinished chunks.

Chunk files in out_dir:
  li:    toks_{c:06d}.npy fp16 (sum_tokens, dim), lens_{c:06d}.npy int32 (n_docs,)
  dense: emb_{c:06d}.npy  fp16 (n_docs, dim)
  done_{c:06d}            marker
  meta_worker{w}.json     throughput + peak gpu mem, written at worker exit
"""
import argparse
import glob
import json
import os
import subprocess
import sys
import time

import numpy as np

from . import registry
from .util import BASE, atomic_write_json

CHUNK_DOCS = 25000


def n_chunks_for(n_items: int, chunk_docs: int) -> int:
    return (n_items + chunk_docs - 1) // chunk_docs


def spawn_workers(enc_key, dataset, out_dir, revision, gpus, chunk_docs,
                  subset_file=None, log=None, throttle=False, max_ahead=16):
    os.makedirs(out_dir, exist_ok=True)
    if throttle:
        with open(os.path.join(out_dir, "consumed.txt"), "w") as f:
            f.write("-1")
    procs = []
    for w, g in enumerate(gpus):
        env = dict(os.environ)
        parent_cvd = os.environ.get("CUDA_VISIBLE_DEVICES")
        if parent_cvd:
            vis = parent_cvd.split(",")
            env["CUDA_VISIBLE_DEVICES"] = vis[g % len(vis)]
        else:
            env["CUDA_VISIBLE_DEVICES"] = str(g)
        env["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
        cmd = [sys.executable, "-u", "-m", "bench.encwork", "--worker",
               "--enc", enc_key, "--dataset", dataset, "--out", out_dir,
               "--revision", revision or "", "--rank", str(w),
               "--n-workers", str(len(gpus)), "--chunk-docs", str(chunk_docs)]
        if subset_file:
            cmd += ["--subset", subset_file]
        if throttle:
            cmd += ["--throttle", "--max-ahead", str(max_ahead)]
        lf = open(os.path.join(out_dir, f"worker{w}.log"), "a")
        p = subprocess.Popen(cmd, env=env, cwd=BASE, stdout=lf, stderr=subprocess.STDOUT)
        p._logfile = lf
        procs.append(p)
        if log:
            log.info(f"worker {w} on gpu {g} pid {p.pid}")
    return procs


def iter_ready_chunks(out_dir, n_chunks, procs, role, delete_after=False, poll_s=5):
    """Yield (c, arrays...) in chunk order as done markers appear."""
    for c in range(n_chunks):
        marker = os.path.join(out_dir, f"done_{c:06d}")
        while not os.path.exists(marker):
            for w, p in enumerate(procs):
                if p.poll() not in (None, 0):
                    tail = ""
                    try:
                        with open(os.path.join(out_dir, f"worker{w}.log")) as f:
                            tail = "".join(f.readlines()[-30:])
                    except OSError:
                        pass
                    raise RuntimeError(f"encode worker {w} died rc={p.returncode}\n{tail}")
            time.sleep(poll_s)
        if role == "li":
            toks = np.load(os.path.join(out_dir, f"toks_{c:06d}.npy"))
            lens = np.load(os.path.join(out_dir, f"lens_{c:06d}.npy"))
            yield c, toks, lens
        else:
            yield c, np.load(os.path.join(out_dir, f"emb_{c:06d}.npy"))
        if delete_after:
            for pat in (f"toks_{c:06d}.npy", f"lens_{c:06d}.npy", f"emb_{c:06d}.npy",
                        f"done_{c:06d}"):
                fp = os.path.join(out_dir, pat)
                if os.path.exists(fp):
                    os.remove(fp)
            with open(os.path.join(out_dir, "consumed.txt.tmp"), "w") as f:
                f.write(str(c))
            os.replace(os.path.join(out_dir, "consumed.txt.tmp"),
                       os.path.join(out_dir, "consumed.txt"))


def wait_workers(procs):
    for w, p in enumerate(procs):
        rc = p.wait()
        p._logfile.close()
        if rc != 0:
            raise RuntimeError(f"encode worker {w} exited rc={rc}")


def encode_done(out_dir, n_chunks):
    """True only if markers AND data files exist (consumed chunks delete both)."""
    for c in range(n_chunks):
        if not os.path.exists(os.path.join(out_dir, f"done_{c:06d}")):
            return False
        if not (os.path.exists(os.path.join(out_dir, f"toks_{c:06d}.npy"))
                or os.path.exists(os.path.join(out_dir, f"emb_{c:06d}.npy"))):
            return False
    return True


def worker_metas(out_dir):
    metas = []
    for fp in sorted(glob.glob(os.path.join(out_dir, "meta_worker*.json"))):
        with open(fp) as f:
            metas.append(json.load(f))
    return metas


# ------------------------------ worker side ------------------------------

def load_li_model(spec, revision, device):
    from pylate import models
    kw = {}
    if "query_length" in spec:
        kw["query_length"] = spec["query_length"]
    if "document_length" in spec:
        kw["document_length"] = spec["document_length"]
    m = models.ColBERT(model_name_or_path=spec["hf"], revision=revision or None,
                       device=device, **kw)
    return m


class XTREncoder:
    """google/xtr-base-en: T5 encoder + per-token 128-d projection + L2 norm.

    Refuses to run without the projection layer (a 768-d 'XTR' is not XTR).
    No query expansion; query maxlen 64, doc maxlen 256 (chosen, recorded in registry).
    """

    def __init__(self, spec, revision, device):
        import torch
        from huggingface_hub import hf_hub_download, list_repo_files
        from transformers import AutoTokenizer, T5EncoderModel
        files = list_repo_files(spec["hf"], revision=revision or None)
        dense_file = next((f for f in files if f.startswith("2_Dense/")
                           and (f.endswith(".safetensors") or f.endswith(".bin"))), None)
        if dense_file is None:
            raise RuntimeError(f"xtr: no 2_Dense projection in repo files: {files}")
        self.tok = AutoTokenizer.from_pretrained(spec["hf"], revision=revision or None)
        self.model = T5EncoderModel.from_pretrained(
            spec["hf"], revision=revision or None).to(device).eval()
        p = hf_hub_download(spec["hf"], dense_file, revision=revision or None)
        if p.endswith(".safetensors"):
            from safetensors.torch import load_file
            sd = load_file(p)
        else:
            sd = torch.load(p, map_location="cpu")
        wkey = next(k for k in sd if k.endswith("weight"))
        self.proj = torch.nn.Linear(sd[wkey].shape[1], sd[wkey].shape[0],
                                    bias=any(k.endswith("bias") for k in sd))
        self.proj.weight.data = sd[wkey]
        if self.proj.bias is not None:
            bkey = next(k for k in sd if k.endswith("bias"))
            self.proj.bias.data = sd[bkey]
        self.proj = self.proj.to(device).eval()
        self.device = device
        self.q_len = spec.get("query_length", 64)
        self.d_len = spec.get("document_length", 256)

    def encode(self, texts, is_query, batch_size):
        import torch
        maxlen = self.q_len if is_query else self.d_len
        out = []
        with torch.inference_mode():
            for i in range(0, len(texts), batch_size):
                b = self.tok(texts[i:i + batch_size], padding=True, truncation=True,
                             max_length=maxlen, return_tensors="pt").to(self.device)
                h = self.model(**b).last_hidden_state
                h = self.proj(h)
                h = torch.nn.functional.normalize(h, dim=-1)
                mask = b["attention_mask"].bool()
                for j in range(h.shape[0]):
                    out.append(h[j][mask[j]].float().cpu().numpy())
        return out


def adaptive(enc_fn, batch0):
    """Call enc_fn(texts, batch); halve batch on CUDA OOM (persistent)."""
    import torch
    state = {"bs": batch0}

    def run(texts):
        while True:
            try:
                return enc_fn(texts, state["bs"])
            except torch.OutOfMemoryError:
                torch.cuda.empty_cache()
                if state["bs"] <= 4:
                    raise
                state["bs"] //= 2
                print(f"CUDA OOM: batch -> {state['bs']}")
    return run


def worker_main(args):
    import torch
    spec = registry.ENCODERS[args.enc]
    t0 = time.time()
    device = "cuda:0" if torch.cuda.is_available() else "cpu"

    if spec["role"] == "li":
        if spec.get("arch") == "xtr":
            model = XTREncoder(spec, args.revision, device)
            enc = adaptive(lambda texts, bs: model.encode(
                texts, is_query=False, batch_size=bs), 256)
        else:
            model = load_li_model(spec, args.revision, device)
            # models trained with text prompts (e.g. ColBERT-Zero) ship them in
            # config but pylate only applies them when prompt_name is passed
            dp = (getattr(model, "prompts", None) or {}).get("document") or None
            print(f"li doc prompt in effect: {dp!r}")
            enc = adaptive(lambda texts, bs: model.encode(
                texts, is_query=False, batch_size=bs, show_progress_bar=False,
                convert_to_numpy=True,
                **({"prompt_name": "document"} if dp else {})), 64)
    else:
        from sentence_transformers import SentenceTransformer
        model = SentenceTransformer(spec["hf"], revision=args.revision or None,
                                    device=device, trust_remote_code=False)
        prompts = model.prompts or {}
        # ST>=5 pre-populates empty "query"/"document" prompt slots; an empty
        # string must not shadow the registry prefix
        d_prefix = (prompts.get("document") or prompts.get("passage")
                    or spec.get("d_prefix", ""))
        if spec.get("d_prefix") and d_prefix != spec["d_prefix"]:
            print(f"NOTE doc prefix from model config {d_prefix!r} != registry "
                  f"{spec.get('d_prefix')!r}; using model config")
        enc = adaptive(lambda texts, bs: model.encode(
            texts, prompt=d_prefix or None, batch_size=bs, show_progress_bar=False,
            convert_to_numpy=True, normalize_embeddings=True), 128)
        print(f"doc prefix in effect: {d_prefix!r}")

    from .data import DATA
    subset = np.load(args.subset) if args.subset else None
    n_done_docs = 0
    n_done_tokens = 0

    def flush(c, ids_buf, txt_buf):
        nonlocal n_done_docs, n_done_tokens
        marker = os.path.join(args.out, f"done_{c:06d}")
        if os.path.exists(marker):
            return
        while args.throttle:
            try:
                with open(os.path.join(args.out, "consumed.txt")) as f:
                    consumed = int(f.read().strip())
            except (OSError, ValueError):
                consumed = -1
            if c - consumed <= args.max_ahead:
                break
            time.sleep(5)
        embs = enc(txt_buf)
        if spec["role"] == "li":
            lens = np.array([e.shape[0] for e in embs], dtype=np.int32)
            toks = (np.concatenate(embs, 0) if embs else
                    np.zeros((0, 128), np.float32)).astype(np.float16)
            np.save(os.path.join(args.out, f"toks_{c:06d}.npy.tmp.npy"), toks)
            os.replace(os.path.join(args.out, f"toks_{c:06d}.npy.tmp.npy"),
                       os.path.join(args.out, f"toks_{c:06d}.npy"))
            np.save(os.path.join(args.out, f"lens_{c:06d}.npy.tmp.npy"), lens)
            os.replace(os.path.join(args.out, f"lens_{c:06d}.npy.tmp.npy"),
                       os.path.join(args.out, f"lens_{c:06d}.npy"))
            n_done_tokens += int(lens.sum())
        else:
            emb = np.asarray(embs).astype(np.float16)
            np.save(os.path.join(args.out, f"emb_{c:06d}.npy.tmp.npy"), emb)
            os.replace(os.path.join(args.out, f"emb_{c:06d}.npy.tmp.npy"),
                       os.path.join(args.out, f"emb_{c:06d}.npy"))
        with open(marker + ".tmp", "w") as f:
            f.write(str(len(ids_buf)))
        os.replace(marker + ".tmp", marker)
        n_done_docs += len(ids_buf)
        print(f"chunk {c}: {len(ids_buf)} docs "
              f"({n_done_docs / max(time.time() - t0, 1):.1f} docs/s cumulative)")

    subset_set = set(subset.tolist()) if subset is not None else None
    pos = -1
    cur_chunk, ids_buf, txt_buf = None, [], []
    with open(os.path.join(DATA, args.dataset, "docs_ordered.jsonl")) as f:
        for line in f:
            d = json.loads(line)
            if subset_set is not None and d["i"] not in subset_set:
                continue
            pos += 1
            c = pos // args.chunk_docs
            if c % args.n_workers != args.rank:
                continue
            if cur_chunk is None:
                cur_chunk = c
            if c != cur_chunk:
                flush(cur_chunk, ids_buf, txt_buf)
                cur_chunk, ids_buf, txt_buf = c, [], []
            ids_buf.append(d["id"])
            txt_buf.append(d["t"])
    if cur_chunk is not None and ids_buf:
        flush(cur_chunk, ids_buf, txt_buf)

    peak_gpu = torch.cuda.max_memory_allocated() / 1e9 if torch.cuda.is_available() else 0
    atomic_write_json(os.path.join(args.out, f"meta_worker{args.rank}.json"), dict(
        rank=args.rank, docs=n_done_docs, tokens=n_done_tokens,
        wall_s=round(time.time() - t0, 1), peak_gpu_gb=round(peak_gpu, 2)))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--worker", action="store_true")
    ap.add_argument("--enc"), ap.add_argument("--dataset"), ap.add_argument("--out")
    ap.add_argument("--revision", default="")
    ap.add_argument("--rank", type=int), ap.add_argument("--n-workers", type=int)
    ap.add_argument("--chunk-docs", type=int, default=25000)
    ap.add_argument("--subset", default=None)
    ap.add_argument("--throttle", action="store_true")
    ap.add_argument("--max-ahead", type=int, default=16)
    a = ap.parse_args()
    assert a.worker
    worker_main(a)
