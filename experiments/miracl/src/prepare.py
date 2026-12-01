"""The rotated inputs of the published prepare step (quality_source prepare_fp32.py) for MIRACL-en: population mean and
covariance of the normalized FP32 embeddings in float64, eigenbasis in decreasing variance (pca.npz, variance.f32),
vectors_pca.f32 and queries_pca.f32 = x @ basis, and the exhaustive FP32 top 256 per query (the reference row). Streams the
chunks twice instead of holding the 101 GB matrix. usage: prepare.py ROOT"""
import hashlib, json, sys, time
from pathlib import Path

import numpy as np
import torch

CHUNK = 25000


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(8 << 20), b""):
            h.update(block)
    return h.hexdigest()


def save(path, value):
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(value, ensure_ascii=False))
    tmp.replace(path)


def main():
    root = Path(sys.argv[1])
    data, emb, out = root / "data", root / "emb", root / "prepared"
    out.mkdir(exist_ok=True)
    if (out / "PREPARED.json").exists():
        print("already done"); return
    torch.backends.cuda.matmul.allow_tf32 = False
    t0 = time.time()
    log = lambda **k: print(json.dumps(dict(elapsed=round(time.time() - t0), **k)), flush=True)
    n = json.loads((data / "CONVERT.json").read_text())["N"]
    ids = json.loads((data / "doc_ids.json").read_text())
    qids = json.loads((data / "query_ids.json").read_text())
    chunks = -(-n // CHUNK)
    for c in range(chunks):
        meta = json.loads((emb / f"emb_{c:06d}.ok").read_text())
        assert meta["rows"] == min(CHUNK, n - c * CHUNK)

    def block(c):
        x = np.load(emb / f"emb_{c:06d}.npy")
        assert x.dtype == np.float32 and x.shape[1] == 768
        x /= np.linalg.norm(x, axis=1, keepdims=True)
        return torch.from_numpy(x).cuda()

    q = np.load(emb / "queries.npy").astype(np.float32)
    q /= np.linalg.norm(q, axis=1, keepdims=True)
    qt = torch.from_numpy(q).cuda()
    sum_x = torch.zeros(768, dtype=torch.float64, device="cuda")
    sum_xx = torch.zeros((768, 768), dtype=torch.float64, device="cuda")
    best_s = torch.full((len(qids), 256), -torch.inf, device="cuda")
    best_r = torch.zeros((len(qids), 256), dtype=torch.int64, device="cuda")
    for c in range(chunks):
        b = block(c)
        b64 = b.double()
        sum_x += b64.sum(0)
        sum_xx += b64.T @ b64
        s, r = torch.topk(qt @ b.T, 256, dim=1)
        s, i = torch.topk(torch.cat([best_s, s], 1), 256, dim=1)
        best_r = torch.gather(torch.cat([best_r, r + c * CHUNK], 1), 1, i)
        best_s = s
        if c % 200 == 0:
            log(pass1=c, of=chunks)
    mean = sum_x / n
    cov = sum_xx / n - mean[:, None] @ mean[None, :]
    values, basis = torch.linalg.eigh((cov + cov.T) / 2)
    basis = basis.flip(1).float().contiguous()
    variance = values.flip(0).clamp(min=0).float().cpu().numpy()
    orthogonal_error = float((basis.T @ basis - torch.eye(768, device="cuda")).abs().max())
    assert orthogonal_error < 1e-5
    np.savez(out / "pca.npz", basis=basis.cpu().numpy(), mean=mean.cpu().numpy(), variance=variance)
    variance.tofile(out / "variance.f32")
    np.save(out / "queries.npy", q)
    (qt @ basis).cpu().numpy().tofile(out / "queries_pca.f32")
    exhaustive = {}
    for qi, qid in enumerate(qids):
        pairs = sorted(zip(best_s[qi].cpu().tolist(), best_r[qi].cpu().tolist()), key=lambda t: (-t[0], t[1]))
        exhaustive[qid] = [ids[r] for _, r in pairs]
    save(out / "exhaustive_fp32_top256.json", exhaustive)
    log(phase="pca_and_exhaustive")

    with (out / "vectors_pca.f32.tmp").open("wb") as f:
        for c in range(chunks):
            b = block(c)
            if c == 0:
                d2 = ((b[:32] - qt[0]) ** 2).sum(1)
                rotated = (((b[:32] - qt[0]) @ basis) ** 2).sum(1)
                distance_error = float((d2 - rotated).abs().max())
                assert distance_error < 1e-5
            (b @ basis).cpu().numpy().tofile(f)
            if c % 200 == 0:
                log(pass2=c, of=chunks)
    (out / "vectors_pca.f32.tmp").rename(out / "vectors_pca.f32")
    assert (out / "vectors_pca.f32").stat().st_size == n * 768 * 4
    for name in ("doc_ids.json", "query_ids.json", "query_texts.json", "qrels.json"):
        if not (out / name).exists():
            (out / name).symlink_to(data / name)
    save(out / "PREPARED.json", dict(N=n, NQ=len(qids), D=768, orthogonal_error=orthogonal_error, distance_error=distance_error,
                                     pca="full768 population covariance of the normalized FP32 embeddings",
                                     variance_sha256=sha(out / "variance.f32"), seconds=time.time() - t0))
    log(phase="done")


if __name__ == "__main__":
    main()
