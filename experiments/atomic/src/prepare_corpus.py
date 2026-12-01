"""Corpus side of prepare_fp32.py for AToMiC images, as the Wiki6M prepare_corpus.py: corpus order (global row order,
first occurrence of each image id), full-rank population-covariance PCA rotation (float64 sums, eigh, descending, applied
uncentered), vectors_pca.f32, variance.f32, and queries_pca.f32 for the query set."""
import time
import numpy as np, torch
from common import CORPUS, QSET, QSETS, load_x16_all, save, sha


def main():
    CORPUS.mkdir(parents=True, exist_ok=True)
    torch.backends.cuda.matmul.allow_tf32 = False
    x16, rows, ids = load_x16_all()
    order = np.argsort(rows, kind="stable")
    seen, keep = set(), []
    for i in order:
        if ids[i] not in seen:
            seen.add(ids[i]); keep.append(i)
    keep = np.asarray(keep, dtype=np.int64)
    n = len(keep)
    np.save(CORPUS / "keep.npy", keep)
    np.save(CORPUS / "rows_kept.npy", rows[keep])
    save(CORPUS / "doc_ids.json", [ids[i] for i in keep])
    np.save(CORPUS / "global_row_ids.npy", np.arange(n, dtype=np.uint32))

    x = x16[keep].astype(np.float32)
    del x16
    x /= np.linalg.norm(x, axis=1, keepdims=True)
    sum_x = torch.zeros(768, dtype=torch.float64, device="cuda")
    sum_xx = torch.zeros((768, 768), dtype=torch.float64, device="cuda")
    for s in range(0, n, 16384):
        b = torch.from_numpy(x[s:s + 16384]).cuda().double()
        sum_x += b.sum(0); sum_xx += b.T @ b
    mean = sum_x / n
    cov = sum_xx / n - mean[:, None] @ mean[None, :]
    values, basis = torch.linalg.eigh((cov + cov.T) / 2)
    basis = basis.flip(1).float().contiguous()
    variance = values.flip(0).clamp(min=0).float().cpu().numpy()
    orth = float((basis.T @ basis - torch.eye(768, device="cuda")).abs().max())
    np.savez(CORPUS / "pca.npz", basis=basis.cpu().numpy(), mean=mean.cpu().numpy(), variance=variance)
    variance.tofile(CORPUS / "variance.f32")
    with (CORPUS / "vectors_pca.f32").open("wb") as f:
        for s in range(0, n, 16384):
            (torch.from_numpy(x[s:s + 16384]).cuda() @ basis).cpu().numpy().tofile(f)
    q = np.load(QSETS / QSET / "queries.npy")
    (torch.from_numpy(q).cuda() @ basis).cpu().numpy().tofile(QSETS / QSET / "queries_pca.f32")
    save(CORPUS / "prepared.done.json", dict(N=n, embedded_rows=len(rows), duplicate_ids_dropped=len(rows) - n,
                                            orthogonal_error=orth, variance_top8=variance[:8].tolist(),
                                            vectors_pca_bytes=(CORPUS / "vectors_pca.f32").stat().st_size,
                                            pca_sha256=sha(CORPUS / "pca.npz"), finished=time.time()))
    print("corpus prepared", n, len(rows) - n, orth, flush=True)


if __name__ == "__main__":
    main()
