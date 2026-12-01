"""Deployed k-means under system seed s, as the Wiki6M kmeans_img.py: FP16 embeddings, normalize_L2 on the sampled rows,
sample RandomState(s - 1).choice(N, 400000), faiss.Kmeans(768, 4096, niter=20, seed=s, max_points_per_centroid=10000), 4 threads.
usage: kmeans_img.py S"""
import hashlib, sys, time
import faiss, numpy as np
from common import BUILDS, CORPUS, load_x16_all, save


def main():
    s = int(sys.argv[1])
    out = BUILDS / f"s{s}"
    out.mkdir(parents=True, exist_ok=True)
    if (out / "KMEANS.json").exists():
        print("already done", out); return
    faiss.omp_set_num_threads(4)
    t0 = time.time()
    x16, _, _ = load_x16_all()
    keep = np.load(CORPUS / "keep.npy")
    n = len(keep)
    idx = np.random.RandomState(s - 1).choice(n, min(400000, n), False)
    sample = x16[keep[idx]].astype(np.float32)
    del x16
    faiss.normalize_L2(sample)
    t1 = time.time()
    km = faiss.Kmeans(768, 4096, niter=20, seed=s, verbose=False, max_points_per_centroid=10000)
    km.train(sample)
    c = km.centroids.reshape(4096, 768).astype(np.float32)
    np.save(out / "centroids.npy", c)
    save(out / "KMEANS.json", dict(system_seed=s, sample_seed=s - 1, kmeans_seed=s, N=n, training_points=len(idx),
                                   niter=20, L=4096, threads=4, faiss=faiss.__version__,
                                   sample_index_sha256=hashlib.sha256(idx.astype(np.int64).tobytes()).hexdigest(),
                                   centroids_sha256=hashlib.sha256(c.tobytes()).hexdigest(),
                                   obj_final=float(km.obj[-1]) if len(km.obj) else None,
                                   load_s=t1 - t0, train_s=time.time() - t1))
    print("kmeans done", s, time.time() - t0, flush=True)


if __name__ == "__main__":
    main()
