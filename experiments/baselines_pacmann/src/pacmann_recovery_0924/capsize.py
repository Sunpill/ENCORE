"""What per-partition allowance would a balanced (hashed) placement need? Arithmetic over the
real degree-32 neighbour lists, to size the cost of record completeness against the shipped
contiguous-range placement."""
import numpy as np
G = np.load('/encore/runs/pacmann_pca192_0923/inputs/pacmann_documents_2681468_192_32_graph.npy', mmap_mode='r')
N, M = G.shape
PN, PS = 16, (N + 15) // 16
rng = np.random.default_rng(1)
B = 8000  # one full 400-query run's worth of batch calls
V = rng.integers(0, N, size=(B, 3))
batches = [np.concatenate([np.asarray(G[v]) for v in row]) for row in V]

for name, key in (('contiguous range (shipped)', lambda b: b // PS),
                  ('hashed / balanced', lambda b: (b * np.uint64(2654435761)) % PN)):
    maxload = np.array([int(np.bincount(key(b.astype(np.uint64)), minlength=PN).max()) for b in batches])
    tot = sum(len(b) for b in batches)
    print('%-28s maxload mean %5.1f  p99 %3d  max %3d  cap for 100%% over %d batches = %d'
          % (name, maxload.mean(), np.percentile(maxload, 99), maxload.max(), B, maxload.max()))
    for cap in (6, 12, 16, 20, 24, 32, 96):
        ser = sum(int(np.minimum(np.bincount(key(b.astype(np.uint64)), minlength=PN), cap).sum()) for b in batches)
        print('    cap %3d -> served %.4f  (cost %.2fx the published per-batch comm)' % (cap, ser / tot, cap / 6))
