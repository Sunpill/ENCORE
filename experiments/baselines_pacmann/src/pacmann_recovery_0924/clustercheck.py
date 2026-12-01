"""Independent check that the drop is a placement problem: how clustered are the degree-32
neighbour lists in id space, given that batch-PIR partitions are contiguous id ranges?"""
import numpy as np
G = np.load('/encore/runs/pacmann_pca192_0923/inputs/pacmann_documents_2681468_192_32_graph.npy', mmap_mode='r')
print('graph', G.shape, G.dtype)
N, M = G.shape
PN, PS = 16, (N + 15) // 16
rng = np.random.default_rng(0)
cap = 96 // PN

def served(batches):
    tot = ser = 0
    for b in batches:
        load = np.bincount(b // PS, minlength=PN)
        tot += len(b); ser += int(np.minimum(load, cap).sum())
    return ser, tot

# real batches: three vertices' neighbour lists, as the walk issues them
V = rng.integers(0, N, size=(4000, 3))
real = [np.concatenate([np.asarray(G[v]) for v in row]) for row in V]
s, t = served(real)
print('real graph neighbours   : served %d / %d = %.4f' % (s, t, s / t))

# control: 96 uniformly random ids
unif = [rng.integers(0, N, size=96) for _ in range(4000)]
s, t = served(unif)
print('uniform random ids      : served %d / %d = %.4f' % (s, t, s / t))

# how many of a vertex's 32 neighbours share its own partition
v = rng.integers(0, N, size=20000)
same = np.array([int((np.asarray(G[x]) // PS == x // PS).sum()) for x in v])
print('neighbours in own partition: mean %.2f / 32 (uniform would be %.2f)' % (same.mean(), 32 / PN))
# max partition load over real batches
ml = max(int(np.bincount(b // PS, minlength=PN).max()) for b in real)
print('max partition load over 4000 real batches:', ml, 'of 96')
