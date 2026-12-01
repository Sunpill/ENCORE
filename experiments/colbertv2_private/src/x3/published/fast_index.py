from pathlib import Path
import time

import numpy as np
import torch


def byte_lookup(weights, bits):
    packed = np.arange(256, dtype=np.uint8)[:, None]
    unpacked = np.unpackbits(packed, axis=1, bitorder='big')
    labels = (unpacked.reshape(256, 8 // bits, bits) * (1 << np.arange(bits))).sum(2)
    return weights[labels]


def norm128_numpy_order(vectors):
    # NumPy's contiguous float32 reduction uses eight accumulators for 128 values.
    squared = vectors * vectors
    groups = squared.reshape(-1, 16, 8)
    sums = groups[:, 0, :]
    for i in range(1, 16):
        sums = sums + groups[:, i, :]
    left = (sums[:, 0] + sums[:, 1]) + (sums[:, 2] + sums[:, 3])
    right = (sums[:, 4] + sums[:, 5]) + (sums[:, 6] + sums[:, 7])
    return torch.sqrt(left + right)[:, None]


class FastIndex:
    def __init__(self, original_index, bits, device='cuda:0', mode='cpu_exact'):
        assert bits in (1, 2)
        assert mode in ('cpu_exact', 'gpu_decode')
        started = time.time()
        self.original = original_index
        self.bits, self.device, self.mode = bits, device, mode
        self.lookup = byte_lookup(self.codec[f'weights_b{bits}'], bits)
        total = int(self.offsets[-1])
        if mode == 'cpu_exact':
            self.flat_codes = np.empty(total, dtype=np.uint32)
            self.flat_residuals = np.empty((total, 16 * bits), dtype=np.uint8)
            for i, codes in enumerate(self.original.codes):
                start, end = self.token_starts[i:i + 2]
                self.flat_codes[start:end] = codes
                self.flat_residuals[start:end] = self.original.residuals[bits][i]
        else:
            assert len(self.codec['centroids']) < (1 << 31)
            self.gpu_codes = torch.empty(total, dtype=torch.int32, device=device)
            self.gpu_residuals = torch.empty((total, 16 * bits), dtype=torch.uint8, device=device)
            self.gpu_centroids = torch.tensor(self.codec['centroids'], dtype=torch.float32, device=device)
            self.gpu_lookup = torch.tensor(self.lookup, device=device)
            for i, codes in enumerate(self.original.codes):
                start, end = (int(n) for n in self.token_starts[i:i + 2])
                self.gpu_codes[start:end].copy_(torch.from_numpy(np.array(codes).view(np.int32)))
                self.gpu_residuals[start:end].copy_(torch.from_numpy(np.array(self.original.residuals[bits][i])))
            torch.cuda.synchronize(device)
        self.load_seconds = time.time() - started
        self.compressed_bytes = total * (4 + 16 * bits)

    def __getattr__(self, name):
        return getattr(self.original, name)

    def invert(self):
        # This worker must never create or replace a source-index artifact.
        assert (Path(self.path) / 'INVERT_COMPLETE.json').is_file()
        self.original.invert()

    def fetch(self, token_ids, bits):
        assert bits == self.bits
        if self.mode == 'gpu_decode':
            return self.fetch_tensor(token_ids, bits).cpu().numpy()
        ids = np.asarray(token_ids, dtype=np.int64)
        codes, packed = self.flat_codes[ids], self.flat_residuals[ids]
        residual = self.lookup[packed].reshape(len(ids), 128)
        vectors = self.codec['centroids'][codes].astype(np.float32) + residual
        return vectors / np.linalg.norm(vectors, axis=1, keepdims=True)

    @torch.inference_mode()
    def fetch_tensor(self, token_ids, bits):
        assert bits == self.bits
        if self.mode == 'cpu_exact':
            return torch.as_tensor(self.fetch(token_ids, bits), device=self.device)
        ids = torch.as_tensor(np.asarray(token_ids, dtype=np.int64), device=self.device)
        codes = self.gpu_codes[ids].long()
        packed = self.gpu_residuals[ids].long()
        vectors = self.gpu_centroids[codes] + self.gpu_lookup[packed].reshape(len(ids), 128)
        return vectors / norm128_numpy_order(vectors)


def build_fast_index(original_module, path, bits, device='cuda:0', mode='cpu_exact'):
    index = FastIndex(original_module.Index(path), bits, device, mode)
    index.invert()
    return index


@torch.inference_mode()
def maxsim(index, query, tokens, pids, bits):
    query_gpu = torch.as_tensor(query, device=index.device, dtype=torch.float32)
    scores = torch.full((len(pids), len(query)), -torch.inf, device=index.device)
    # Keep original GEMM batch shapes: changing them can change float32 ties.
    for start in range(0, len(tokens), 32768):
        subset = tokens[start:start + 32768]
        token_pids = index.token_pids(subset)
        local_pids = np.searchsorted(pids, token_pids)
        assert np.array_equal(pids[local_pids], token_pids)
        embeddings = index.fetch_tensor(subset, bits)
        similarities = embeddings @ query_gpu.T
        target = torch.as_tensor(local_pids, device=index.device)[:, None].expand(-1, len(query))
        scores.scatter_reduce_(0, target, similarities, reduce='amax', include_self=True)
    reduced = scores.sum(1).cpu().numpy()
    assert np.isfinite(reduced).all()
    return reduced
