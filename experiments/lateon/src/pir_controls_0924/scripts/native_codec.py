"""Codebook + residual codec helpers, copied verbatim from the published ColBERTv2 native
pipeline so the LateOn index is produced by the same arithmetic.

Sources (read-only):
  .../campaign_0915/native_colbertv2_20260915_221131/campaign_source_1789479563/quality/native_common.py
    -> pack_residual, unpack_residual, decompress
  .../campaign_source_1789479563/quality/build_native_index.py
    -> gpu_flat, nearest, the codebook rule and the residual quantile codec
"""
import hashlib
from pathlib import Path

import numpy as np
import faiss


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(1 << 22), b''):
            h.update(block)
    return h.hexdigest()


def gpu_flat(centroids):
    resource = faiss.StandardGpuResources()
    resource.setTempMemory(256 << 20)
    config = faiss.GpuIndexFlatConfig()
    config.device = 0
    config.useFloat16 = True
    index = faiss.GpuIndexFlatIP(resource, 128, config)
    index.add(np.ascontiguousarray(centroids, dtype=np.float32))
    return index, resource


def nearest(index, vectors):
    codes = []
    for start in range(0, len(vectors), 4096):
        _, found = index.search(np.ascontiguousarray(vectors[start:start + 4096], dtype=np.float32), 1)
        codes.append(found[:, 0].astype(np.uint32))
    return np.concatenate(codes)


def pack_residual(residual, cutoffs, nbits):
    labels = np.searchsorted(cutoffs, residual, side='left').astype(np.uint8)
    bits = ((labels[:, :, None] >> np.arange(nbits, dtype=np.uint8)) & 1).reshape(len(labels), -1)
    return np.packbits(bits, axis=1, bitorder='big')


def unpack_residual(packed, weights, nbits):
    bits = np.unpackbits(packed, axis=1, bitorder='big').reshape(len(packed), 128, nbits)
    labels = (bits * (1 << np.arange(nbits))).sum(2)
    return weights[labels]
