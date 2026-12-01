"""Shared helpers for the LateOn native-codec encode + 64 KiB padded-page PIR layout.

pack_residual / unpack_residual / the codebook recipe are copied verbatim from the ColBERTv2
native pipeline (campaign_0915/.../campaign_source_1789479563/quality/native_common.py) so the
two layouts are produced by the same arithmetic. Only the encoder differs: LateOn is served by
pylate's ColBERT wrapper, which is the exact call that produced the 266,464,562-token control.
"""
import hashlib
import json
import os
import time
from pathlib import Path

import numpy as np

SNAP = next(iter(sorted(Path('/encore/base/hf_cache/hub/models--lightonai--LateOn/snapshots').iterdir())))
DATA = Path('/encore/base/encbench/data')
QUALITY = Path('/encore/runs/campaign_0915/quality')
GIB = 1 << 30

# Control values from lateon_allcorpora_0923/RECORD_ko.md section 6, per dataset.
CONTROLS = {
    'nq': dict(documents=2681468, tokens=266464562, tokens_per_doc=99.3726,
               payload_gib={1: 4.96, 2: 8.93}, index_gib={1: 13.46, 2: 21.41},
               mrr10={1: 54.3728, 2: 56.9421}, ndcg10={1: 59.5986, 2: 61.7294},
               docs_ordered_sha256='f2323f136a13e5289e96e184035c1a93e6d60e718c0cde21ffca291b1c2bf14b'),
    'climate-fever': dict(documents=5416593, tokens=605272834, tokens_per_doc=111.7442,
                          payload_gib={1: 11.27, 2: 20.29}, index_gib={1: 30.53, 2: 48.57},
                          mrr10={1: 44.69, 2: 46.18}, ndcg10={1: 33.37, 2: 34.86},
                          docs_ordered_sha256=None),
}
CONTROL = CONTROLS['nq']


def sha(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(1 << 22), b''):
            h.update(block)
    return h.hexdigest()


def save(path, value):
    path = Path(path)
    temp = path.with_name(path.name + '.tmp')
    temp.write_text(json.dumps(value, indent=2, allow_nan=False))
    os.replace(temp, path)


def status(out, phase, **extra):
    state = dict(phase=phase, time=time.time(), pid=os.getpid(), **extra)
    save(Path(out) / 'STATUS.json', state)
    print(json.dumps(state), flush=True)


def free_gib(path):
    import shutil
    return shutil.disk_usage(path).free / GIB


def pack_residual(residual, cutoffs, nbits):
    labels = np.searchsorted(cutoffs, residual, side='left').astype(np.uint8)
    bits = ((labels[:, :, None] >> np.arange(nbits, dtype=np.uint8)) & 1).reshape(len(labels), -1)
    return np.packbits(bits, axis=1, bitorder='big')


def unpack_residual(packed, weights, nbits):
    bits = np.unpackbits(packed, axis=1, bitorder='big').reshape(len(packed), 128, nbits)
    labels = (bits * (1 << np.arange(nbits))).sum(2)
    return weights[labels]


def lateon_model(device='cuda'):
    """The identical construction used by lateon_allcorpora_0923/scripts/lateon_encode_shard.py."""
    from pylate import models
    model = models.ColBERT(model_name_or_path=str(SNAP), device=device)
    model.eval()
    return model


def model_identity():
    files = {p.name: sha(p) for p in sorted(SNAP.iterdir()) if p.is_file()}
    config = json.loads((SNAP / 'config_sentence_transformers.json').read_text())
    return dict(model='lightonai/LateOn', snapshot=str(SNAP),
                doc_maxlen=config['document_length'], query_maxlen=config['query_length'],
                dim=128, backend='pylate.models.ColBERT', amp='model default',
                output='doc_fp16_query_fp32', config_sentence_transformers=config,
                model_sha256=files)


def corpus_rows(dataset, chunk_docs, keep=None, limit=None):
    """Yield (chunk_index, rows, ids, texts) for whole chunks. keep(c) selects chunks."""
    path = DATA / dataset / 'docs_ordered.jsonl'
    rows, ids, texts, current = [], [], [], None
    with path.open(encoding='utf-8') as f:
        for row, line in enumerate(f):
            if limit is not None and row >= limit:
                break
            c = row // chunk_docs
            if keep is not None and not keep(c):
                continue
            if current is None:
                current = c
            elif c != current:
                yield current, rows, ids, texts
                rows, ids, texts, current = [], [], [], c
            item = json.loads(line)
            assert int(item['i']) == row
            rows.append(row)
            ids.append(item['id'])
            texts.append(item['t'])
    if rows:
        yield current, rows, ids, texts
