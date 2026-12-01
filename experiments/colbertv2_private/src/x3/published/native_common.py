import hashlib
import json
import os
from pathlib import Path
import string
import time

import numpy as np
import torch


REVISION = 'c1e84128e85ef755c096a95bdb06b47793b13acf'
SNAPSHOT = Path('/encore/base/.cache/huggingface/hub/models--colbert-ir--colbertv2.0/snapshots') / REVISION
DATA = Path('/encore/base/encbench/data')
CAMPAIGN = Path('/encore/runs/campaign_0915')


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


class Encoder:
    def __init__(self, device='cuda:0', doc_maxlen=300, query_maxlen=32):
        from transformers import AutoTokenizer, BertConfig, BertModel
        from safetensors.torch import load_file
        self.device = device
        self.doc_maxlen, self.query_maxlen = doc_maxlen, query_maxlen
        self.tokenizer = AutoTokenizer.from_pretrained(SNAPSHOT, local_files_only=True)
        config = BertConfig.from_pretrained(SNAPSHOT, local_files_only=True)
        config._attn_implementation = 'eager'
        self.bert = BertModel(config)
        weights = load_file(SNAPSHOT / 'model.safetensors')
        bert_weights = {k[5:]: v for k, v in weights.items() if k.startswith('bert.')}
        bert_weights.pop('embeddings.position_ids', None)
        self.bert.load_state_dict(bert_weights, strict=True)
        self.linear = torch.nn.Linear(config.hidden_size, 128, bias=False)
        self.linear.load_state_dict({'weight': weights['linear.weight']}, strict=True)
        self.bert.to(device).eval()
        self.linear.to(device).eval()
        self.punctuation = sorted({self.tokenizer.encode(c, add_special_tokens=False)[0]
                                   for c in string.punctuation})
        self.markers = {True: self.tokenizer.convert_tokens_to_ids('[unused0]'),
                        False: self.tokenizer.convert_tokens_to_ids('[unused1]')}
        assert self.markers == {True: 1, False: 2}

    def tokenize(self, texts, query):
        maximum = self.query_maxlen if query else self.doc_maxlen
        x = self.tokenizer(texts, padding='max_length' if query else 'longest',
                           truncation=True, max_length=maximum - 1, return_tensors='pt')
        ids, attention = x['input_ids'], x['attention_mask']
        marker = torch.full((len(texts), 1), self.markers[query], dtype=ids.dtype)
        ids = torch.cat((ids[:, :1], marker, ids[:, 1:]), 1)
        attention = torch.cat((attention[:, :1], torch.ones_like(marker), attention[:, 1:]), 1)
        if query:
            ids[ids == self.tokenizer.pad_token_id] = self.tokenizer.mask_token_id
        return ids, attention

    @torch.inference_mode()
    def encode(self, texts, query=False):
        ids, attention = self.tokenize(texts, query)
        ids, attention = ids.to(self.device), attention.to(self.device)
        # Official checkpoint inference uses AMP; normalization follows masking in fp32.
        with torch.autocast('cuda', dtype=torch.float16, enabled=str(self.device).startswith('cuda')):
            vectors = self.linear(self.bert(ids, attention_mask=attention)[0])
        keep = ids != self.tokenizer.pad_token_id
        if not query:
            keep &= ~torch.isin(ids, torch.tensor(self.punctuation, device=self.device))
        vectors = torch.nn.functional.normalize(vectors.float() * keep[:, :, None], p=2, dim=-1)
        if query:
            return vectors.cpu().numpy()
        return [v[m].half().cpu().numpy() for v, m in zip(vectors, keep)]

    def identity(self):
        return dict(model='colbert-ir/colbertv2.0', revision=REVISION,
                    snapshot=str(SNAPSHOT), doc_maxlen=self.doc_maxlen,
                    query_maxlen=self.query_maxlen, attend_to_mask_tokens=False,
                    mask_punctuation=True, dim=128, amp='float16', output='doc_fp16_query_fp32',
                    model_sha256={p.name: sha(p) for p in sorted(SNAPSHOT.iterdir()) if p.is_file()})


def pack_residual(residual, cutoffs, nbits):
    labels = np.searchsorted(cutoffs, residual, side='left').astype(np.uint8)
    bits = ((labels[:, :, None] >> np.arange(nbits, dtype=np.uint8)) & 1).reshape(len(labels), -1)
    return np.packbits(bits, axis=1, bitorder='big')


def unpack_residual(packed, weights, nbits):
    bits = np.unpackbits(packed, axis=1, bitorder='big').reshape(len(packed), 128, nbits)
    labels = (bits * (1 << np.arange(nbits))).sum(2)
    return weights[labels]


def decompress(codes, residuals, centroids, weights, nbits):
    vectors = centroids[codes].astype(np.float32) + unpack_residual(residuals, weights, nbits)
    return vectors / np.linalg.norm(vectors, axis=1, keepdims=True)


def metrics(qrels, ranked):
    positive = {d for d, v in qrels.items() if v > 0}
    ideal = sorted(qrels.values(), reverse=True)[:10]
    idcg = sum(v / np.log2(i + 2) for i, v in enumerate(ideal))
    dcg = sum(qrels.get(d, 0) / np.log2(i + 2) for i, d in enumerate(ranked[:10]))
    return dict(ndcg_at10=float(dcg / idcg) if idcg else 0.,
                recall_at10=len(positive.intersection(ranked[:10])) / len(positive) if positive else 0.,
                hit_at10=float(bool(positive.intersection(ranked[:10]))),
                mrr_at10=next((1. / (i + 1) for i, d in enumerate(ranked[:10]) if d in positive), 0.))
