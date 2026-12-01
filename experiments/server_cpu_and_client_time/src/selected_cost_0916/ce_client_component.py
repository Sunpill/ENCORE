import argparse
import hashlib
import json
import os
from pathlib import Path
import time


REVISIONS = {
    '17m': '9e4aa35321a6dd1a43ca313f500c4b4f7cfb5cc6',
    '150m': '025501c4e0f9bbeb4c5b198318e0089ff061cc14',
    '400m': '5dca36282a5d85f368d2544002513a29159b4c9e',
}
HISTORICAL_CPU_SOURCE_SHA256 = '815094600ff0e350cecf9dda94f710ba0ec712d94a8876954a619426399b557d'


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as source:
        for block in iter(lambda: source.read(1 << 20), b''):
            digest.update(block)
    return digest.hexdigest()


def unpack_texts(text_records, count, record_bytes=2048):
    if isinstance(text_records, bytes):
        assert len(text_records) == count * record_bytes
        records = [text_records[i * record_bytes:(i + 1) * record_bytes] for i in range(count)]
    else:
        records = list(text_records)
        assert len(records) == count and all(isinstance(x, bytes) and len(x) == record_bytes for x in records)
    return [record.rstrip(b'\0').decode('utf-8', errors='strict') for record in records]


class CrossEncoderClient:
    def __init__(self, model_size='17m', batch_size=32, snapshot=None):
        os.environ.update(HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1', TOKENIZERS_PARALLELISM='false',
                          OMP_NUM_THREADS='4', MKL_NUM_THREADS='4', OPENBLAS_NUM_THREADS='4')
        import torch
        import sentence_transformers
        from sentence_transformers import CrossEncoder

        torch.set_num_threads(4)
        if torch.get_num_interop_threads() != 1:
            torch.set_num_interop_threads(1)
        affinity = sorted(os.sched_getaffinity(0))
        assert len(affinity) == 4, 'Launch the client with exactly four assigned CPU cores'
        revision = REVISIONS[model_size]
        model_name = f'cross-encoder/ettin-reranker-{model_size}-v1'
        cache = Path('/encore/base/hf_cache/hub')
        snapshot = Path(snapshot) if snapshot else cache / ('models--' + model_name.replace('/', '--')) / 'snapshots' / revision
        assert snapshot.name == revision and (snapshot / 'config.json').is_file()
        model_hashes = {str(p.relative_to(snapshot)): sha(p) for p in sorted(snapshot.rglob('*')) if p.is_file()}
        started = time.perf_counter()
        self.ce = CrossEncoder(str(snapshot), device='cpu', max_length=7999)
        load_s = time.perf_counter() - started
        assert self.ce.max_length == self.ce.tokenizer.model_max_length == 7999
        assert str(next(self.ce.model.parameters()).dtype) == 'torch.float32'
        self.batch_size = batch_size
        self.metadata = dict(model=model_name, revision=revision, snapshot=str(snapshot), model_files_sha256=model_hashes,
            max_length=7999, device='cpu', dtype='float32', threads=4, cpu_affinity=affinity, batch_size=batch_size,
            torch=torch.__version__, sentence_transformers=sentence_transformers.__version__, load_s=load_s,
            source_sha256=sha(__file__), historical_cpu_source_sha256=HISTORICAL_CPU_SOURCE_SHA256,
            scope='Same pinned historical CE checkpoint and ce.predict path; newly recovered 2048-byte text records. No cached scores.',
            timing_scope='Model load and checkpoint hashing are setup; rank total includes decode, tokenization, inference, ranking and output hashes.')

    def rank(self, query_text, doc_ids, text_records, record_bytes=2048, genuine_doc_ids=None):
        import numpy as np
        import resource

        started = time.perf_counter()
        ids = [int(pid) for pid in doc_ids]
        assert len(ids) == len(set(ids)) and all(pid >= 0 for pid in ids)
        assert record_bytes == 2048 and isinstance(query_text, str)
        texts = unpack_texts(text_records, len(ids), record_bytes)
        genuine = set(ids) if genuine_doc_ids is None else set(map(int, genuine_doc_ids))
        assert genuine.issubset(ids)
        pairs = [(query_text, text) for text in texts]
        decoded = time.perf_counter()
        scores = np.asarray(self.ce.predict(pairs, batch_size=self.batch_size, show_progress_bar=False), dtype=np.float32).reshape(-1) if pairs else np.empty(0, np.float32)
        predicted = time.perf_counter()
        assert len(scores) == len(ids) and np.isfinite(scores).all()
        order = sorted((i for i, pid in enumerate(ids) if pid in genuine), key=lambda i: (-float(scores[i]), ids[i]))
        top = order[:10]
        ranked = time.perf_counter()
        result = dict(top10=[ids[i] for i in top], top10_scores=[float(scores[i]) for i in top],
            all_ids=ids, all_scores=scores.tolist(), genuine_count=len(genuine), scored_count=len(ids),
            decode_and_pairs_s=decoded-started, predict_s=predicted-decoded, ranking_s=ranked-predicted,
            tokenize_s=None, inference_s=None, prediction_scope='ce.predict includes tokenization, model inference and score conversion; no fabricated split.',
            query_text_sha256=hashlib.sha256(query_text.encode('utf-8')).hexdigest(),
            text_sha256=[hashlib.sha256(text.encode('utf-8')).hexdigest() for text in texts],
            raw_records_sha256=hashlib.sha256(text_records if isinstance(text_records, bytes) else b''.join(text_records)).hexdigest(),
            scores_sha256=hashlib.sha256(scores.astype('<f4').tobytes()).hexdigest(),
            process_peak_RSS_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
            rss_scope='Cumulative current Python process high-water RSS; shared model/query runtime included, separate crypto helper/server excluded.',
            tie_rule='descending float32 CE score, then ascending global document row ID', provenance=self.metadata)
        result['total_s'] = time.perf_counter() - started
        return result


def small_test(client):
    import numpy as np

    query = 'Who wrote Pride and Prejudice?'
    texts = ['Pride and Prejudice was written by Jane Austen.', 'The Pacific Ocean is the largest ocean on Earth.',
             'Pride and Prejudice was written by Jane Austen.']
    payload = b''.join(text.encode().ljust(2048, b'\0') for text in texts)
    result = client.rank(query, [8, 4, 2], payload)
    reference = np.asarray(client.ce.predict([(query, text) for text in texts], batch_size=client.batch_size, show_progress_bar=False), np.float32)
    assert np.array_equal(reference, np.asarray(result['all_scores'], np.float32))
    assert reference[0] > reference[1] and reference[0] == reference[2]
    assert result['top10'] == [2, 8, 4]
    masked = client.rank(query, [8, 4, 2], payload, genuine_doc_ids=[8, 4])
    assert masked['top10'] == [8, 4] and masked['scored_count'] == 3
    empty = client.rank(query, [], b'', genuine_doc_ids=[])
    assert empty['top10'] == []
    return dict(status='PASS', sanity_scores=reference.tolist(), exact_ce_predict_equality=True,
                tie_and_dummy_mask_pass=True, empty_pass=True, measured_result=result,
                scope='Small CPU component gate; not a completed PIR retrieval or full-corpus evaluation.')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--self-test', action='store_true', required=True)
    parser.add_argument('--model-size', choices=REVISIONS, default='17m')
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    assert not args.out.exists()
    report = small_test(CrossEncoderClient(model_size=args.model_size))
    args.out.write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')
