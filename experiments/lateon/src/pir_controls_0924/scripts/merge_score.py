"""Merge per-shard top-k hits by MaxSim score and score against the 400-query judgments.

Metric code is character-for-character the same arithmetic as lateon_index_shards.py search mode
and as ce_ladder_r32.py, so LateOn and COURIER SAQ2 numbers are directly comparable.

Payload accounting reproduces the NQ run: each stored token costs nbits*128/8 residual bytes plus
a 4-byte centroid id. That formula returns 4.96 GiB at 1 bit and 8.93 GiB at 2 bits for NQ's
266,464,562 tokens, which is what the NQ row reports; --assert-nq re-checks it.
"""
import argparse, json, math
from pathlib import Path

QUALITY400 = Path('/encore/runs/campaign_0915/quality')
GIB = 1024 ** 3


def payload_bytes(tokens, nbits, dim=128):
    return tokens * (nbits * dim // 8 + 4)


ap = argparse.ArgumentParser()
ap.add_argument('dataset')
ap.add_argument('workdir', type=Path, help='holds hits_b<nbits>_shard_XX.json and shardinfo_b<nbits>_XX.json')
ap.add_argument('out', type=Path)
ap.add_argument('--nbits', type=int, required=True)
ap.add_argument('--shards', type=int, required=True)
ap.add_argument('--k-shard', type=int, default=100)
ap.add_argument('--assert-nq', action='store_true')
a = ap.parse_args()

if a.assert_nq:
    assert round(payload_bytes(266464562, 1) / GIB, 2) == 4.96, payload_bytes(266464562, 1) / GIB
    assert round(payload_bytes(266464562, 2) / GIB, 2) == 8.93, payload_bytes(266464562, 2) / GIB

qids = json.loads((QUALITY400 / a.dataset / 'query_ids.json').read_text())
qrels = json.loads((QUALITY400 / a.dataset / 'qrels.json').read_text())

merged = {q: {} for q in qids}
total_bytes = total_docs = total_tokens = 0
build_seconds = 0.0
for s in range(a.shards):
    info = json.loads((a.workdir / ('shardinfo_b%d_%02d.json' % (a.nbits, s))).read_text())
    total_bytes += info['index_bytes']
    total_docs += info['documents']
    total_tokens += info['tokens']
    build_seconds += info.get('seconds', 0.0)
    hits = json.loads((a.workdir / ('hits_b%d_shard_%02d.json' % (a.nbits, s))).read_text())
    for qid in qids:
        bucket = merged[qid]
        for doc, score in hits[qid]:
            if score > bucket.get(doc, -1e30):
                bucket[doc] = score

weight = [1 / math.log2(i + 2) for i in range(10)]
ndcg = mrr = 0.0
per_query = {}
no_positive = []
for qid in qids:
    ranked = [d for d, _ in sorted(merged[qid].items(), key=lambda kv: (-kv[1], kv[0]))][:10]
    relevant = {d: g for d, g in qrels[qid].items() if g > 0}
    grades = [relevant.get(d, 0) for d in ranked]
    ideal = sum(x * y for x, y in zip(sorted(relevant.values(), reverse=True), weight))
    if ideal == 0:
        no_positive.append(qid)
        value = 0.0
    else:
        value = sum(x * y for x, y in zip(grades, weight)) / ideal
    rr = next((1 / (i + 1) for i, g in enumerate(grades) if g > 0), 0.0)
    per_query[qid] = dict(ndcg_at10=value, mrr_at10=rr)
    ndcg += value
    mrr += rr

pb = payload_bytes(total_tokens, a.nbits)
result = dict(
    dataset=a.dataset, model='lightonai/LateOn', nbits=a.nbits, shards=a.shards,
    k_per_shard=a.k_shard, documents=total_docs, tokens=total_tokens,
    mean_tokens_per_document=total_tokens / total_docs,
    index_bytes=total_bytes, index_gib=total_bytes / GIB,
    index_bytes_per_document=total_bytes / total_docs,
    payload_bytes=pb, payload_gib=pb / GIB,
    payload_formula='tokens * (nbits*128/8 + 4) bytes; residual + 4-byte centroid id',
    build_seconds_sum=build_seconds,
    queries=len(qids), ndcg_at10=ndcg / len(qids), mrr_at10=mrr / len(qids),
    queries_without_positive_qrels=no_positive,
    per_query=per_query,
    scope='sharded PLAID index, one create call per shard; each shard searched separately and the '
          'per-shard top-k merged by MaxSim score; quality on the campaign 400 queries; no PIR '
          'layout or private cost is claimed here',
)
tmp = a.out.with_name(a.out.name + '.tmp')
tmp.write_text(json.dumps(result, indent=2))
tmp.replace(a.out)
print(json.dumps({k: v for k, v in result.items() if k != 'per_query'}, indent=1), flush=True)
