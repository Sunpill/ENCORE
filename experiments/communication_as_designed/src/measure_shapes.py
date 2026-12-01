"""Per-search InsPIRe message sizes on every corpus: the K=10 document round, the R=32 text round and the SAQ1/SAQ2 cluster
round at each corpus's selected p, one representative (fullest) PBC bucket per shape, as docround_k10.py and
lowbudget_costs.py measured NQ. Same actor binary, run_case, directory rule and dim0 rule. Text buckets hold the corpus's
real 2 KiB records; cluster buckets hold random bytes of the exact padded record width (message sizes depend only on the
public shape), checked against the real NQ SAQ2 cluster store."""
import gzip, json, math, os, sys, time
from pathlib import Path

import numpy as np

FOLLOWUP = Path('/encore/runs/efficient_followup_0917')
COMMON = Path('/encore/runs/pir_completion_0916')
OLD = Path('/encore/runs/followup_0917')
DATA = Path('/encore/base/encbench/data')
IMG = Path('/encore/runs/imgquery_infoseek_1103')
sys.path.insert(0, str(FOLLOWUP))
sys.path.insert(0, str(COMMON / 'source'))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from warm_cores import run_case, sha  # noqa: E402
from run_inspire_nq_batch import build_directory  # noqa: E402

L = 4096
# N, selected p, SAQ1/SAQ2 entry bytes with ID (codec.json packed_record_bytes_with_ID)
CORPORA = {
    'nq': (2681468, 128, 140, 244),
    'hotpotqa': (5233329, 128, 132, 244),
    'msmarco': (8841823, 64, 132, 244),
    'fever': (5416568, 128, 140, 244),
    'climate-fever': (5416593, 64, 140, 244),
    'dbpedia': (4635922, 128, 132, 236),
    'wiki6m': (6084491, 64, 132, 236),
}


def dim0_of(n, width):
    limbs = (width * 8 + 14) // 15
    target = max(2048, min(n, math.isqrt(n * limbs - 1) + 1))
    return 1 << (target - 1).bit_length()


def fullest(n, batch):
    buckets = (3 * batch + 1) // 2
    dirs = build_directory(n, buckets)
    b = max(range(buckets), key=lambda i: len(dirs[i]))
    return buckets, dirs[b], [int(len(d)) for d in dirs]


def pad(text):
    raw = text.encode('utf-8')[:2048].decode('utf-8', 'ignore').encode('utf-8')
    return raw + bytes(2048 - len(raw))


def text_records(ds, n, wanted):
    """2 KiB records for the sorted row ids in each list of `wanted`, read in one pass."""
    need = np.unique(np.concatenate(wanted))
    got = {}
    if ds == 'wiki6m':
        lines = np.load(IMG / 'corpus/rows_kept.npy')
        assert len(lines) == n and np.all(lines[1:] > lines[:-1])
        line_need = {int(lines[i]): int(i) for i in need}
        with gzip.open(IMG / 'raw/Wiki6M_ver_1_0.jsonl.gz', 'rt') as f:
            for k, line in enumerate(f):
                if k in line_need:
                    o = json.loads(line)
                    got[line_need[k]] = pad(o['wikipedia_title'] + ' ' + o['wikipedia_content'])
    else:
        mark = np.zeros(n, dtype=bool)
        mark[need] = True
        count = 0
        with (DATA / ds / 'docs_ordered.jsonl').open() as f:
            for i, line in enumerate(f):
                if mark[i]:
                    row = json.loads(line)
                    assert row['i'] == i
                    got[i] = pad(row['t'])
                count += 1
        assert count == n, (ds, count, n)
    assert len(got) == len(need)
    return [[got[int(i)] for i in ids] for ids in wanted]


def measure(out, name, records, width, plan, binary):
    dim0 = dim0_of(len(records), width)
    plan = dict(plan, records=len(records), width=width, dim0=dim0)
    (out / (name + '_PLAN.json')).write_text(json.dumps(plan, indent=1))
    (out / 'STATUS.json').write_text(json.dumps(dict(phase=name, time=time.time())))
    result = run_case(binary, out / name, records, width, dim0, distinct_count=3)
    pb = result['payload_bytes']
    row = dict(name=name, **plan, request=pb['request_bytes']['mean'], key=pb['key_bytes']['mean'],
               response=pb['response_bytes']['mean'],
               constant=all(pb[k]['minimum'] == pb[k]['maximum'] for k in pb))
    with (out / 'SHAPES.jsonl').open('a') as f:
        f.write(json.dumps(row) + '\n')
    return row


def main():
    out = Path(sys.argv[1])
    only = sys.argv[2].split(',') if len(sys.argv) > 2 else list(CORPORA)
    out.mkdir(parents=True, exist_ok=True)
    proof = json.loads((OLD / 'client_cost_v2/compile_preflight_v1/COMPLETE.json').read_text())
    binary = Path(proof['binary'])
    assert proof['status'] == 'PASS' and sha(binary) == proof['binary_sha256']
    done = set()
    if (out / 'SHAPES.jsonl').exists():
        done = {json.loads(l)['name'] for l in (out / 'SHAPES.jsonl').read_text().splitlines()}
    rng = np.random.default_rng(20261103)

    # Check: the real NQ SAQ2 cluster store and random bytes of its width give the same message sizes.
    if 'nq' in only and 'check_nq_saq2_real' not in done:
        store = json.loads((COMMON / 'inputs/saq_b2/EXPORT_COMPLETE.json').read_text())['stores']['cluster']
        assert store['records'] == L and store['record_bytes'] == 239612
        buckets, ids, sizes = fullest(L, 128)
        data = np.memmap(store['path'], mode='r', dtype='u1', shape=(L, store['record_bytes']))
        measure(out, 'check_nq_saq2_real', [bytes(data[int(i)]) for i in ids], store['record_bytes'],
                dict(corpus='nq', stage='cluster', bits=2, batch=128, buckets=buckets, bucket_sizes=sizes, content='real'), binary)
        del data

    for ds in only:
        n, p, e1, e2 = CORPORA[ds]
        cap = (3 * n + 2 * L - 1) // (2 * L)
        for bits, e in ((1, e1), (2, e2)) if not os.environ.get("ONLY_TEXT") else ():
            name = f'{ds}_cluster_saq{bits}_p{p}'
            if name in done:
                continue
            width = cap * e + 4
            buckets, ids, sizes = fullest(L, p)
            records = [rng.integers(0, 256, width, dtype=np.uint8).tobytes() for _ in ids]
            measure(out, name, records, width, dict(corpus=ds, stage='cluster', bits=bits, batch=p, buckets=buckets,
                    bucket_sizes=sizes, capacity=cap, entry_bytes=e, content='random'), binary)
            del records
        todo = [b for b in (10, 32) if f'{ds}_text_{b}' not in done]
        if not todo:
            continue
        shapes = {b: fullest(n, b) for b in todo}
        recs = text_records(ds, n, [shapes[b][1] for b in todo])
        for b, records in zip(todo, recs):
            buckets, ids, sizes = shapes[b]
            measure(out, f'{ds}_text_{b}', records, 2048, dict(corpus=ds, stage='text', batch=b, buckets=buckets,
                    bucket_sizes=sizes, content='real'), binary)
        del recs, shapes
    if not os.environ.get("ONLY_TEXT"):
        (out / f'DONE_{"_".join(only)}').write_text(time.ctime())


if __name__ == '__main__':
    main()
