"""Compare PACMANN's rankings with every record delivered against the private (Piano) rankings of the same walk seed.
If the first 32 entries agree for every query, own nDCG@10, Crecall@32 and the reranked nDCG@10 are identical by
construction, because the reranker sees the same 32 candidates.
usage: diff_rankings.py NAME INPUTS OUT_DIR PRIVATE_PATTERN RESULT.json"""
import json
import sys
from pathlib import Path

name, inputs, out, pattern, result = sys.argv[1], sys.argv[2], Path(sys.argv[3]), sys.argv[4], Path(sys.argv[5])


def read(path):
    return [line.split() for line in Path(path).read_text().splitlines()]


rows = []
for s in (1, 2, 3):
    exact, private = read(out / f's{s}' / 'rankings.txt'), read(pattern % s)
    assert len(exact) == len(private), (len(exact), len(private))
    rows.append(dict(seed=s, queries=len(exact),
                     top10_list_differs=sum(a[:10] != b[:10] for a, b in zip(exact, private)),
                     top32_set_differs=sum(set(a[:32]) != set(b[:32]) for a, b in zip(exact, private)),
                     top32_list_differs=sum(a[:32] != b[:32] for a, b in zip(exact, private)),
                     top100_list_differs=sum(a != b for a, b in zip(exact, private)),
                     private_short_lists=sum(len(b) < 32 for b in private), exact_short_lists=sum(len(a) < 32 for a in exact)))
result.write_text(json.dumps(dict(workload=name, regenerated_inputs=inputs, seeds=rows), indent=1) + '\n')
print(name, inputs, rows, flush=True)
