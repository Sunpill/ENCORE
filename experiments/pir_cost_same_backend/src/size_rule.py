"""Communication per search by the size rule (request = 294,912 + 8 dim0 bytes, response = ceil(limbs / 2048) * 12,288),
for every corpus in SHAPES_PLAN.json, next to the measured value where RESULTS.jsonl has one.
The bucket load is the mean 3 rows / buckets plus 4 sd, which decides dim0; measured rows use the fullest bucket.
usage: python size_rule.py"""
import json
import math
from pathlib import Path

HERE = Path(__file__).resolve().parent
MIB = 2 ** 20
OURS = dict(nq=218.81, msmarco=286.31, miracl=527.06, dbpedia=319.31, hotpotqa=357.56, fever=368.81)
OURS['climate-fever'] = 197.44          # table_comm_all / table_swap_cost of the paper


def dim0_of(n, width):
    limbs = (width * 8 + 14) // 15
    target = max(2048, min(n, math.isqrt(n * limbs - 1) + 1))
    return 1 << (target - 1).bit_length()


def rule(s):
    mean = 3 * s['rows'] / s['buckets']
    n = math.ceil(mean + 4 * math.sqrt(mean))
    limbs = (s['width'] * 8 + 14) // 15
    return s['queries_per_search'] * (294912 + 8 * dim0_of(n, s['width']) + math.ceil(limbs / 2048) * 12288) / MIB


plan = [s for s in json.loads((HERE / 'SHAPES_PLAN.json').read_text()) if 'rows' in s and s['corpus'] != 'ctrl']
meas = {}
for line in (HERE / 'results/RESULTS.jsonl').read_text().splitlines():
    r = json.loads(line)
    meas[r['name']] = r['queries_per_search'] * (r['request_bytes'] + r['response_bytes']) / MIB

print(f"{'corpus':14s} {'system':24s} {'rule MiB':>10s} {'measured':>10s} {'x ours':>7s}")
for ds in OURS:
    text = next(s for s in plan if s['name'] == f'{ds}_ours_text32')
    for system in ('PACMANN PCA-192', 'PILLAR Tree C3 PCA-192', 'COURIER SAQ2'):
        parts = [s for s in plan if s['corpus'] == ds and s['system'] == system]
        if system != 'COURIER SAQ2':
            parts = parts + [text]
        total = sum(rule(s) for s in parts)
        got = sum(meas[s['name']] for s in parts) if all(s['name'] in meas for s in parts) else None
        print(f"{ds:14s} {system + ('' if system.startswith('COURIER') else ' + CE'):24s} {total:10.2f} {got if got is None else format(got, '10.2f')!s:>10s} {total / OURS[ds]:7.2f}")
