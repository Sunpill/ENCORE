"""Server side: [6] (PACMANN PCA-192 adaptation) MIRACL 3-run means for Table IV and the Table V MiB (agg_comm.py's
pac_corrected with 799 queries instead of 400; PartitionNum = 16, so bytes per sub-query = report KB x 1024 / 1920)."""
import json, re, statistics
from pathlib import Path

B = Path('/encore/archive/miracl/base/ad')
arms = json.loads((B / 'quality_pac/ARMS.json').read_text())
tags = [f'pac192_s{s}' for s in (1, 2, 3)]
out = dict(
    own=statistics.mean(arms[t]['own_means']['ndcg_at10'] for t in tags),
    ce=statistics.mean(arms[t]['ce17m_means']['ndcg_at10'] for t in tags),
    crec=statistics.mean(arms[t]['cand_recall_at32'] for t in tags),
    per_seed={t: (arms[t]['own_means']['ndcg_at10'], arms[t]['ce17m_means']['ndcg_at10'], arms[t]['cand_recall_at32']) for t in tags},
    queries=arms['_meta']['queries'])
runs = []
for s in (1, 2, 3):
    d = B / f'pacmann_s{s}'
    t = (d / 'cost_report.txt').read_text()
    on_kb = float(re.search(r'Online Communication Per Q \(KB\): ([\d.]+)', t).group(1))
    off_kb = float(re.search(r'Offline Communication Cost Per Q \(KB, amt.\): ([\d.]+)', t).group(1))
    qbytes = on_kb * 1024 / 1920
    assert qbytes == int(qbytes)
    diag = json.loads((d / 'diag.json').read_text())
    assert diag['out_served'] == diag['requested_slots'] and diag['out_missing'] == 0
    sub = sum(v for k, v in diag.items() if k.startswith('err_')) / 799
    runs.append(dict(online=sub * qbytes / 2**20, epoch=off_kb / 1024, sub=sub, qbytes=qbytes))
out['comm'] = {k: statistics.mean(r[k] for r in runs) for k in runs[0]}
print(json.dumps(out, indent=1))
