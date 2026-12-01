"""Write a queue of per-corpus chains.
usage: make_chain_queue.py PLAN SCOPE OUT.json SLOTS DATASET [DATASET ...]
PLAN = pub | sub | leg ; SLOTS = comma separated cpu lists joined by '/', e.g. 60,61,124,125/48-51
"""
import json
import sys
from pathlib import Path

R = Path('/encore/runs/quality_seeds_0930')
TAGS = dict(pub=['pub_s1'], sub=['sub_s1', 'sub_s2', 'sub_s3'], leg=['leg_s1', 'leg_s2', 'leg_s3'],
            leg23=['leg_s2', 'leg_s3'])

plan, scope, out, slots = sys.argv[1], sys.argv[2], Path(sys.argv[3]), sys.argv[4].split('/')
jobs = [dict(name=f'chain__{ds}__{plan}__{scope}', done=str(R / f'work/chains/{ds}__{plan}__{scope}.done'),
             cmd=['bash', str(R / 'src/chain_v2.sh'), ds, plan, scope] + TAGS[plan]) for ds in sys.argv[5:]]
out.write_text(json.dumps(dict(slots=slots, jobs=jobs), indent=1))
print(len(jobs), 'chains', slots)
