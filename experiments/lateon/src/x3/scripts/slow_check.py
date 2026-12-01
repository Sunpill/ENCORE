"""Exit 3 if the build that just finished took more than 3 times its solo time.

Solo time = median wall time (chunk load + PLAID create) of the builds of the same corpus and
nbits that finished BEFORE the second build stream started. Used only while two builds run
concurrently; the driver then falls back to one build at a time.
"""
import json
import statistics
import sys
from pathlib import Path

work, info = Path(sys.argv[1]), Path(sys.argv[2])
marker = work / 'PARALLEL_STARTED'
if not marker.exists():
    sys.exit(0)
start = marker.stat().st_mtime
this = json.loads(info.read_text())
solo = [json.loads(f.read_text())['seconds']
        for f in work.glob('run*/shardinfo_b%d_*.json' % this['nbits'])
        if f.stat().st_mtime < start]
if len(solo) < 3:
    sys.exit(0)
reference = statistics.median(solo)
ratio = this['seconds'] / reference
print(json.dumps(dict(info=str(info), seconds=this['seconds'], solo_median=reference,
                      solo_builds=len(solo), ratio=ratio, limit=3.0)))
sys.exit(3 if ratio > 3.0 else 0)
