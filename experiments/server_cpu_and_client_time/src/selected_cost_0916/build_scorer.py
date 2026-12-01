import argparse
from pathlib import Path
import subprocess
import time

from common import read, save, sha


p = argparse.ArgumentParser()
p.add_argument('--parent-build', type=Path, default=Path('/encore/runs/campaign_0915/quality/protocol_replay_audit_20260915_171836/run/build.json'))
p.add_argument('--out', type=Path, required=True)
args = p.parse_args()
assert not args.out.exists()
parent = read(args.parent_build)
for path, expected in parent['dependency_hashes'].items():
    assert sha(path) == expected, path
command = parent['compile_command'].copy()
old_source = '/encore/runs/campaign_0915/quality/protocol_replay_audit_20260915_171836/source/replay_packed_topk.cpp'
source = Path(__file__).with_name('score_returned_saq.cpp')
command[command.index(old_source)] = str(source)
command[command.index('-o') + 1] = str(args.out)
started = time.time()
with args.out.with_suffix('.build.log').open('w') as log:
    process = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT)
report = dict(parent_build_sha256=sha(args.parent_build), dependency_hashes=parent['dependency_hashes'],
    source_sha256=sha(source), command=command, exit_code=process.returncode, seconds=time.time()-started)
if process.returncode == 0:
    report['binary_sha256'] = sha(args.out)
save(args.out.with_suffix('.build.json'), report)
raise SystemExit(process.returncode)
