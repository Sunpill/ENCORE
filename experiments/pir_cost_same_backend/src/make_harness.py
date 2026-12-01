"""Copy the September CPU harness into this job's src and make three things adjustable or visible: the address-space
limit and the server start timeout (large buckets), and the server's peak resident memory. The originals stay untouched.
usage: python3 make_harness.py SRC_DIR"""
import shutil
import sys
from pathlib import Path

ORIG = Path('/encore/runs/baseline_cpu_0924/ours')
dst = Path(sys.argv[1])
for f in ('warm_minimal.py', 'memory_monitor.py'):
    shutil.copy2(ORIG / f, dst / f)

t = (ORIG / 'ours_cpu.py').read_text()
edits = [
    ("resource.setrlimit(resource.RLIMIT_AS, (48 << 30, 48 << 30))",
     "resource.setrlimit(resource.RLIMIT_AS, (int(os.environ.get('RLIMIT_AS_GB', '48')) << 30,) * 2)"),
    ("deadline = time.monotonic() + 1800",
     "deadline = time.monotonic() + int(os.environ.get('START_TIMEOUT_S', '1800'))"),
    ("            timeline['server_ready'] = time.time()\n",       # the server is alive here; its peak so far is the preprocessed state
     "            timeline['server_ready'] = time.time()\n"
     "            finals['server_peak_rss_kb'] = int(next(l for l in open('/proc/%d/status' % server.pid) if l.startswith('VmHWM')).split()[1])\n"),
    ("    result['cpu'] = dict(\n",
     "    result['cpu'] = dict(\n        server_peak_rss_kb=finals['server_peak_rss_kb'],\n"),
]
for old, new in edits:
    assert t.count(old) == 1, old
    t = t.replace(old, new)
(dst / 'ours_cpu.py').write_text(t)
print('harness copied to', dst)
