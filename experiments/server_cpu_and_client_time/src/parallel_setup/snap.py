"""Environment snapshot: load, memory (machine and per NUMA node), disk, foreign CPU load, GPUs."""
import json
import os
import subprocess
import sys
import time
from pathlib import Path

ME = os.getuid()


def meminfo(path='/proc/meminfo'):
    out = {}
    for line in Path(path).read_text().splitlines():
        parts = line.split()
        if path == '/proc/meminfo':
            out[parts[0].rstrip(':')] = int(parts[1])
        else:  # "Node 0 MemFree: 123 kB"
            out[parts[2].rstrip(':')] = int(parts[3])
    return out


def node_summary():
    rows = {}
    for n in (0, 1):
        m = meminfo(f'/sys/devices/system/node/node{n}/meminfo')
        rows[n] = dict(total_gib=m['MemTotal'] / 2**20, free_gib=m['MemFree'] / 2**20,
                       file_gib=m['FilePages'] / 2**20, anon_gib=(m['AnonPages']) / 2**20)
    return rows


def busy_processes(min_pcpu=5.0):
    text = subprocess.run(['ps', '-eo', 'pid,uid,user:16,pcpu,rss,etimes,psr,comm', '--sort=-pcpu'],
                          capture_output=True, text=True).stdout.splitlines()[1:40]
    rows = []
    for line in text:
        p = line.split(None, 7)
        if len(p) < 8 or float(p[3]) < min_pcpu:
            continue
        rows.append(dict(pid=int(p[0]), uid=int(p[1]), user=p[2], pcpu=float(p[3]), rss_kib=int(p[4]),
                         etimes=int(p[5]), psr=int(p[6]), comm=p[7], mine=int(p[1]) == ME))
    return rows


def gpus():
    q = subprocess.run(['nvidia-smi', '--query-gpu=index,uuid,memory.used,utilization.gpu',
                        '--format=csv,noheader'], capture_output=True, text=True).stdout
    apps = subprocess.run(['nvidia-smi', '--query-compute-apps=pid,gpu_uuid,used_memory',
                           '--format=csv,noheader'], capture_output=True, text=True).stdout
    return dict(gpus=[l.strip() for l in q.splitlines() if l.strip()],
                compute_apps=[l.strip() for l in apps.splitlines() if l.strip()])


def snapshot(label):
    m = meminfo()
    st = os.statvfs('/encore')
    return dict(label=label, time=time.time(), loadavg=Path('/proc/loadavg').read_text().split()[:3],
                mem_total_gib=m['MemTotal'] / 2**20, mem_available_gib=m['MemAvailable'] / 2**20,
                mem_free_gib=m['MemFree'] / 2**20, nodes=node_summary(),
                disk_free_gib=st.f_bavail * st.f_frsize / 2**30, busy_processes=busy_processes(),
                gpu=gpus())


if __name__ == '__main__':
    label, out = sys.argv[1], Path(sys.argv[2])
    value = snapshot(label)
    with out.open('a') as f:
        f.write(json.dumps(value) + '\n')
    print(json.dumps(dict(label=label, loadavg=value['loadavg'], avail=round(value['mem_available_gib'], 1),
                          disk=round(value['disk_free_gib'], 1),
                          foreign=[(p['user'], p['pcpu'], p['comm']) for p in value['busy_processes'] if not p['mine']],
                          apps=value['gpu']['compute_apps'])))
