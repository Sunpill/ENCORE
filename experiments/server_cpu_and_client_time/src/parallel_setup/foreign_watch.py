"""Every 5 s, log processes that are NOT this job and used more than 0.3 cores in the interval."""
import json
import os
import sys
import time
from pathlib import Path

MARK = 'parallel_setup_0925'
HZ = os.sysconf('SC_CLK_TCK')


def scan():
    out = {}
    for d in os.listdir('/proc'):
        if not d.isdigit():
            continue
        try:
            s = Path(f'/proc/{d}/stat').read_text()
        except OSError:
            continue
        rp = s.rindex(')')
        f = s[rp + 2:].split()
        out[int(d)] = (s[s.index('(') + 1:rp], (int(f[6]) & 0x00200000) != 0, int(f[11]) + int(f[12]))
    return out


def mine(pid):
    try:
        cmd = Path(f'/proc/{pid}/cmdline').read_bytes().replace(b'\0', b' ').decode(errors='replace')
        cwd = os.readlink(f'/proc/{pid}/cwd')
    except OSError:
        return True, ''
    return (MARK in cmd or MARK in cwd or pid == os.getpid()), cmd[:200]


def main():
    out = Path(sys.argv[1])
    prev, t_prev = scan(), time.time()
    while True:
        time.sleep(5)
        cur, t = scan(), time.time()
        span = t - t_prev
        rows, kern = [], 0.0
        for pid, (comm, kthread, ticks) in cur.items():
            if pid not in prev:
                continue
            cores = (ticks - prev[pid][2]) / HZ / span
            if kthread:
                kern += cores
                continue
            if cores < 0.3:
                continue
            is_mine, cmd = mine(pid)
            if not is_mine:
                try:
                    uid = os.stat(f'/proc/{pid}').st_uid
                except OSError:
                    uid = None
                rows.append(dict(pid=pid, uid=uid, comm=comm, cores=round(cores, 2), cmd=cmd))
        if rows or kern > 1.0:
            with out.open('a') as f:
                f.write(json.dumps(dict(t=t, foreign=rows, kernel_thread_cores=round(kern, 2))) + '\n')
        prev, t_prev = cur, t


if __name__ == '__main__':
    main()
