"""Foreign-load sampler for the quiet gate. Every INTERVAL seconds, one JSON line:
loadavg, per-socket CPU (in cores) of foreign vs own threads, and every foreign process above
20% CPU with the CPUs its threads ran on. 'Own' = any process whose cmdline, or an ancestor's
cmdline, contains MARKER (this job's directory name). Per-thread CPU is attributed to the socket
of the CPU the thread was last seen on (/proc/<pid>/task/<tid>/stat field 39).
usage: watch.py OUT.jsonl"""
import json, os, sys, time

MARKER = 'baseline_x3_0927'
INTERVAL = 2.0
HZ = os.sysconf('SC_CLK_TCK')
NODE0 = set(list(range(0, 32)) + list(range(64, 96)))


def socket_of(cpu):
    return 0 if cpu in NODE0 else 1


def read(path):
    with open(path, 'rb') as f:
        return f.read()


def cmdline(pid):
    try:
        return read(f'/proc/{pid}/cmdline').replace(b'\0', b' ').decode(errors='replace')
    except OSError:
        return ''


def ppid(pid):
    try:
        s = read(f'/proc/{pid}/stat').decode(errors='replace')
        return int(s[s.rindex(')') + 2:].split()[1])
    except (OSError, ValueError):
        return 0


own_cache = {}


def is_own(pid, starttime):
    key = (pid, starttime)
    if key in own_cache:
        return own_cache[key]
    p, hops, own = pid, 0, False
    while p > 1 and hops < 64:
        if MARKER in cmdline(p):
            own = True
            break
        p, hops = ppid(p), hops + 1
    own_cache[key] = own
    return own


def sample_threads():
    out = {}
    for d in os.listdir('/proc'):
        if not d.isdigit():
            continue
        pid = int(d)
        try:
            tids = os.listdir(f'/proc/{d}/task')
        except OSError:
            continue
        for t in tids:
            try:
                s = read(f'/proc/{d}/task/{t}/stat').decode(errors='replace')
            except OSError:
                continue
            r = s.rindex(')')
            comm = s[s.index('(') + 1:r]
            f = s[r + 2:].split()
            # f[0] = field 3 (state); utime=14, stime=15, starttime=22, processor=39
            out[int(t)] = (pid, comm, int(f[11]) + int(f[12]), int(f[19]), int(f[36]))
    return out


def main():
    path = sys.argv[1]
    prev, t_prev = sample_threads(), time.time()
    with open(path, 'a') as fo:
        while True:
            time.sleep(INTERVAL)
            cur, t_cur = sample_threads(), time.time()
            dt = t_cur - t_prev
            sock = {'foreign': [0.0, 0.0], 'own': [0.0, 0.0]}
            procs = {}
            for tid, (pid, comm, ticks, start, cpu) in cur.items():
                old = prev.get(tid)
                if old is None or old[3] != start:
                    continue
                d = (ticks - old[2]) / HZ / dt
                if d <= 0:
                    continue
                lead = cur.get(pid)
                own = is_own(pid, lead[3] if lead else -1)
                kind = 'own' if own else 'foreign'
                sock[kind][socket_of(cpu)] += d
                if not own:
                    e = procs.setdefault(pid, {'pid': pid, 'comm': comm, 'cores': 0.0, 'cpus': set()})
                    e['cores'] += d
                    e['cpus'].add(cpu)
            big = sorted((p for p in procs.values() if p['cores'] > 0.2), key=lambda p: -p['cores'])
            for p in big:
                p['cpus'] = sorted(p['cpus'])
                p['cores'] = round(p['cores'], 3)
                p['cmd'] = cmdline(p['pid'])[:160]
            rec = {'t': round(t_cur, 2), 'dt': round(dt, 3),
                   'loadavg': read('/proc/loadavg').decode().split()[:3],
                   'foreign_s0': round(sock['foreign'][0], 3), 'foreign_s1': round(sock['foreign'][1], 3),
                   'own_s0': round(sock['own'][0], 3), 'own_s1': round(sock['own'][1], 3),
                   'foreign_gt20': big}
            fo.write(json.dumps(rec) + '\n')
            fo.flush()
            prev, t_prev = cur, t_cur
            if len(own_cache) > 200000:
                own_cache.clear()


if __name__ == '__main__':
    main()
