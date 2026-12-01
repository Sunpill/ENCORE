from pathlib import Path
import os
import threading
import time

def snapshot(pid):
    text = Path(f'/proc/{pid}/smaps_rollup').read_text()
    values = {}
    for line in text.splitlines():
        parts = line.split()
        if len(parts) == 3 and parts[2] == 'kB':
            values[parts[0].rstrip(':')] = int(parts[1])
    return dict(pid=pid, rss_kib=values['Rss'], pss_kib=values['Pss'],
                private_kib=values.get('Private_Clean', 0)+values.get('Private_Dirty', 0))


class ProcessTreeMemory:
    def __init__(self, pid=None, interval=.05):
        self.pid = os.getpid() if pid is None else pid
        self.start_ticks = Path(f'/proc/{self.pid}/stat').read_text().rsplit(')', 1)[1].split()[19]
        self.interval = interval
        self.samples = []
        self.stop_event = threading.Event()
        self.thread = threading.Thread(target=self.loop, daemon=True)

    def loop(self):
        while not self.stop_event.is_set():
            try:
                ticks = Path(f'/proc/{self.pid}/stat').read_text().rsplit(')', 1)[1].split()[19]
                if ticks != self.start_ticks:
                    break
            except (FileNotFoundError, ProcessLookupError):
                break
            pids = [self.pid]
            for pid in pids:
                try:
                    children = Path(f'/proc/{pid}/task/{pid}/children').read_text().split()
                    pids.extend(int(child) for child in children)
                except (FileNotFoundError, ProcessLookupError):
                    pass
            rows = []
            for pid in pids:
                try:
                    rows.append(snapshot(pid))
                except (FileNotFoundError, ProcessLookupError):
                    pass
            self.samples.append(dict(monotonic=time.monotonic(), processes=rows,
                rss_kib=sum(r['rss_kib'] for r in rows), pss_kib=sum(r['pss_kib'] for r in rows),
                private_kib=sum(r['private_kib'] for r in rows)))
            self.stop_event.wait(self.interval)

    def __enter__(self):
        self.thread.start()
        return self

    def __exit__(self, *unused):
        self.stop_event.set()
        self.thread.join()

    def report(self):
        return dict(interval_seconds=self.interval, samples=self.samples,
            maximum_rss_kib=max((x['rss_kib'] for x in self.samples), default=0),
            maximum_pss_kib=max((x['pss_kib'] for x in self.samples), default=0),
            maximum_private_kib=max((x['private_kib'] for x in self.samples), default=0),
            scope='Concurrent process-tree samples. RSS may double-count shared pages; PSS sums proportional shares. Sampling can miss brief peaks. No subtraction of separate high-water values.')
