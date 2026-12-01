"""Atomic writes, disk/ram probes, heartbeat, hashing, logging."""
import hashlib
import json
import logging
import os
import shutil
import threading
import time
from datetime import datetime, timezone

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def now_utc() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def atomic_write_json(path: str, obj) -> None:
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(obj, f, indent=1, default=float)
    os.replace(tmp, path)


def read_json(path: str):
    with open(path) as f:
        return json.load(f)


def sha256_file(path: str, bufsize: int = 1 << 22) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(bufsize)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def disk_free_gb(path: str = None) -> float:
    st = os.statvfs(path or BASE)
    return st.f_bavail * st.f_frsize / 1e9


def ram_available_gb() -> float:
    import psutil
    return psutil.virtual_memory().available / 1e9


def dir_size_gb(path: str) -> float:
    total = 0
    for root, _, files in os.walk(path):
        for fn in files:
            try:
                total += os.path.getsize(os.path.join(root, fn))
            except OSError:
                pass
    return total / 1e9


def rmtree(path: str) -> None:
    if os.path.exists(path):
        shutil.rmtree(path, ignore_errors=True)


def setup_logger(name: str, logfile: str, stream: bool = True) -> logging.Logger:
    log = logging.getLogger(name)
    log.setLevel(logging.INFO)
    log.handlers = []
    fmt = logging.Formatter("%(asctime)s %(levelname)s %(message)s", "%H:%M:%S")
    handlers = [logging.FileHandler(logfile)]
    if stream:
        handlers.append(logging.StreamHandler())
    for h in handlers:
        h.setFormatter(fmt)
        log.addHandler(h)
    return log


class Phase:
    """Coarse phase string shared with the driver via a file."""
    path = os.path.join(BASE, "index_tmp", "phase.txt")

    @classmethod
    def set(cls, phase: str) -> None:
        try:
            os.makedirs(os.path.dirname(cls.path), exist_ok=True)
            with open(cls.path + ".tmp", "w") as f:
                f.write(phase)
            os.replace(cls.path + ".tmp", cls.path)
        except OSError:
            pass

    @classmethod
    def get(cls) -> str:
        try:
            with open(cls.path) as f:
                return f.read().strip()
        except OSError:
            return "?"


class Heartbeat(threading.Thread):
    """Rewrites heartbeat.json every 30 s; also tracks this process's peak RSS."""

    def __init__(self, job_getter):
        super().__init__(daemon=True)
        self.job_getter = job_getter
        self.peak_rss_gb = 0.0
        self._stop = threading.Event()

    def run(self):
        import psutil
        proc = psutil.Process()
        while not self._stop.is_set():
            try:
                rss = proc.memory_info().rss
                for ch in proc.children(recursive=True):
                    try:
                        rss += ch.memory_info().rss
                    except psutil.Error:
                        pass
                self.peak_rss_gb = max(self.peak_rss_gb, rss / 1e9)
                atomic_write_json(os.path.join(BASE, os.environ.get("ENCBENCH_HEARTBEAT", "heartbeat.json")), dict(
                    job_id=self.job_getter(), phase=Phase.get(),
                    updated_utc=now_utc(), pid=os.getpid(),
                    peak_rss_gb=round(self.peak_rss_gb, 2),
                    disk_free_gb=round(disk_free_gb(), 1)))
            except Exception:
                pass
            self._stop.wait(30)

    def stop(self):
        self._stop.set()
