"""table_ragtime.tex (the released RAGtime-PIANO Piano backend at two database sizes): where the numbers come from.

Written for the artifact release; it is not part of any measured pipeline.

Every cell is read from the logs that the released client and server printed, experiments/ragtime_piano/results:
  n1m/      n = 1,048,576, the released build                       (src/ragtime/run_1m.sh)
  nqscale/  n = 2,681,468, the build with the transport constant raised (src/ragtime/run_nq_mod.sh -> client.log,
            server.log; src/ragtime/run_nq_rss.sh -> time_rss.log, the same run repeated under /usr/bin/time -v)
Lines used (client.log unless stated):
  Epoch budget          "totalQueryNum N"                           the client's floor(sqrt(n) ln n)
  Local sets, Backup    "Local Set Num A, Local Backup Set Num B"
  Hint (GiB)            "Local Storage Size X MB" / 1024            the client computes X as bytes / 1024 / 1024, where bytes =
                        A * sizeof(LocalSet) + B * sizeof(LocalBackupSet) + B * (8 + entry bytes); with the sizes it prints
                        (8216 and 8200 bytes) and 8192-byte entries the module recomputes X and checks it
  Client peak (GiB)     time_rss.log "Maximum resident set size (kbytes): K", K / 2^20; not measured at the smaller size
  Database (GiB)        n * entry bytes / 2^30, n from "DBSize n", entry bytes from server.log "Entry Size 8192 Bytes"
  Setup (s)             "Setup Phase took T ms" / 1000
  Setup streamed (MiB)  "Setup Phase Comm Cost Y MB"                the client computes Y as bytes / 1024 / 1024
"""
import re
from pathlib import Path

PAPER = "table_ragtime.tex"
SIZES = ["n1m", "nqscale"]


def _find(pattern, text, cast=float):
    m = re.search(pattern, text)
    assert m, pattern
    return cast(m.group(1))


def client_report(root, name):
    """What the client and the server printed for one database size."""
    d = Path(root) / "experiments/ragtime_piano/results" / name
    log = (d / "client.log").read_text(encoding="utf-8", errors="replace")
    server = (d / "server.log").read_text(encoding="utf-8", errors="replace")
    r = dict(n=_find(r"DBSize (\d+),", log, int), budget=_find(r"totalQueryNum (\d+)", log, int),
             local=_find(r"Local Set Num (\d+),", log, int), backup=_find(r"Local Backup Set Num (\d+)", log, int),
             local_bytes=_find(r"Every Local Set Size (\d+) bytes", log, int),
             backup_bytes=_find(r"Every Local Backup Set Size (\d+) bytes", log, int),
             storage_mib=_find(r"Local Storage Size ([\d.]+) MB", log), setup_ms=_find(r"Setup Phase took (\d+) ms", log, int),
             streamed_mib=_find(r"Setup Phase Comm Cost ([\d.]+) MB", log), entry_bytes=_find(r"Entry Size (\d+) Bytes", server, int))
    # the printed hint size, recomputed from the printed set counts and sizes (client_new.go: sets, backup sets, replacements)
    hint_bytes = r["local"] * r["local_bytes"] + r["backup"] * r["backup_bytes"] + r["backup"] * (8 + r["entry_bytes"])
    assert abs(hint_bytes / 2 ** 20 - r["storage_mib"]) < 1e-9, (name, hint_bytes)
    r["hint_bytes"] = hint_bytes
    rss = d / "time_rss.log"
    r["peak_kib"] = _find(r"Maximum resident set size \(kbytes\): (\d+)", rss.read_text(encoding="utf-8", errors="replace"), int) if rss.is_file() else None
    return r


def expected(root):
    a, b = (client_report(root, name) for name in SIZES)
    return [
        (0, [f"n={a['n']}", f"n={b['n']}"]),
        ("Epoch budget", [a["budget"], b["budget"]]),
        ("Local sets", [a["local"], b["local"]]),
        ("Backup sets", [a["backup"], b["backup"]]),
        ("Hint (GiB)", [a["storage_mib"] / 1024, b["storage_mib"] / 1024]),
        ("Client peak (GiB)", [None, b["peak_kib"] / 2 ** 20]),
        ("Database (GiB)", [a["n"] * a["entry_bytes"] / 2 ** 30, b["n"] * b["entry_bytes"] / 2 ** 30]),
        ("Setup (s)", [a["setup_ms"] / 1000, b["setup_ms"] / 1000]),
        ("Setup streamed (MiB)", [a["streamed_mib"], b["streamed_mib"]]),
    ]
