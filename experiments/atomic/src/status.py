#!/encore/runs/imgquery_infoseek_1103/venv/bin/python
"""Progress of an AToMiC run: is the driver alive, which steps are done / running / failed, embedding images/s and
ETA, reranker pairs, and the last line of every running step. usage: status.py [DIR]  (default /encore/scratch/atomic_run)"""
import glob, json, re, shutil, subprocess, sys, time
from pathlib import Path

D = Path(sys.argv[1] if len(sys.argv) > 1 else "/encore/scratch/atomic_run")
L = D / "logs"
DRY = "dry" in D.name
STEPS = (["embed", "queries", "corpus"] + [f"kmeans_s{s}" for s in (1, 2, 3)] + ["prepare"] + [f"codec_s{s}" for s in (1, 2, 3)]
         + ["todo_courier", "ce_courier", "metrics_courier"]
         + [f"tiptoe_{p}_s{s}" for p in ("prep", "run", "collect") for s in (1, 2, 3)]
         + ["pacmann_prep", "pacmann_graph"] + [f"pacmann_run_s{s}" for s in (1, 2, 3)]
         + ["pillar_index", "pillar_pca192"] + [f"pillar_tree_s{s}" for s in (1, 2, 3)] + ["todo_all", "ce_all", "metrics_all"])


def last_json(path, key):
    lines = [l for l in path.read_text(errors="replace").splitlines() if l.startswith("{") and key in l] if path.exists() else []
    return json.loads(lines[-1]) if lines else None


def last_line(path):
    lines = [l.strip() for l in re.split(r"[\r\n]", path.read_text(errors="replace")) if l.strip()] if path.exists() else []
    return lines[-1][:160] if lines else ""


log = (L / "driver.log").read_text().splitlines()
launch = max(i for i, l in enumerate(log) if "launch pid" in l)
sid = re.search(r"launch pid (\d+)", log[launch]).group(1)
live = sum(s.strip() == sid for s in subprocess.run(["ps", "-e", "-o", "sid="], capture_output=True, text=True).stdout.splitlines())
started = {m.group(1) for l in log[launch:] if (m := re.search(r"\] start (\S+)", l))}
started |= {f"ce_{t}" for t in ("courier", "all") if (L / f"todo_{t}.ok").exists()}
state = {s: "ok" if (L / f"{s}.ok").exists() else "FAIL" if (L / f"{s}.fail").exists() else "running" if s in started and live else "-"
         for s in STEPS}
if state["pacmann_graph"] == "-" and glob.glob(str(D / "pacmann/inputs/pacmann_documents_*_graph.npy")):
    state["pacmann_graph"] = "ok"
done = sum(v == "ok" for v in state.values())
print(f"{time.strftime('%F %T')}  {D}")
print(f"driver session {sid}: {live} live processes" + ("  -> ALL DONE" if (D / "ALL_DONE").exists() else ""))
if not live and not (D / "ALL_DONE").exists():
    print(f"  NOT RUNNING. resume: bash {D}/src/start.sh {D}")
print(f"steps: {done}/{len(STEPS)} ok ({100 * done / len(STEPS):.0f}%)   free disk: {shutil.disk_usage(D).free / 2**30:.0f} GiB")

shards = 2 if DRY else len(glob.glob("/encore/scratch/atomic/images/data/*.parquet"))
emb_done = len(glob.glob(str(D / "emb/ids_*.json")))
workers = [w for w in (last_json(p, '"worker"') for p in sorted(L.glob("embed_[0-9]*.log"))) if w]
docs, rate = sum(w["docs"] for w in workers), sum(w["img_per_s"] for w in workers)
line = f"embed: {emb_done}/{shards} shards ({100 * emb_done / shards:.1f}%), {docs:,} images"
if state["embed"] != "ok" and rate and emb_done:
    eta = (shards - emb_done) * docs / emb_done / rate
    line += f", {rate:.0f} img/s over {len(workers)} GPUs, ETA {eta / 3600:.1f} h ({time.strftime('%m-%d %H:%M', time.localtime(time.time() + eta))})"
print(line)
check = last_json(L / "embed_0.log", "check_min_cos")
if check:
    print(f"  fused-attention check vs unfused encode_image: {json.dumps(check)}")

for tag in ("courier", "all"):
    ws = [w for w in (last_json(p, '"pairs_per_s"') for p in sorted(L.glob(f"ce_{tag}_[0-9]*.log"))) if w]
    if ws and state[f"ce_{tag}"] == "running":
        print(f"reranker {tag}: {sum(w['done'] for w in ws):,}/{sum(w['of'] for w in ws):,} pairs, "
              f"{sum(w['pairs_per_s'] for w in ws):.1f} pairs/s")

print("step states:")
for s in STEPS:
    if state[s] != "-":
        tail = f"   | {last_line(L / f'{s}.log')}" if state[s] in ("running", "FAIL") else ""
        print(f"  {state[s]:8s} {s}{tail}")
waiting = [s for s in STEPS if state[s] == "-"]
if waiting:
    print(f"  waiting  {', '.join(waiting)}")
if (D / "results/TABLE.md").exists():
    print(f"latest table: {D}/results/TABLE.md")
