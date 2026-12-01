"""Progress of the MIRACL-en run. usage: python3 src/status.py [ROOT]"""
import json, sys, time
from pathlib import Path

root = Path(sys.argv[1] if len(sys.argv) > 1 else "/encore/archive/miracl")
ok = len(list((root / "ok").glob("*.ok")))
print(f"download   {ok}/68 files" + ("  DONE" if (root / "DOWNLOAD_DONE").exists() else ""))
conv = root / "data" / "CONVERT.json"
print("convert   ", "done" if conv.exists() else "pending")
emb = root / "emb"
done = len(list(emb.glob("emb_*.ok"))) if emb.exists() else 0
rate = 0.0
for s in sorted(emb.glob("STATUS_worker*.json")) if emb.exists() else []:
    v = json.loads(s.read_text())
    age = time.time() - v["updated"]
    live = age < 600
    rate += v["docs_per_second"] if live else 0
    print(f"  {s.stem[7:]}: {v['docs_this_worker']:,} docs  {v['docs_per_second']:.0f} docs/s  (updated {age:.0f} s ago{'' if live else ', idle'})")
left = (1316 - done) * 25000 / rate / 3600 if rate else float("nan")
print(f"encode     {done}/1316 chunks ({done / 1316:.1%})  ~{left:.1f} h left at {rate:.0f} docs/s")
print("prepare   ", "done" if (root / "prepared" / "PREPARED.json").exists() else "pending")
print("stage 1   ", "DONE" if (root / "STAGE1_DONE").exists() else "running/pending")
