"""MIRACL-en corpus (miracl/miracl-corpus, miracl-corpus-v1.0-en/docs-*.jsonl.gz, 66 files) and the English dev topics and
qrels (miracl/miracl) into ROOT/raw. Resumable: curl -C -, one ok/NAME.ok per verified file (size, and sha256 for LFS files
against the Hugging Face tree listing). usage: download.py ROOT"""
import hashlib, json, subprocess, sys, time, urllib.request
from pathlib import Path

ROOT = Path(sys.argv[1])
HF = "https://huggingface.co"
SOURCES = [("miracl/miracl-corpus", "miracl-corpus-v1.0-en", None),
           ("miracl/miracl", "miracl-v1.0-en/topics", "topics.miracl-v1.0-en-dev.tsv"),
           ("miracl/miracl", "miracl-v1.0-en/qrels", "qrels.miracl-v1.0-en-dev.tsv")]


def listing(repo, folder):
    with urllib.request.urlopen(f"{HF}/api/datasets/{repo}/tree/main/{folder}", timeout=60) as r:
        return json.load(r)


def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(8 << 20), b""):
            h.update(block)
    return h.hexdigest()


def main():
    (ROOT / "ok").mkdir(parents=True, exist_ok=True)
    files = []
    for repo, folder, only in SOURCES:
        for e in listing(repo, folder):
            if e["type"] == "file" and (only is None or e["path"].endswith(only)):
                files.append(dict(repo=repo, path=e["path"], size=e["size"], sha256=(e.get("lfs") or {}).get("oid")))
    (ROOT / "MANIFEST.json").write_text(json.dumps(files, indent=1))
    print(json.dumps(dict(files=len(files), bytes=sum(f["size"] for f in files))), flush=True)
    for f in files:
        name = Path(f["path"]).name
        ok, out = ROOT / "ok" / f"{name}.ok", ROOT / "raw" / f["path"]
        if ok.exists():
            continue
        out.parent.mkdir(parents=True, exist_ok=True)
        for attempt in range(100):
            # a connection slower than 1 MB/s for 20 s is dropped and resumed on a new one
            subprocess.run(["curl", "-sfL", "--retry", "5", "--speed-limit", "1000000", "--speed-time", "20", "-C", "-",
                            "-o", str(out), f"{HF}/datasets/{f['repo']}/resolve/main/{f['path']}"])
            if out.exists() and out.stat().st_size == f["size"]:
                break
            if out.exists() and out.stat().st_size > f["size"]:
                out.unlink()
            time.sleep(3)
        assert out.stat().st_size == f["size"], (name, out.stat().st_size, f["size"])
        if f["sha256"]:
            assert sha(out) == f["sha256"], name
        ok.write_text(json.dumps(dict(name=name, size=f["size"], sha256=f["sha256"], t=time.time())))
        print(json.dumps(dict(done=name, size=f["size"])), flush=True)
    (ROOT / "DOWNLOAD_DONE").write_text(str(time.time()))
    print("DOWNLOAD_DONE", flush=True)


if __name__ == "__main__":
    main()
