#!/usr/bin/env python3
"""Download the public inputs of the experiments: model checkpoints and datasets, at the revisions our runs used.

Written for the artifact release; it is not part of any measured pipeline. Our runs fetched these inputs with their
own scripts (named below and in each experiment's README); this tool collects the sources in one place.

usage:
  python tools/fetch_inputs.py                          list what would be fetched (no network access)
  python tools/fetch_inputs.py --run --dest R           download everything under R
  python tools/fetch_inputs.py --run --dest R --only models
  python tools/fetch_inputs.py --run --dest R --only beir          the six BEIR archives (standard library only)
  python tools/fetch_inputs.py --run --dest R --only nq lightonai/DenseOn miracl/miracl-corpus

R is the directory that replaces /encore in the relocated scripts (`python tools/relocate.py --root R ...`). Each
input goes where those scripts read it:
  models    R/base/hf_cache/hub/models--<org>--<name>/snapshots/<revision>/, the Hugging Face cache that the scripts
            read with HF_HOME=/encore/base/hf_cache (most scripts set it themselves, and many name the snapshot folder)
  BEIR      R/base/encbench/data/<corpus>/raw/<name>/, where bench/data.py of experiments/quality_three_seeds looks
  MIRACL    R/archive/miracl/raw/, the folder that experiments/miracl/src/download.py filled and convert.py reads
  AToMiC    R/scratch/atomic/{topics,nist2023,images}/, the folders of experiments/atomic/src/download/download.py

Models and the hub datasets (MIRACL, AToMiC) need `pip install huggingface_hub`. AToMiC's images are gated: accept
their terms on the hub first; about 163 GiB. jina-clip-v2 loads its implementation as remote code from the two
repositories listed in configs/models.json; the tool fetches them at the recorded revisions into the same cache, but
our runs let transformers resolve that code at the first load, with network access
(experiments/wiki6m_infoseek/src/imgquery/smoke_clip.py), and the later scripts ran with HF_HUB_OFFLINE=1.

BEIR: our runs downloaded the archives of the BEIR download server
(https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/<name>.zip) with
experiments/quality_three_seeds/src/encbench/bench/data.py. The archives carry no version, so this tool checks the
sha256 of each corpus.jsonl against the value our run recorded
(experiments/quality_three_seeds/results/inputs/beir_prepared/<corpus>/_stats.json) and reports any difference. With
the bench package at R/base/encbench/bench/ (`python tools/relocate.py ... --stage` puts it there),
bench.data.ensure_dataset(<corpus>, log) then skips its own download, writes docs_ordered.jsonl (documents in the
order of their ids sorted as strings), queries.jsonl, qrels_<split>.tsv and _stats.json, and deletes the unpacked
archive. That function locks with fcntl, so it runs on Linux or macOS.

MIRACL: our download (experiments/miracl/src/download.py) took the corpus and the development topics and judgments;
the training topics and judgments that select p were in the same raw folder, fetched in a way that was not recorded
(experiments/miracl/README.md gives their sha256). This tool fetches all topics and judgments of miracl-v1.0-en.

InfoSeek and Wiki6M are not fetched: our runs used files of the InfoSeek release and a copy of the M2KR image archive
whose download was not recorded (docs/DATA.md, experiments/wiki6m_infoseek/README.md).
"""
import argparse
import hashlib
import json
import shutil
import sys
import urllib.request
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BEIR_URL = "https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/{}"
STATS = ROOT / "experiments" / "quality_three_seeds" / "results" / "inputs" / "beir_prepared"
CORPUS_NAME = {"NQ": "nq", "HotpotQA": "hotpotqa", "MS MARCO": "msmarco", "FEVER": "fever",
               "Climate-FEVER": "climate-fever", "DBpedia": "dbpedia"}
MODEL_CACHE = "base/hf_cache/hub"

HUB_DATASETS = [
    # (hub id, revision or None, folder under R, note)
    ("miracl/miracl-corpus", "d921ec7e349ce0d28daf30b2da9da5ee698bef0d", "archive/miracl/raw",
     "MIRACL corpus; our run fetched branch main on 2026-11-05 (no commit there since 2023-01-05), only "
     "miracl-corpus-v1.0-en/; sha256 of the 66 files in experiments/miracl/results/MANIFEST.json"),
    ("miracl/miracl", None, "archive/miracl/raw",
     "MIRACL topics and judgments (miracl-v1.0-en/topics, qrels); our run fetched branch main on 2026-11-05 (commit "
     "not recorded); sizes in experiments/miracl/results/MANIFEST.json, training files by sha256 in experiments/miracl/README.md"),
    ("TREC-AToMiC/TREC-2023-Text-to-Image", "55e4567289a74ddb0c809a221cc95f8c84d03365", "scratch/atomic/topics",
     "AToMiC topics"),
    ("TREC-AToMiC/atomic2023-small_text2image", "4316e0c5513cb9f46b8256dc5fc53da82dfa7ef3", "scratch/atomic/nist2023",
     "AToMiC NIST 2023 queries and judgments"),
    ("TREC-AToMiC/AToMiC-Images-v0.2", "dac7bbcb9c7deeb898b12859a2ea9d5b0c1ecc91", "scratch/atomic/images",
     "AToMiC images, gated, about 163 GiB"),
]
ALLOW = {"miracl/miracl-corpus": ["miracl-corpus-v1.0-en/*"],
         "miracl/miracl": ["miracl-v1.0-en/topics/*", "miracl-v1.0-en/qrels/*"]}


def beir_rows():
    corpora = json.loads((ROOT / "configs" / "corpora.json").read_text(encoding="utf-8"))["workloads"]
    rows = []
    for w in corpora:
        if "beir_archive" not in w:
            continue
        corpus = CORPUS_NAME[w["name"]]
        stats = json.loads((STATS / corpus / "_stats.json").read_text(encoding="utf-8"))
        assert stats["corpus_sha256"] == w["corpus_jsonl_sha256"], corpus
        rows.append(("beir", corpus, w["beir_archive"], f"base/encbench/data/{corpus}/raw",
                     f"BEIR {stats['beir_name']} ({w['split']}): corpus.jsonl sha256 {stats['corpus_sha256'][:12]}..., "
                     f"{stats['n_docs']:,} documents, {stats['n_queries']:,} judged queries"))
    return rows


def plan():
    models = json.loads((ROOT / "configs" / "models.json").read_text(encoding="utf-8"))["models"]
    rows = [("model", m["hub_id"], m["revision"], MODEL_CACHE, m["role"]) for m in models]
    for m in models:
        for rc in m.get("remote_code", []):
            rows.append(("model", rc["hub_id"], rc["revision"], MODEL_CACHE, f"remote code of {m['hub_id']}"))
    rows += beir_rows()
    rows += [("dataset", h, r, folder, n) for h, r, folder, n in HUB_DATASETS]
    return rows


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(8 << 20), b""):
            h.update(block)
    return h.hexdigest()


def fetch_beir(corpus, archive, raw, url=BEIR_URL):
    """Download and unpack one BEIR archive into raw; return whether corpus.jsonl has our run's sha256."""
    stats = json.loads((STATS / corpus / "_stats.json").read_text(encoding="utf-8"))
    raw.mkdir(parents=True, exist_ok=True)
    zpath = raw / archive
    if not zpath.exists():
        print("fetching", url.format(archive), "->", zpath, flush=True)
        with urllib.request.urlopen(url.format(archive), timeout=120) as r, open(str(zpath) + ".part", "wb") as f:
            shutil.copyfileobj(r, f, 8 << 20)
        Path(str(zpath) + ".part").replace(zpath)
    with zipfile.ZipFile(zpath) as z:
        z.extractall(raw)
    got = sha256(raw / stats["beir_name"] / "corpus.jsonl")
    same = got == stats["corpus_sha256"]
    print(f"{corpus}: corpus.jsonl sha256 {got} {'equals' if same else 'DIFFERS FROM'} the value our run recorded"
          f"{'' if same else ' (' + stats['corpus_sha256'] + ')'}", flush=True)
    zpath.unlink()
    return same


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", action="store_true", help="download (default: only list)")
    ap.add_argument("--dest", default="encore_root", help="the directory R that replaces /encore")
    ap.add_argument("--only", nargs="*", help="'models', 'datasets', 'beir', BEIR corpus names, or hub ids")
    args = ap.parse_args()
    rows = plan()
    if args.only:
        keep = set(args.only)
        rows = [r for r in rows if r[0] + "s" in keep or r[0] in keep or r[1] in keep
                or (r[0] == "beir" and "datasets" in keep)]
    for kind, name, rev, folder, note in rows:
        print(f"{kind:8s} {name:55s} {rev or '(current revision)':42s} R/{folder}  {note}")
    if not args.run:
        print(f"\n{len(rows)} items; add --run --dest R to download")
        return 0
    dest = Path(args.dest)
    differ = []
    for kind, name, rev, folder, note in rows:
        if kind == "beir":
            if not fetch_beir(name, rev, dest / folder):
                differ.append(name)
            continue
        from huggingface_hub import snapshot_download  # imported only when downloading from the hub
        print("fetching", name, rev or "current", "->", dest / folder, flush=True)
        if kind == "model":
            snapshot_download(name, revision=rev, cache_dir=str(dest / folder))
        else:
            snapshot_download(name, revision=rev, repo_type="dataset", local_dir=str(dest / folder),
                              allow_patterns=ALLOW.get(name))
    if differ:
        print("BEIR corpora whose corpus.jsonl differs from the one our runs read:", ", ".join(differ))
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
