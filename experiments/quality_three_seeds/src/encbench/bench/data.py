"""BEIR dataset download, provenance, and streaming access.

Layout per dataset under data/<name>/:
  docs_ordered.jsonl   one line per doc: {"i": idx, "id": <docid>, "t": <title + " " + text>}
                       ordered by sorted(doc_id); this file is the corpus every encoder sees
  queries.jsonl        raw BEIR queries file
  qrels_<split>.tsv    raw BEIR qrels file
  _stats.json          n_docs, n_queries, n_qrels, corpus_sha256 (of the BEIR corpus.jsonl
                       as downloaded), byte sizes; written once
The original corpus.jsonl is deleted after docs_ordered.jsonl is built (disk discipline);
its sha256 is recorded first.
"""
import csv
import json
import os

from . import registry
from .util import BASE, atomic_write_json, read_json, sha256_file

DATA = os.path.join(BASE, "data")


def ensure_dataset(name: str, log) -> dict:
    import fcntl
    _lk = open(f"/tmp/_ds_lock_{name}", "w")
    fcntl.flock(_lk, fcntl.LOCK_EX)
    try:
        return _ensure_dataset_locked(name, log)
    finally:
        fcntl.flock(_lk, fcntl.LOCK_UN)
        _lk.close()


def _ensure_dataset_locked(name: str, log) -> dict:
    info = registry.DATASET[name]
    ddir = os.path.join(DATA, name)
    stats_path = os.path.join(ddir, "_stats.json")
    if os.path.exists(stats_path):
        stats = read_json(stats_path)
        if os.path.exists(os.path.join(ddir, "docs_ordered.jsonl")):
            return stats
        log.info(f"{name}: docs_ordered.jsonl was GC'd; rebuilding")
        prev_sha = stats["corpus_sha256"]
        os.remove(stats_path)
        stats = _ensure_dataset_locked(name, log)
        assert stats["corpus_sha256"] == prev_sha, \
            f"{name}: re-downloaded corpus sha changed! {stats['corpus_sha256']} != {prev_sha}"
        return stats

    os.makedirs(ddir, exist_ok=True)
    raw = os.path.join(ddir, "raw")
    if not os.path.exists(os.path.join(raw, info["beir"], "corpus.jsonl")):
        from beir import util as beir_util
        url = registry.BEIR_URL.format(info["beir"])
        log.info(f"downloading {url}")
        beir_util.download_and_unzip(url, raw)
        zp = os.path.join(raw, info["beir"] + ".zip")
        if os.path.exists(zp):
            os.remove(zp)

    src = os.path.join(raw, info["beir"])
    corpus_file = os.path.join(src, "corpus.jsonl")
    log.info("hashing corpus.jsonl")
    corpus_sha = sha256_file(corpus_file)

    # build docs_ordered.jsonl (sorted by doc id, deterministic)
    log.info("building docs_ordered.jsonl")
    offsets = {}
    with open(corpus_file, "rb") as f:
        pos = f.tell()
        for line in f:
            did = json.loads(line)["_id"]
            offsets[did] = pos
            pos = f.tell()
    doc_ids = sorted(offsets)
    n_empty = 0
    out = os.path.join(ddir, "docs_ordered.jsonl")
    with open(corpus_file, "rb") as f, open(out + ".tmp", "w") as g:
        for i, did in enumerate(doc_ids):
            f.seek(offsets[did])
            d = json.loads(f.readline())
            text = (d.get("title") or "").strip()
            body = (d.get("text") or "").strip()
            text = (text + " " + body).strip() if text else body
            if not text:
                n_empty += 1
            g.write(json.dumps({"i": i, "id": did, "t": text}) + "\n")
    os.replace(out + ".tmp", out)

    # move queries + qrels up, then drop the raw dir
    os.replace(os.path.join(src, "queries.jsonl"), os.path.join(ddir, "queries.jsonl"))
    split = info["split"]
    os.replace(os.path.join(src, "qrels", split + ".tsv"),
               os.path.join(ddir, f"qrels_{split}.tsv"))
    import shutil
    shutil.rmtree(raw, ignore_errors=True)

    queries, qrels = load_queries_qrels(name)
    stats = dict(
        name=name, beir_name=info["beir"], split=split,
        n_docs=len(doc_ids), n_queries=len(queries),
        n_qrels=sum(len(v) for v in qrels.values()),
        n_empty_docs=n_empty, corpus_sha256=corpus_sha,
        docs_ordered_bytes=os.path.getsize(out),
    )
    if stats["n_docs"] != info["docs"]:
        log.warning(f"{name}: doc count {stats['n_docs']} != expected {info['docs']}")
    atomic_write_json(stats_path, stats)
    return stats


def load_queries_qrels(name: str):
    """Queries filtered to those with qrels, like beir.GenericDataLoader."""
    ddir = os.path.join(DATA, name)
    split = registry.DATASET[name]["split"]
    qrels = {}
    with open(os.path.join(ddir, f"qrels_{split}.tsv")) as f:
        rd = csv.reader(f, delimiter="\t")
        header = next(rd)
        assert header[0].lower().startswith("query"), header
        for qid, did, score in rd:
            qrels.setdefault(qid, {})[did] = int(score)
    queries = {}
    with open(os.path.join(ddir, "queries.jsonl")) as f:
        for line in f:
            d = json.loads(line)
            if d["_id"] in qrels:
                queries[d["_id"]] = d["text"]
    assert len(queries) == len(qrels), (len(queries), len(qrels))
    return queries, qrels


def iter_docs(name: str, lo: int = 0, hi: int = None):
    """Yield (idx, doc_id, text) from docs_ordered.jsonl for idx in [lo, hi)."""
    with open(os.path.join(DATA, name, "docs_ordered.jsonl")) as f:
        for line in f:
            d = json.loads(line)
            if d["i"] < lo:
                continue
            if hi is not None and d["i"] >= hi:
                break
            yield d["i"], d["id"], d["t"]


def doc_ids(name: str) -> list:
    return [did for _, did, _ in iter_docs(name)]
