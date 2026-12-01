"""MIRACL-en into the format of encbench/data/<ds> that the published encoder reads: docs_ordered.jsonl rows
{"i": row, "id": docid, "t": title + " " + text} in the order of docs-0 .. docs-65.jsonl.gz, doc_ids.json, and the dev
topics and qrels as query_ids.json, query_texts.json and qrels.json {qid: {docid: grade}}. usage: convert.py ROOT"""
import gzip, hashlib, json, sys, time
from pathlib import Path

ROOT = Path(sys.argv[1])
RAW = ROOT / "raw"
OUT = ROOT / "data"


def save(path, value):
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(value, ensure_ascii=False), encoding="utf-8")
    tmp.replace(path)


def main():
    assert (ROOT / "DOWNLOAD_DONE").exists()
    OUT.mkdir(exist_ok=True)
    if (OUT / "CONVERT.json").exists():
        print("already done"); return
    t0 = time.time()
    files = sorted((RAW / "miracl-corpus-v1.0-en").glob("docs-*.jsonl.gz"), key=lambda p: int(p.name.split("-")[1].split(".")[0]))
    assert len(files) == 66
    ids, digest = [], hashlib.sha256()
    with (OUT / "docs_ordered.jsonl.tmp").open("wb") as f:
        for path in files:
            with gzip.open(path, "rt", encoding="utf-8") as g:
                for line in g:
                    item = json.loads(line)
                    text = " ".join(x for x in (item["title"], item["text"]) if x)
                    row = (json.dumps(dict(i=len(ids), id=item["docid"], t=text), ensure_ascii=False) + "\n").encode("utf-8")
                    f.write(row)
                    digest.update(row)
                    ids.append(item["docid"])
            print(json.dumps(dict(file=path.name, rows=len(ids))), flush=True)
    assert len(ids) == len(set(ids)) == 32_893_221, len(ids)
    (OUT / "docs_ordered.jsonl.tmp").rename(OUT / "docs_ordered.jsonl")
    save(OUT / "doc_ids.json", ids)

    topics = {}
    for line in (RAW / "miracl-v1.0-en/topics/topics.miracl-v1.0-en-dev.tsv").read_text(encoding="utf-8").splitlines():
        qid, text = line.split("\t", 1)
        topics[qid] = text
    qrels = {}
    for line in (RAW / "miracl-v1.0-en/qrels/qrels.miracl-v1.0-en-dev.tsv").read_text(encoding="utf-8").splitlines():
        qid, _, docid, grade = line.split("\t")
        qrels.setdefault(qid, {})[docid] = int(grade)
    known = set(ids)
    assert set(qrels) == set(topics), (len(qrels), len(topics))
    assert all(d in known for r in qrels.values() for d in r)
    qids = list(topics)
    assert all(any(g > 0 for g in qrels[q].values()) for q in qids)
    save(OUT / "query_ids.json", qids)
    save(OUT / "query_texts.json", topics)
    save(OUT / "qrels.json", {q: qrels[q] for q in qids})
    save(OUT / "CONVERT.json", dict(N=len(ids), NQ=len(qids), corpus_sha256=digest.hexdigest(),
                                    judged=sum(len(r) for r in qrels.values()),
                                    relevant=sum(g > 0 for r in qrels.values() for g in r.values()),
                                    grades=sorted({g for r in qrels.values() for g in r.values()}), seconds=time.time() - t0))
    print("convert done", len(ids), len(qids), time.time() - t0, flush=True)


if __name__ == "__main__":
    main()
