"""COURIER SAQ1 on the image-query test set (InfoSeek images -> Wiki6M texts), on the image campaign's three k-means builds:
SAQ1 encode with that build's SAQ seed (as codec_search_img.py, bits 1 instead of 2), search at the selected p=64,
jina-reranker-m0 on the top 32, metrics with score_img.py's definitions. Reads the campaign, writes only under OUT.
usage: saq1_img.py search S | pairs | ce K N | metrics"""
import csv, gzip, json, math, os, shutil, subprocess, sys, time
from pathlib import Path
import numpy as np

IMG = Path("/encore/runs/imgquery_infoseek_1103")
sys.path.insert(0, str(IMG / "src"))
from common import BUILDS, GZ, SEEDS, record, save, sha  # noqa: E402
from score_img import RERANKER, load, mean, metric  # noqa: E402

R = Path("/encore/runs/quality_seeds_0930")
SRC = Path("/encore/runs/eval_0916/quality_source_1789487068")
LIB = "/encore/runs/campaign_0915/codec_deps/usr/lib/x86_64-linux-gnu"
SEARCH_SHA = "ff4316475194d4f56687840d88d8191631230a99a0c978b13157a9fba6616f9b"
POLICY, BITS, P = "strict_cap1.5", "1", 64
OUT = Path("/encore/runs/released_saq1img_1103/imgsaq1")
CE_OUT = OUT / "ce"
FLOOR = 32 << 30


def search(s):
    build, out = BUILDS / f"s{s}", OUT / f"s{s}"
    if (out / "search.done.json").exists():
        print("already done"); return
    assert sha(SRC / "search") == SEARCH_SHA
    saq_seed = 20260915 + s - 1
    env = dict(os.environ, LD_LIBRARY_PATH=LIB, COURIER_SAQ_SEED=str(saq_seed), OMP_NUM_THREADS="4")
    out.mkdir(parents=True, exist_ok=True)
    log = (out / "search.log").open("a")

    def run(label, command):
        while shutil.disk_usage(out).free < FLOOR:
            time.sleep(60)
        t0 = time.time()
        p = subprocess.run([str(v) for v in command], env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        tail = [l for l in p.stdout.splitlines() if not l.startswith(("encoded ", "queried "))]
        log.write(json.dumps(dict(label=label, code=p.returncode, seconds=time.time() - t0, output=tail[-20:])) + "\n"); log.flush()
        if p.returncode:
            raise RuntimeError(f"{label} exit {p.returncode}: {tail[-5:]}")
        return tail

    dev, test = build / "prepared_dev", build / "prepared_test"
    n = json.loads((dev / "prepared.done.json").read_text())["N"]
    prefix = out / f"{POLICY}__saq_b{BITS}"
    if not Path(str(prefix) + ".codec.json").exists():
        o = run("encode", [R / "bin/saq_aligned_seed", "encode", dev, n, 768, 4096, POLICY, BITS, prefix])
        assert f"saq_srand_seed {saq_seed}" in o, o
    info = json.loads(Path(str(prefix) + ".codec.json").read_text())
    assert info["serialized_all_bytes_equal"] and info["packed_roundtrip_mismatches"] == 0
    assert info["reloaded_estimator_max_error"] <= 1e-5 and info["N"] == n
    assignment = np.fromfile(dev / f"assignment_{POLICY}.u32", dtype=np.uint32)
    qids = json.loads((test / "query_ids.json").read_text())
    ids = json.loads((test / "doc_ids.json").read_text())
    probes = np.load(test / "qcells.npy")
    target = out / f"{POLICY}__saq_b{BITS}__p{P}"
    run("test_search", [SRC / "search", test, n, 400, POLICY, prefix, test / "probes.u32", P, target])
    sm = json.loads(Path(str(target) + ".search.json").read_text())
    assert sm["failure_count"] == 0 and sm["all_wire_IDs_checked"] == n
    routed, estimate, prior = {q: [] for q in qids}, {q: [] for q in qids}, {q: math.inf for q in qids}
    with Path(str(target) + ".candidates.tsv").open() as f:
        for row in csv.DictReader(f, delimiter="\t"):
            qi, di, value = int(row["query_row"]), int(row["document_row"]), float(row["cosine_estimate"])
            q = qids[qi]
            assert math.isfinite(value) and value <= prior[q] + 1e-7 and assignment[di] in probes[qi, :P]
            prior[q] = value; routed[q].append(ids[di]); estimate[q].append(value)
    save(out / "candidates_test.json", dict(qids=qids, p=P, routed=routed, estimate=estimate,
                                            boundary_ties=sum(v["boundary_distance_tie"] for v in sm["queries"]),
                                            total_scored_pool_records=sm["total_scored_pool_records"]))
    save(out / "search.done.json", dict(system_seed=s, saq_srand_seed=saq_seed, codec=info,
                                        packed_sha256=sha(str(prefix) + ".packed.bin"), finished=time.time()))
    print("search done", s, flush=True)


def old_scores():
    scores = {}
    for f in sorted((IMG / "ce").glob("scores_*.json")):
        scores.update(json.loads(f.read_text()))
    return scores


def pairs():
    CE_OUT.mkdir(parents=True, exist_ok=True)
    d, have = load("test"), old_scores()
    need = set()
    for s in SEEDS:
        routed = json.loads((OUT / f"s{s}/candidates_test.json").read_text())["routed"]
        need.update((q, doc) for q in d["qids"] for doc in routed[q][:32] if f"test|{q}|{doc}" not in have)
    docs = {doc for _, doc in need}
    old = json.loads((IMG / "ce/texts.json").read_text())
    texts = {doc: old[doc] for doc in docs if doc in old}
    if len(texts) < len(docs):
        with gzip.open(GZ, "rt", encoding="utf-8") as f:
            for line in f:
                i = line.find('"wikidata_id": "') + 16
                wid = line[i:line.index('"', i)]
                if wid in docs and wid not in texts:
                    texts[wid] = record(json.loads(line))
    assert len(texts) == len(docs), (len(texts), len(docs))
    save(CE_OUT / "texts.json", texts)
    save(CE_OUT / "pairs.json", [[q, doc, d["images"][q]] for q, doc in sorted(need)])
    print("pairs", len(need), "docs", len(docs), "reused", len(have), flush=True)


def ce(k, n):
    import torch
    from transformers import AutoModel
    from transformers.models.qwen2_vl.modeling_qwen2_vl import Qwen2VLForConditionalGeneration
    forward = Qwen2VLForConditionalGeneration.forward

    def drop(self, *a, **kw):
        kw.pop("mm_token_type_ids", None)
        return forward(self, *a, **kw)
    Qwen2VLForConditionalGeneration.forward = drop
    model = AutoModel.from_pretrained(RERANKER, torch_dtype=torch.bfloat16, trust_remote_code=True,
                                      attn_implementation="eager").to("cuda").eval()
    texts = json.loads((CE_OUT / "texts.json").read_text())
    work = json.loads((CE_OUT / "pairs.json").read_text())
    queries = sorted({q for q, _, _ in work})
    mine = set(queries[k::n])
    work = [w for w in work if w[0] in mine]
    out_path = CE_OUT / f"scores_{k:02d}.json"
    scores = json.loads(out_path.read_text()) if out_path.exists() else {}
    t0, done = time.time(), 0
    for i in range(0, len(work), 16):
        batch = [w for w in work[i:i + 16] if f"test|{w[0]}|{w[1]}" not in scores]
        if not batch:
            continue
        with torch.no_grad():
            v = model.compute_score([[img, texts[doc]] for _, doc, img in batch], query_type="image", doc_type="text", batch_size=16)
        for w, s in zip(batch, np.atleast_1d(np.asarray(v, dtype=np.float64)).tolist()):
            scores[f"test|{w[0]}|{w[1]}"] = s
        done += len(batch)
        if (i // 16) % 50 == 0:
            save(out_path, scores)
            print(json.dumps(dict(worker=k, done=done, of=len(work), pairs_per_s=round(done / (time.time() - t0), 2))), flush=True)
    save(out_path, scores)
    print("ce done", k, len(scores), flush=True)


def metrics():
    d, scores = load("test"), old_scores()
    for f in sorted(CE_OUT.glob("scores_*.json")):
        scores.update(json.loads(f.read_text()))
    rels = {q: {doc: float(g) for doc, g in d["rels"][q].items() if g > 0} for q in d["qids"]}

    def rerank(q, lst):
        return sorted(lst[:32], key=lambda doc: (-scores[f"test|{q}|{doc}"], doc))

    per = {}
    for s in SEEDS:
        c = json.loads((OUT / f"s{s}/candidates_test.json").read_text())["routed"]
        per[f"s{s}_saq1_est"] = mean([metric(c[q], rels[q], c[q], d["exact10"][q], c[q]) for q in d["qids"]])
        per[f"s{s}_saq1_ce"] = mean([metric(rerank(q, c[q]), rels[q], c[q]) for q in d["qids"]])
        sq = d["saq"][s][P]
        per[f"s{s}_saq2_ce_recheck"] = mean([metric(rerank(q, sq[q]), rels[q], sq[q]) for q in d["qids"]])
    summary = {arm: mean([per[f"s{s}_{arm}"] for s in SEEDS]) for arm in ("saq1_est", "saq1_ce", "saq2_ce_recheck")}
    ref = json.loads((IMG / "results/RESULTS.json").read_text())["summary"][f"p{P}_saq2_ce_mean3"]
    summary["saq2_recheck_minus_reported"] = {k: summary["saq2_ce_recheck"][k] - ref[k] for k in ref}
    codec = {s: json.loads((OUT / f"s{s}/search.done.json").read_text())["codec"] for s in SEEDS}
    save(OUT / "RESULTS.json", dict(summary=summary, per_seed=per, codec=codec, finished=time.time()))
    lines = ["| arm (test 400, p=64) | s1/s2/s3 nDCG@10 | nDCG@10 | MRR@10 | Hit@10 | Crecall@32 | ANN top-10 |", "|---|---|---|---|---|---|---|"]
    for arm in ("saq1_est", "saq1_ce", "saq2_ce_recheck"):
        m = summary[arm]
        seeds = "/".join(f"{100 * per[f's{s}_{arm}']['ndcg10']:.2f}" for s in SEEDS)
        lines.append(f"| {arm} | {seeds} | " + " | ".join(f"{100 * m[k]:.2f}" if k in m else "-" for k in
                                                    ("ndcg10", "mrr10", "hit10", "crecall32", "ann_top10_agreement")) + " |")
    lines.append(f"\nSAQ2 + CE recheck minus reported mean3: {json.dumps(summary['saq2_recheck_minus_reported'])}")
    (OUT / "TABLE.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines), flush=True)


if __name__ == "__main__":
    {"search": lambda: search(int(sys.argv[2])), "pairs": pairs, "metrics": metrics}.get(
        sys.argv[1], lambda: ce(int(sys.argv[2]), int(sys.argv[3])))()
