"""SAQ encoding (2 bits, or BITS) and first-stage search for one AToMiC build, as the Wiki6M codec_search_img.py: bin/saq_aligned_seed
encode with COURIER_SAQ_SEED = 20260915 + s - 1, then the campaign's frozen search binary at every p of the grid.
usage: codec_search_img.py S [BITS]   (BITS other than 2 suffix the outputs with _bBITS)"""
import csv, json, math, os, shutil, subprocess, sys, time
from pathlib import Path
import numpy as np
from common import BUILDS, GRID, QSET, save, sha

R = Path("/encore/runs/quality_seeds_0930")
SRC = Path("/encore/runs/eval_0916/quality_source_1789487068")
LIB = "/encore/runs/campaign_0915/codec_deps/usr/lib/x86_64-linux-gnu"
SEARCH_SHA = "ff4316475194d4f56687840d88d8191631230a99a0c978b13157a9fba6616f9b"
POLICY = "strict_cap1.5"
FLOOR = 20 << 30


def main():
    s = int(sys.argv[1])
    BITS = sys.argv[2] if len(sys.argv) > 2 else "2"
    tag = "" if BITS == "2" else f"_b{BITS}"
    build = BUILDS / f"s{s}"
    if (build / f"codec_search{tag}.done.json").exists():
        print("already done"); return
    assert sha(SRC / "search") == SEARCH_SHA
    saq_seed = 20260915 + s - 1
    env = dict(os.environ, LD_LIBRARY_PATH=LIB, COURIER_SAQ_SEED=str(saq_seed), OMP_NUM_THREADS="4")
    codecs = build / "codecs"; codecs.mkdir(exist_ok=True)
    log = (build / "codec_search.log").open("a")

    def run(label, command):
        while shutil.disk_usage(build).free < FLOOR:
            time.sleep(60)
        t0 = time.time()
        p = subprocess.run([str(v) for v in command], env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        tail = [l for l in p.stdout.splitlines() if not l.startswith(("encoded ", "queried "))]
        log.write(json.dumps(dict(label=label, code=p.returncode, seconds=time.time() - t0, output=tail[-20:])) + "\n"); log.flush()
        if p.returncode:
            raise RuntimeError(f"{label} exit {p.returncode}: {tail[-5:]}")
        return tail

    prepared = build / f"prepared_{QSET}"
    meta = json.loads((prepared / "prepared.done.json").read_text())
    n, nq = meta["N"], meta["NQ"]
    prefix = codecs / f"{POLICY}__saq_b{BITS}"
    if not Path(str(prefix) + ".codec.json").exists():
        out = run("encode", [R / "bin/saq_aligned_seed", "encode", prepared, n, 768, 4096, POLICY, BITS, prefix])
        assert f"saq_srand_seed {saq_seed}" in out, out
    info = json.loads(Path(str(prefix) + ".codec.json").read_text())
    assert info["serialized_all_bytes_equal"] and info["packed_roundtrip_mismatches"] == 0
    assert info["reloaded_estimator_max_error"] <= 1e-5 and info["N"] == n
    assignment = np.fromfile(prepared / f"assignment_{POLICY}.u32", dtype=np.uint32)
    qids = json.loads((prepared / "query_ids.json").read_text())
    ids = json.loads((prepared / "doc_ids.json").read_text())
    probes = np.load(prepared / "qcells.npy")
    cands = build / f"candidate_files_{QSET}"; cands.mkdir(exist_ok=True)
    configs = []
    for p in GRID:
        name = f"{POLICY}__saq_b{BITS}__p{p}"
        target = cands / name
        run(f"{QSET}_{name}", [SRC / "search", prepared, n, nq, POLICY, prefix, prepared / "probes.u32", p, target])
        sm = json.loads(Path(str(target) + ".search.json").read_text())
        assert sm["failure_count"] == 0 and sm["all_wire_IDs_checked"] == n
        routed, estimate, prior = {q: [] for q in qids}, {q: [] for q in qids}, {q: math.inf for q in qids}
        with Path(str(target) + ".candidates.tsv").open() as f:
            for row in csv.DictReader(f, delimiter="\t"):
                qi, di, value = int(row["query_row"]), int(row["document_row"]), float(row["cosine_estimate"])
                q = qids[qi]
                assert math.isfinite(value) and value <= prior[q] + 1e-7 and assignment[di] in probes[qi, :p]
                prior[q] = value; routed[q].append(ids[di]); estimate[q].append(value)
        configs.append(dict(name=name, policy=POLICY, selector="saq_b" + BITS, p=p, routed=routed, estimate=estimate,
                            boundary_ties=sum(v["boundary_distance_tie"] for v in sm["queries"]),
                            total_scored_pool_records=sm["total_scored_pool_records"]))
    save(build / f"saq_candidates_{QSET}{tag}.json", dict(qids=qids, configs=configs))
    save(build / f"codec_search{tag}.done.json", dict(system_seed=s, bits=int(BITS), saq_srand_seed=saq_seed, codec=info,
                                                packed_sha256=sha(str(prefix) + ".packed.bin"), finished=time.time()))
    print("codec_search done", s, BITS, flush=True)


if __name__ == "__main__":
    main()
