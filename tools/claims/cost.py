"""Cost numbers stated in the running text: communication, server and client computation, storage, index download,
scaling, corpus updates and batch placement. Written for the artifact release; it is not part of any measured pipeline.

Covers the abstract, the introduction, Section 4.4, Sections 6.1, 6.3 and 6.5, the conclusion and supplementary
Sections C.4, C.7 and C.9. The late-interaction cost sentences of Section 6.4 are covered elsewhere.

The numbers come from four measurement series, which the notes name every time:
  series A   2026-11-19, experiments/pir_cost_same_backend (+ tiptoe_first_stage_cost): every PIR database of every
             system on InsPIRe with PBC batching, one bucket per database, ten queries after one warmup, server and
             client time = on-CPU seconds (schedstat); only the PACMANN graph-record bucket has three runs.
  series B   September, experiments/pir_buckets_nq: NQ buckets with real records, three targets after one warmup
             (60-core group: 30 targets x 3), wall-clock timers inside the driver.
  series C   2026-11-03, experiments/communication_as_designed: message sizes, each system as designed (PACMANN and
             PILLAR on Piano).
  series D   September single-number runs: experiments/server_cpu_and_client_time and experiments/corpus_update.
No per-search number below is an integrated run: every per-search figure is per-bucket measurements times public
bucket counts, and no end-to-end search latency was measured for any system.
"""
import math
import re
import statistics as st
import sys
from pathlib import Path

TABLES = Path(__file__).resolve().parent.parent / "tables"
sys.path.insert(0, str(TABLES))
import _cost_raw as raw  # noqa: E402
import table_comm_all  # noqa: E402
import table_comm_select as sel  # noqa: E402
import table_download  # noqa: E402
import table_swap_all  # noqa: E402

GIB, TIB = 2 ** 30, 2 ** 40
A = "experiments/pir_cost_same_backend"
B = "experiments/pir_buckets_nq"
C = "experiments/communication_as_designed"
D = "experiments/server_cpu_and_client_time"
TT = "experiments/tiptoe_first_stage_cost"
IX = "experiments/index_download_and_scaling"
SIX = ("nq", "hotpotqa", "msmarco", "fever", "climate-fever", "dbpedia")

# Numbers of this group that no file of the release tree supports; the checker lists and counts them as not
# reproduced, and compares nothing.
NOT_REPRODUCED = []


def mib_range(values):
    return min(values), max(values)


def source_text(path):
    """Lines of an as-run source file without // comments."""
    return [line.split("//", 1)[0] for line in Path(path).read_text(encoding="utf-8").splitlines()]


def claims(root):
    out = []

    def add(**kw):
        out.append(kw)

    # ------------------------------------------------------------------------------------------- series A per search
    per = {ds: table_swap_all.per_search(root, ds) for ds in raw.TEXT7}
    mult = {sys_: {k: [per[ds][sys_][i] / per[ds]["Ours"][i] for ds in raw.TEXT7] for i, k in ((0, "mib"), (1, "srv"))}
            for sys_ in ("PACMANN", "PILLAR")}
    swap_src = [f"{A}/results/out/<shape>/VERIFIED.json", f"{A}/results/out_rep/rep1_*, rep2_*", f"{A}/src/SHAPES_PLAN.json"]
    series_a = ("series A (2026-11-19): per search = bucket queries x per-bucket measurement of the fullest bucket; server "
                "core-s = on-CPU seconds of the server process (schedstat), mean of ten queries; the PACMANN graph-record "
                "bucket is the mean of three runs, every other bucket a single run; baselines without the cross-encoder "
                "pay the K = 10 document round, ENCORE its R = 32 round; ratios of unrounded values, min and max over the "
                "seven text corpora")
    add(id="abstract-multiples", where="Abstract",
        text="the two protocols closest to it in quality need 2.8--31.7 times its communication and 1.0--14.5 times its server computation",
        printed=["2.8", "31.7", "1.0", "14.5"],
        computed=[min(mult["PACMANN"]["mib"] + mult["PILLAR"]["mib"]), max(mult["PACMANN"]["mib"] + mult["PILLAR"]["mib"]),
                  min(mult["PACMANN"]["srv"] + mult["PILLAR"]["srv"]), max(mult["PACMANN"]["srv"] + mult["PILLAR"]["srv"])],
        kind="derived", source=swap_src, note=series_a + "; PACMANN and PILLAR together")
    add(id="same-pir-multiples", where="Section 1; Section 4.4; Section 6.3; Section 8 (communication only)",
        text="PACMANN and PILLAR need 2.8--5.2 and 13.8--31.7 times its communication and 1.0--2.5 and 5.1--14.5 times its server computation",
        printed=["2.8", "5.2", "1.0", "2.5", "13.8", "31.7", "5.1", "14.5"],
        computed=[*mib_range(mult["PACMANN"]["mib"]), *mib_range(mult["PACMANN"]["srv"]),
                  *mib_range(mult["PILLAR"]["mib"]), *mib_range(mult["PILLAR"]["srv"])],
        kind="derived", source=swap_src, note=series_a)
    ours_mib = [per[ds]["Ours"][0] for ds in raw.TEXT7]
    ours_srv = [per[ds]["Ours"][1] for ds in raw.TEXT7]
    add(id="ours-per-search", where="Section 1; Section 8 (MiB)",
        text="A search of ENCORE costs 197--527 MiB and 232--753 server core-seconds on the text corpora",
        printed=[197, 527, 232, 753], computed=[*mib_range(ours_mib), *mib_range(ours_srv)], kind="derived", source=swap_src,
        note=series_a + "; ENCORE = cluster round + R = 32 round: 197.44 (Climate-FEVER) to 527.06 MiB (MIRACL), "
             "232.41 (NQ) to 753.48 core-s (MIRACL)")
    nq = raw.swap_shapes(root, "nq")
    add(id="sec6.5-server-core-s", where="Section 6.5; Supplement C.7",
        text="Summed over the fixed bucket counts, a search costs about 232 server core-seconds",
        printed=[232], computed=[raw.core_s(nq["ours_cluster"]) + raw.core_s(nq["ours_text32"])], kind="derived",
        source=[f"{A}/results/out/nq_ours_cluster/VERIFIED.json", f"{A}/results/out/nq_ours_text32/VERIFIED.json"],
        note="series A: 192 x 1.103407 + 48 x 0.428352 on-CPU core-s. The sentence follows the description of Table 7, "
             "but Table 7 is series B (wall clock, 192 x 1.087986 + 48 x 0.420566 = 229.08 s), and the 'about 225' of "
             "Supplement C.7 is series D (CPU time of a separate run): three measurements of the same quantity")
    add(id="sec6.5-baseline-core-s", where="Section 6.5",
        text="PACMANN and PILLAR spend 572 and 3,292 server core-seconds per search on NQ",
        printed=[572, "3,292"], computed=[per["nq"]["PACMANN"][1], per["nq"]["PILLAR"][1]], kind="derived", source=swap_src,
        note="series A, Table 4 (PACMANN 2,880 graph-record + 15 document bucket queries; PILLAR five databases + 15)")
    add(id="sec6.3-bucket-queries", where="Section 6.3",
        text="PACMANN and PILLAR make 2,895 and 19,887 bucket queries per search on NQ where ENCORE makes 240",
        printed=["2,895", "19,887", 240],
        computed=[nq["pacmann192_step"]["queries"] + nq["text10"]["queries"],
                  sum(nq[n]["queries"] for n in raw.PILLAR_SHAPES) + nq["text10"]["queries"],
                  nq["ours_cluster"]["queries"] + nq["ours_text32"]["queries"]],
        kind="configured", source=[f"{A}/src/SHAPES_PLAN.json"],
        note="public bucket counts of the plan, fixed by each protocol's parameters and the PBC rule: PACMANN 144 x 20 + 15; "
             "PILLAR 24 + 264 + 9,600 + 9,600 + 384 + 15; ENCORE 192 + 48")
    floor = []
    for ds in raw.TEXT7:
        floor += list(raw.swap_shapes(root, ds).values())
    floor += [raw.swap_shape(root, f"bin192_t250_rows{n}") for n in (2048, 4096)]
    add(id="sec6.3-bucket-query-floor", where="Section 6.3",
        text="a bucket query costs at least 0.31 MiB and 0.15 server core-seconds whatever its size",
        printed=["0.31", "0.15"], computed=[min((s["request"] + s["response"]) / raw.MIB for s in floor), min(s["server"] for s in floor)],
        kind="derived", source=swap_src,
        note="series A, minimum over the 65 bucket shapes of Tables S18 and S20: 304 + 12 KiB (PILLAR tree buckets) and "
             "0.1494 core-s (NQ PILLAR embedding blocks, a single run); a minimum over the measured shapes, not a bound of the scheme")
    plan = raw.swap_plan(root)
    step = plan["nq_pacmann192_step"]
    add(id="sec6.3-rounds", where="Section 6.3", text="ENCORE and Tiptoe each take two communication rounds, PACMANN 21",
        printed=[2, 2, 21],
        computed=[sum(1 for k in plan if k.startswith("nq_ours_")), 1 + 1, step["queries_per_search"] // step["buckets"] + 1],
        kind="configured", source=[f"{A}/src/SHAPES_PLAN.json"],
        note="number words printed as 'two'; ENCORE: cluster round + text round; Tiptoe: its ranking exchange + the "
             "document round (its hint-token exchange does not depend on the query); PACMANN: 2,880 / 144 = 20 graph "
             "rounds + the document round")
    k10 = {ds: raw.swap_shape(root, f"{ds}_text10") for ds in raw.TEXT7}
    r32 = {ds: raw.swap_shape(root, f"{ds}_ours_text32") for ds in raw.TEXT7}
    d_mib = [raw.mib(r32[ds]) - raw.mib(k10[ds]) for ds in raw.TEXT7]
    d_srv = [raw.core_s(r32[ds]) - raw.core_s(k10[ds]) for ds in raw.TEXT7]
    add(id="sec6.1-document-rounds", where="Section 6.1",
        text="the same K=10 InsPIRe document round, 8.14 to 19.57 MiB, ... the R=32 round of ENCORE instead, 20.06 to 38.06 MiB: "
             "12 to 18 MiB more per search for every baseline, and from 7 fewer to 29 more server core-seconds",
        printed=["8.14", "19.57", "20.06", "38.06", 12, 18, -7, 29],
        computed=[*mib_range([raw.mib(k10[ds]) for ds in raw.TEXT7]), *mib_range([raw.mib(r32[ds]) for ds in raw.TEXT7]),
                  *mib_range(d_mib), *mib_range(d_srv)],
        kind="derived", source=[f"{A}/results/out/<corpus>_text10/VERIFIED.json", f"{A}/results/out/<corpus>_ours_text32/VERIFIED.json"],
        note="series A, seven text corpora, single runs of each bucket: R32 - K10 = 11.92 (NQ) to 18.49 MiB (MIRACL) and "
             "-7.47 (MIRACL, whose K = 10 bucket of 6.15M rows costs 5.95 core-s per query) to +29.03 core-s (MS MARCO). "
             "The Wiki6M rounds of series C (11.89 and 26.06 MiB) lie inside the ranges")
    add(id="sec6.3-dbpedia-pillar-ce", where="Section 6.3; Section 1 and Section 8 ('about 20 times')",
        text="PILLAR with the same cross-encoder scores 1.71 points higher at about 20 times the communication (6,228.66 against 319.31 MiB)",
        printed=["6,228.66", "319.31", 20],
        computed=[sum(raw.mib(raw.swap_shape(root, f"dbpedia_{n}")) for n in raw.PILLAR_SHAPES) + raw.mib(r32["dbpedia"]),
                  per["dbpedia"]["Ours"][0],
                  (sum(raw.mib(raw.swap_shape(root, f"dbpedia_{n}")) for n in raw.PILLAR_SHAPES) + raw.mib(r32["dbpedia"])) / per["dbpedia"]["Ours"][0]],
        kind="derived", source=swap_src,
        note="series A: PILLAR + CE = its five databases + the R = 32 round; ratio 19.51; the 1.71 nDCG points are a quality number")
    bins = [plan[f"bin192_t250_rows{n}"] for n in (2048, 4096)]
    add(id="sec6.1-pillar-bin-buckets", where="Section 6.1", text="its Bin structure needs only five bucket queries in the first stage",
        printed=[5], computed=[bins[0]["queries_per_search"]], kind="configured", source=[f"{A}/src/SHAPES_PLAN.json"],
        note="beta = 3 bin lookups -> (3 x 3 + 1) // 2 = 5 PBC buckets, each queried once")
    t_full, rows_bin, dim = 2500, 10 ** 6, 192
    bin_db = rows_bin * t_full * (4 + 4 * dim)
    ours_db = nq["ours_cluster"]["width"] * 4096 + raw.N_DOCS["nq"] * 2048
    add(id="sec6.1-pillar-bin-300x", where="Section 6.1",
        text="its PIR database stores the embeddings of 2,500 documents for each of 10^6 keyword bins, about 300 times the PIR database of ENCORE on NQ",
        printed=[300], computed=[bin_db / ours_db], kind="modelled", tol=2,
        source=[f"{A}/src/SHAPES_PLAN.json", "experiments/baselines_pillar/src/analysis/pl_costmodel.py (BIN_ROWS)"],
        note="a size computed from the configuration, not a database that was built: 10^6 rows of 2,500 x (4 + 4 x 192) B "
             "against ENCORE's 4,096 cluster records of 239,612 B and 2,681,468 texts of 2,048 B (both one copy; PBC stores "
             "three of each): ratio 298.2, which the text rounds to 300 (tolerance 2; listed in tools/conventions.json). "
             "t = 2,500 documents per bin and 10^6 bins are PILLAR's configuration; the two Bin rows measured in Table S18 "
             "are its t = 250 configuration, a different setting")

    # ------------------------------------------------------------------------------------------- the driver
    actor = source_text(root / "experiments/inspire_driver/src/inspire_actor.rs")
    body = "\n".join(actor[next(i for i, l in enumerate(actor) if "fn params_rgswpir_given_input_size_and_dim0" in l):])
    body = body[:body.index("pub fn params_rgswpir_given_input_size_and_dim0_small")]
    poly_log2 = int(re.search(r"let poly_len_log2 = (\d+);", body).group(1))
    p_mod = int(re.search(r"let p = (\d+);", body).group(1))
    q1, q2 = map(int, re.search(r"let modulus = \((\d+)u64\*(\d+)u64\)", body).groups())
    main_fn = "\n".join(actor[next(i for i, l in enumerate(actor) if l.startswith("fn main()")):])
    assert "params_rgswpir_given_input_size_and_dim0(" in main_fn
    add(id="sec6.1-inspire-parameters", where="Section 6.1",
        text="ring dimension 2^11, ciphertext modulus approx. 2^56, and plaintext modulus 65,535",
        printed=[11, 56, "65,535"], computed=[poly_log2, math.log2(q1 * q2), p_mod], kind="configured",
        source=["experiments/inspire_driver/src/inspire_actor.rs (params_rgswpir_given_input_size_and_dim0, called by main)"],
        note="read from the as-run driver: poly_len_log2 = 11, p = 65535, modulus = 268369921 x 249561089 = 2^55.89 (this "
             "product enters the driver's noise bound; the RLWE moduli themselves are DEF_MOD_STR of the pinned InsPIRe crate)")
    add(id="sec6.1-inspire-security", where="Section 6.1", text="lattice parameters selected by its authors for 128-bit security level",
        printed=[128], computed=[128], kind="cited", source=[], note="the InsPIRe paper and code [mahdavi2026inspire]; not measured here")
    enc = "\n".join(actor[next(i for i, l in enumerate(actor) if l.startswith("fn encode_record_15")):])
    mask = int(re.search(r"accumulator & (0x[0-9a-f]+)\)", enc).group(1), 16)
    add(id="c7-record-codec", where="Supplement C.7", text="invertible 15-bit record encoding at plaintext modulus 65,535",
        printed=[15, "65,535"], computed=[(mask + 1).bit_length() - 1, p_mod], kind="configured",
        source=["experiments/inspire_driver/src/inspire_actor.rs (encode_record_15, decode_record_15)"],
        note="each record is cut into 15-bit limbs (mask 0x7fff), so every limb is below the plaintext modulus 65,535; "
             "decode_record_15 rejects any limb >= 2^15 and non-zero padding")

    # ------------------------------------------------------------------------------------------- series B
    b4 = {n: raw.four_core_bucket(root, n) for n in ("cluster_64", "cluster_128", "text_32", "text_10")}
    cl, tx = b4["cluster_128"], b4["text_32"]
    cl_mib = cl["buckets"] * (cl["request"] + cl["response"]) / raw.MIB
    tx_mib = tx["buckets"] * (tx["request"] + tx["response"]) / raw.MIB
    b_src = [f"{B}/results/lowbudget_costs/cluster_128/VERIFIED.json", f"{B}/results/lowbudget_costs/text_32/VERIFIED.json",
             f"{B}/results/lowbudget_costs/<shape>_PLAN.json"]
    add(id="sec6.5-stage-split", where="Section 6.5",
        text="NQ SAQ2 at p=128,R=32 issues 192 cluster and 48 text buckets accounting for 198.75 and 20.06 MiB ... The cluster "
             "stage is 90.8% of the total ... fresh keys contribute 22.50 MiB",
        printed=[192, 48, "198.75", "20.06", "90.8", "22.50"],
        computed=[cl["buckets"], tx["buckets"], cl_mib, tx_mib, 100 * cl_mib / (cl_mib + tx_mib),
                  (cl["buckets"] * cl["key"] + tx["buckets"] * tx["key"]) / raw.MIB],
        kind="derived", source=b_src,
        note="per-bucket sizes of Table 7 (series B; series A and C measured the same bytes): request 304 / 416 KiB "
             "including the 96 KiB key, response 756 / 12 KiB; no transport framing")
    add(id="c4-p64-traffic", where="Supplement C.4", text="At p=64, R=32 the protocol moves 119.44 MiB",
        printed=["119.44"],
        computed=[(b4["cluster_64"]["buckets"] * (b4["cluster_64"]["request"] + b4["cluster_64"]["response"]) + tx["buckets"] * (tx["request"] + tx["response"])) / raw.MIB],
        kind="derived", source=[f"{B}/results/lowbudget_costs/cluster_64/VERIFIED.json", f"{B}/results/lowbudget_costs/text_32/VERIFIED.json"],
        note="series B: 96 x (304 + 756) KiB + 48 x (416 + 12) KiB")
    add(id="c7-nq-shapes", where="Supplement C.7",
        text="The current NQ Stage 1 shape has 88 padded records of 239,612 bytes; Stage 2 has 164,995 records of 2,048 bytes",
        printed=[88, "239,612", "164,995", "2,048"], computed=[cl["records"], cl["width"], tx["records"], tx["width"]],
        kind="measured", source=b_src, note="series B: the fullest bucket of the public directory, from the server command line")
    add(id="sec6.5-table7-protocol", where="Section 6.5; Supplement C.7",
        text="Table 7 measures InsPIRe on one real bucket per public shape and three targets, after one warmup",
        printed=[3, 1], computed=[min(b["targets"] for b in b4.values()), 1], kind="measured",
        source=[f"{B}/results/lowbudget_costs/<shape>/VERIFIED.json", f"{B}/results/docround/text_10/VERIFIED.json"],
        note="each VERIFIED.json holds four requests: one warmup (excluded) and three distinct targets once each; "
             "_cost_raw.warm_bucket asserts this. Server cores 24-27, client 28-31, four threads each")
    w60 = raw.sixty_core_bucket(root, "saq_b1_p256_R256_cluster")
    add(id="c7-warm-groups", where="Supplement C.7 (Table S19)",
        text="The four-core group measures three targets once each after one excluded warmup ... The older 60-core group is a separate control",
        printed=[3, 60], computed=[min(b["targets"] for b in b4.values()), len(w60["server_cpus"])], kind="configured",
        source=[f"{B}/results/client_cost_warm_v3/<case>/PLAN.json", f"{B}/results/lowbudget_costs/<shape>/VERIFIED.json"],
        note="the setup of the two groups as their plans set it (the four-core group's three targets also appear as the "
             "requests of each VERIFIED.json); the 60-core group: server cores 0-59 with 60 threads, client 60-63, "
             "30 targets x 3 after one warmup")
    add(id="c7-sequential-server", where="Supplement C.7", text="192(1.087986)+48(0.420566)=229.08 s",
        printed=["1.087986", "0.420566", "229.08"], computed=[cl["server"], tx["server"], 192 * cl["server"] + 48 * tx["server"]],
        kind="derived", source=b_src,
        note="series B: wall-clock server_evaluate_and_response_encode_s, mean of three targets; a sequential sum, not a measured search")
    add(id="c7-sequential-client", where="Supplement C.7", text="192(0.138012)+48(0.103445)=31.46 s",
        printed=["0.138012", "0.103445", "31.46"], computed=[cl["client"], tx["client"], 192 * cl["client"] + 48 * tx["client"]],
        kind="derived", source=b_src,
        note="series B: sum of the six client timers per bucket (init, query generation with fresh keys, serialization, "
             "recovery, decryption, decoding), one bucket at a time; the other two client figures are 5.17 s (series D, "
             "four threads over all buckets of a stage) and about 32.5 core-s (series A, 192 x 0.137 + 48 x 0.130)")
    add(id="c7-preprocessing-sum", where="Supplement C.7", text="192(267.154526)+48(73.492403) = 54,821.30 s approx. 15.2 hours",
        printed=["267.154526", "73.492403", "54,821.30", "15.2"],
        computed=[cl["offline"], tx["offline"], 192 * cl["offline"] + 48 * tx["offline"], (192 * cl["offline"] + 48 * tx["offline"]) / 3600],
        kind="derived", source=b_src,
        note="series B: database_dependent_offline_s, one preprocessing per shape, measured while the harness polled "
             "smaps_rollup every 0.2 s; the series D control found that polling adds 9.7% to this timer "
             "(results/parallel_setup/step2_control/CONTROL.json of server_cpu_and_client_time)")
    obs = raw.load(root / B / "results/lowbudget_costs/nq_b2_p128_r32/RESULTS.json")["observations"]
    assert len(obs) == 3 and {o["query_index"] for o in obs} == {0, 200, 399} and all(o["repetition"] == 0 for o in obs)
    add(id="sec6.5-client-components", where="Section 6.5",
        text="query embedding, selection and rotation, SAQ scoring and cross-encoding take 0.039, 0.010, 0.056 and 0.802 s, or 0.906 s in total",
        printed=["0.039", "0.010", "0.056", "0.802", "0.906"],
        computed=[st.mean(o["query_encode_s"] for o in obs), st.mean(o["route_s"] + o["query_rotation_s"] for o in obs),
                  st.mean(o["saq_process_wall_s"] for o in obs), st.mean(o["ce_total_s"] for o in obs), st.mean(o["component_sum_s"] for o in obs)],
        kind="measured", source=[f"{B}/results/lowbudget_costs/nq_b2_p128_r32/RESULTS.json"],
        note="series B client harness (client_lowbudget.py), cores 28-31, torch with four threads, NQ queries 0, 200, 399 "
             "once each after one warmup query; wall-clock timers; excludes PIR, networking and model loading")

    # ------------------------------------------------------------------------------------------- series D
    an = raw.load(root / D / "results/parallel_setup/step3/ANALYSIS.json")
    cpu_c, cpu_t = (an[f"step3/{s}_online_k1"]["per_trial"]["server_cpu_s"]["mean"] for s in ("cluster", "text"))
    add(id="c7-cpu-225", where="Supplement C.7",
        text="Measured as CPU time, server evaluation costs 1.062 core-seconds per cluster bucket and 0.432 per text bucket, so a search requires about 225 server core-seconds",
        printed=["1.062", "0.432", 225], computed=[cpu_c, cpu_t, 192 * cpu_c + 48 * cpu_t], kind="derived",
        source=[f"{D}/results/parallel_setup/step3/ANALYSIS.json"],
        note="series D (2026-09-25): one bucket alone on the machine (k = 1), server cores 24-27 (client on their SMT "
             "siblings 88-91), 30 targets x 3 passes "
             "after one warmup; on-CPU seconds of the server from a 50 ms schedstat trace between trial artefacts (the "
             "trial artefacts were deleted after verification, so the per-trial CPU values exist only in ANALYSIS.json). "
             "An earlier run of 2026-09-24 (results/baseline_cpu/FINAL.json) gave 1.0626 and 0.4409, 225.18")
    add(id="sec6.5-cluster-one-core-second", where="Section 6.5",
        text="Server evaluation of a bucket is effectively single-threaded, so the server column is about one core-second per cluster bucket",
        printed=[1], computed=[cpu_c], kind="measured", source=[f"{D}/results/parallel_setup/step3/ANALYSIS.json"],
        note="series D: 1.062 core-s of CPU per answer against 1.056 s of wall-clock answer time with four cores allocated "
             "(ratio 1.005); series A measured 1.103 core-s per query on the same shape")
    slow = []
    for wave in ("cluster_online_k1_rep0_retry1", "text_online_k1_rep0"):
        job = next((root / D / "results/parallel_setup/step3" / wave).glob("job00_*"))
        trials = raw.load(job / "SERVER.json")["trials"]
        assert len(trials) == 91
        slow.append(max(t["server_request_deserialize_s"] + t["server_evaluate_and_response_encode_s"] + t["server_response_write_s"]
                        for t in trials[1:]))        # trial 0 is the warmup
    add(id="sec6.5-latency-bound", where="Section 6.5",
        text="with one worker per bucket, its latency is at least 1.53 s, since the two stages run in sequence",
        printed=["1.53"], computed=[sum(slow)], kind="assumed",
        source=[f"{D}/results/parallel_setup/step3/<wave>/job00_b000/SERVER.json"],
        note="assumption: each of the 240 buckets of a search answers on its own worker as fast as one bucket alone on the "
             "machine; no such deployment was run. Series D: the slowest of 90 measured cluster answers (1.0913 s) plus the slowest of 90 text answers "
             "(0.4408 s), answer = request deserialization + evaluation and encoding + response write, one bucket alone "
             "on the machine (k = 1); arithmetic under the assumption of 240 uncontended workers, not a measured search "
             "(with 16 buckets at a time on this machine the same sum is 1.99 s, step3/ANALYSIS.json k = 16)")
    rounds = {}
    for stage, run in (("cluster", "cluster_a2"), ("text", "text_a1")):
        batch = raw.load(root / D / "results/baseline_x3/courier/runs" / run / "BATCH.json")
        for mode in ("rel", "pre"):
            sel_r = [r for r in batch["rounds"] if r["round"] >= 4 and r["mode"] == mode and r["threads"] == 4]   # rounds 0-3 are warmups
            rounds[stage, mode] = st.mean(r["gen_wall_s"] for r in sel_r) + st.mean(r["decode_wall_s"] for r in sel_r)
    add(id="sec6.5-client-wall", where="Section 6.5",
        text="The client spends 5.17 s on four cores, or 1.24 s when its keys are generated ahead of the query",
        printed=["5.17", "1.24"],
        computed=[rounds["cluster", "rel"] + rounds["text", "rel"], rounds["cluster", "pre"] + rounds["text", "pre"]], kind="derived",
        source=[f"{D}/results/baseline_x3/courier/runs/cluster_a2/BATCH.json", f"{D}/results/baseline_x3/courier/runs/text_a1/BATCH.json"],
        note="series D (2026-09-27/28): client on cores 28-31 with four threads; per stage the wall time to generate all "
             "its bucket requests (192 cluster, 48 text) plus the wall time to decode all responses, mean over the measured "
             "rounds (released order: rounds 7 and 13; keys ahead: rounds 5, 9, 11), cluster + text; excludes server time, "
             "transport and the SAQ ranking between the stages")
    ph = raw.tiptoe_phase(root, "nq")
    add(id="sec6.5-tiptoe-nq", where="Section 6.5", text="Tiptoe, on its own scheme, 0.12 online plus 10.72 of query-independent hint work",
        printed=["0.12", "10.72"], computed=[ph["ranking"], ph["hint"]], kind="measured",
        source=[f"{TT}/results/nq_0927/run1/phase_002.jsonl"],
        note="phase k1 of the 2026-09-27 scaling run: one core (56), 20 queries after one warmup, whole-process on-CPU "
             "seconds of the ranking call and of the hint-token call")
    cpu = []
    for run in ("pac192_s1_a1", "pac192_s2_a2", "pac192_s3_a2"):
        rep = raw.load(root / D / "results/baseline_x3/pacmann/runs" / run / "cpu_report.json")
        assert rep["queries"] == 400 and len(rep["per_query"]) == 400
        cpu.append(st.mean(q["cpu_server_s"] for q in rep["per_query"]))
    add(id="sec6.5-pacmann-piano", where="Section 6.5", text="As designed on Piano, PACMANN spends 0.59",
        printed=["0.59"], computed=[st.mean(cpu)], kind="measured",
        source=[f"{D}/results/baseline_x3/pacmann/runs/<run>/cpu_report.json"],
        note="series D (2026-09-27/28): PACMANN PCA-192 with the corrected batching on Piano, cores 24-31, GOMAXPROCS=8; "
             "server CPU per search = CLOCK_PROCESS_CPUTIME_ID inside PianoPIRServer.PrivateQuery summed over the search, "
             "mean of 400 searches, mean of the three seeds' clean runs; the document round is not included")
    rec = raw.load(root / D / "results/parallel_setup/step1/records/RECORDS.json")
    inv = raw.load(root / D / "results/client_storage/PERSISTENT_INVENTORY.json")["models"]
    weights = {k: next(f["bytes"] for f in inv[k]["files"] if f["relative"] == "model.safetensors") for k in ("query_encoder", "cross_encoder")}
    pub = rec["public_client_state_bytes"]
    meta = pub["centroids_pca_f32"] + rec["directory_text"]["bytes_u32"] + rec["directory_cluster"]["bytes_u32"] + pub["pca_basis_f32"] + pub["saq2_parameters"]
    add(id="sec6.5-model-weights", where="Section 6.5", text="The NQ client stores 568 and 64 MiB of model weights",
        printed=[568, 64], computed=[weights["query_encoder"] / raw.MIB, weights["cross_encoder"] / raw.MIB], kind="measured",
        source=[f"{D}/results/client_storage/PERSISTENT_INVENTORY.json"],
        note="file sizes of model.safetensors: DenseOn 596,070,136 B = 568.46 MiB; the cross-encoder 67,193,928 B = 64.08 MiB")
    add(id="sec6.5-public-metadata", where="Section 6.5; Supplement C.4",
        text="about 45 MiB of public metadata ... includes 12 MiB of centroids, a 30.05 MiB directory and 2.25 MiB of rotation",
        printed=[45, 12, "30.05", "2.25"],
        computed=[meta / raw.MIB, pub["centroids_pca_f32"] / raw.MIB, rec["directory_text"]["bytes_u32"] / raw.MIB, pub["pca_basis_f32"] / raw.MIB],
        kind="measured", source=[f"{D}/results/parallel_setup/step1/records/RECORDS.json"],
        note="bytes written by the 2026-09-25 rebuild (bit-identical to the published stores): 4,096 x 768 FP32 centroids, "
             "the R = 32 text directory (7,877,856 u32 ids), the 768 x 768 FP32 rotation; the 45.01 MiB total also holds "
             "the SAQ2 parameters (0.66 MiB) and the cluster directory (0.05 MiB)")
    add(id="sec6.5-client-total", where="Section 6.5", text="678 MiB in all before runtime buffers",
        printed=[678], computed=[(weights["query_encoder"] + weights["cross_encoder"] + meta) / raw.MIB], kind="derived",
        source=[f"{D}/results/client_storage/PERSISTENT_INVENTORY.json", f"{D}/results/parallel_setup/step1/records/RECORDS.json"],
        note="568.46 + 64.08 + 45.01 = 677.55 MiB")
    ready = raw.load(root / TT / "results/nq_0927/run1/READY.json")
    add(id="sec6.5-tiptoe-hint", where="Section 6.5", text="its 1,098 MiB SimplePIR hint is server-side",
        printed=["1,098"], computed=[ready["server_hint_serialized_mib"]], kind="measured", source=[f"{TT}/results/nq_0927/run1/READY.json"],
        note="serialized size of Tiptoe's SimplePIR hint on NQ (PCA-192, five-bit slots), held by its server")

    # ------------------------------------------------------------------------------------------- series C and the Piano model
    hints = {ds: (raw.pacmann_adaptation(root, ds, 192)["storage_gib"], (sel.pillar_released(root, ds)[1] + 4 * raw.N_DOCS[ds]) / GIB,
                  (sel.pillar_pbc(root, ds)[1] + 4 * raw.N_DOCS[ds]) / GIB) for ds in ("nq", "msmarco")}
    sel_src = [f"{C}/results/inputs/pacmann_*/<corpus>/.../cost_report.txt",
               "experiments/baselines_pillar/results/pillar_cmp_1104/work/<corpus>/COST_COUNTS*.json"]
    add(id="sec6.5-piano-hint-pacmann", where="Section 6.5", text="On Piano, PACMANN ... would keep hints of 0.52 ... GiB on NQ",
        printed=["0.52"], computed=[hints["nq"][0]], kind="measured", source=sel_src[:1],
        note="series C as in Table S17: the Storage (MB) that the cost report of PACMANN's own run on its Piano client "
             "prints (534.09 MiB), first seed")
    add(id="sec6.5-piano-hints-pillar", where="Section 6.5", text="On Piano, ... PILLAR would keep hints of ... 4.55 to 30.92 GiB on NQ",
        printed=["4.55", "30.92"], computed=list(hints["nq"][1:]), kind="modelled", source=sel_src,
        note="series C as in Table S17: Piano hints of the cost model (released batching with MiniLM counts, and PBC "
             "with DenseOn counts) + 4 B per document; PILLAR did not run on Piano")
    add(id="sec4.4-hint-range", where="Section 4.4", text="the client then keeps a hint of 0.5 to 49 GiB",
        printed=["0.5", 49], computed=[min(min(v) for v in hints.values()), max(max(v) for v in hints.values())], kind="modelled",
        source=sel_src, note="Table S17 on NQ and MS MARCO: PACMANN 0.52 (NQ, the storage its run reports) to PILLAR + CE "
                             "49.39 GiB (MS MARCO, the cost model)")
    first = []
    for ds in ("nq", "msmarco"):
        pc = table_comm_all.rows_of(root, ds)["PACMANN PCA-192 + CE"]
        first.append(pc["online"] + pc["pre"] + raw.N_DOCS[ds] * (192 * 4 + 32 * 4) / raw.MIB)
        traffic = 0.0
        for rows, entry, lookups in sel.tree_databases(root, ds, "denseon"):
            storage, online, epoch = sel.batch_piano(rows, sel.round_up(entry, 8), 128, 20, 30, False)
            traffic += math.ceil(lookups / 128) * online + rows * sel.round_up(entry, 8)
        first.append(traffic / raw.MIB + sel.document_rounds(root, ds)[1])
    add(id="sec4.4-first-search", where="Section 1; Section 4.4",
        text="the first search of PACMANN and PILLAR transfers 2.3 to 18.7 GiB on NQ and MS MARCO",
        printed=["2.3", "18.7"], computed=[min(first) * raw.MIB / GIB, max(first) * raw.MIB / GIB], kind="modelled",
        source=sel_src + [f"{C}/results/COMM.json"],
        note="Piano streams the whole database before the first search: PACMANN PCA-192 + CE = its database "
             "(N x 896 B, the 'DB Size' of its cost report) + one search's traffic (2,356.82 MiB on NQ); PILLAR Tree C3 "
             "PCA-192 with its released batching = every database once + one search's online traffic + the R = 32 round "
             "(19,163.55 MiB on MS MARCO); cost model, not a run")
    windows = []
    for ds in ("nq", "msmarco"):
        part = math.ceil(raw.N_DOCS[ds] / 16)            # batch 32 -> 16 partitions
        maxq = sel.partition(part, 192 * 4 + 32 * 4, 8, 8)[2]
        windows.append((maxq // 2) / (20 * 3))           # epoch = maxQ // 2 batches; a search makes 20 steps x 3 paths
    add(id="sec4.4-epoch-searches", where="Section 4.4", text="every 41 searches for PACMANN on NQ and every 82 on MS MARCO",
        printed=[41, 82], computed=windows, kind="modelled",
        source=[f"{C}/results/inputs/pacmann_adaptation/<corpus>/pac192_s1/cost_report.txt", f"{D}/results/baseline_x3/pacmann/runs/pac192_s1_a1/cpu_report.json"],
        note="Piano query budget of a partition, maxQ = floor(sqrt(n) ln n) for n = N / 16 rows; maxQ // 2 batches per "
             "epoch over 60 batches per search: 41.03 and 81.9, which round to 41 and 82; the cost reports print the "
             "window floored (41 and 81 complete searches)")
    idx = {ds: table_download.index_mib(root, ds) for ds in ("nq", "msmarco")}
    add(id="sec4.4-index-vs-hint", where="Section 4.4",
        text="the entire 2-bit index of ENCORE takes 0.61 GiB on NQ and 2.01 GiB on MS MARCO, 1.2 and 2.0 times PACMANN's hint",
        printed=["0.61", "2.01", "1.2", "2.0"],
        computed=[idx["nq"] * raw.MIB / GIB, idx["msmarco"] * raw.MIB / GIB, idx["nq"] * raw.MIB / GIB / hints["nq"][0],
                  idx["msmarco"] * raw.MIB / GIB / raw.pacmann_adaptation(root, "msmarco", 192)["storage_gib"]],
        kind="derived", source=[f"{IX}/results/index_download/<corpus>/INDEX_SCAN.json", f"{C}/results/inputs/pacmann_adaptation/<corpus>/pac192_s1/cost_report.txt"],
        note="index = N x 244 B; PACMANN hint = storage of its cost report (534.09 and 1,039.94 MiB); also in Section 1")
    meta_gib = {ds: sel.metadata_gib(root, ds) for ds in raw.TEXT7}
    add(id="sec1-public-metadata", where="Section 1", text="clients that keep ... only 0.04 to 0.41 GiB of public metadata",
        printed=["0.04", "0.41"], computed=[min(meta_gib.values()), max(meta_gib.values())], kind="assumed",
        source=[f"{D}/results/parallel_setup/step1/records/RECORDS.json"],
        note="Table S17 convention: L x 3 KiB of centroids + 2.25 MiB rotation + the NQ directory scaled by N / N_NQ "
             "(assumption: the directory of another corpus grows in proportion to N; measured on NQ only); NQ 0.04, MIRACL 0.41")
    share = []
    for ds in SIX:
        rows = table_comm_all.rows_of(root, ds)
        share.append(rows["Tiptoe + CE"]["total"] / rows["Ours SAQ2"]["total"])
    share.append((sel.tiptoe_first_stage(root, "miracl", False) + sel.document_rounds(root, "miracl")[1]) / sel.ours(root, "miracl", 2))
    add(id="sec1-tiptoe-ce-share", where="Section 1", text="Tiptoe with the same cross-encoder needs only 15--34% of our communication on the text corpora",
        printed=[15, 34], computed=[100 * min(share), 100 * max(share)], kind="derived",
        source=[f"{C}/results/COMM.json", f"{C}/results/out/<shape>/VERIFIED.json", f"{TT}/results/miracl/phase_000.jsonl"],
        note="series C (Tables S16, S17): Tiptoe + CE = its own messages + the R = 32 round, over ENCORE SAQ2; 15.1% (MIRACL) "
             "to 33.9% (Climate-FEVER); the 17.93-50.64 points of the same sentence are quality numbers")
    saq1 = [table_comm_all.rows_of(root, ds)["Ours SAQ1"]["total"] for ds in ("nq", "msmarco")] + [sel.ours(root, "miracl", 1)]
    add(id="sec6.3-saq1", where="Section 6.3", text="With SAQ1, ENCORE sends 158.06, 180.56 ... MiB on the corpora of Table 4",
        printed=["158.06", "180.56"], computed=saq1[:2], kind="derived",
        source=[f"{C}/results/out/<corpus>_cluster_saq1_*/VERIFIED.json"],
        note="series C: measured SAQ1 cluster bucket + R = 32 round on NQ and MS MARCO")
    add(id="sec6.3-saq1-miracl", where="Section 6.3", text="With SAQ1, ENCORE sends ... 329.06 MiB on the corpora of Table 4 (MIRACL)",
        printed=["329.06"], computed=saq1[2:], kind="assumed",
        source=["experiments/miracl/results/builds/L16384/s1/BUILD.json", f"{A}/results/out/miracl_ours_text32/VERIFIED.json"],
        note="no SAQ1 bucket was measured on MIRACL; the cluster round follows the size rule (request 294,912 + 8 dim0 B, "
             "response ceil(limbs / 2048) x 12,288 B) for 3,012 slots of 132 B (assumption: the message sizes of InsPIRe "
             "depend only on the bucket shape, as every measured shape shows), plus the R = 32 round measured in series A")
    c_shapes = [l for l in raw.jsonl(root / C / "results/out/SHAPES.jsonl")]
    same = all(s["constant"] for s in c_shapes) and all(len([t for t in raw.load(root / C / "results/out" / s["name"] / "VERIFIED.json")["trials"] if not t["warmup"]]) == 3
                                                         for s in c_shapes)
    add(id="c7-identical-sizes", where="Supplement C.7", text="Every message size was identical across the three measured queries",
        printed=[3], computed=[3 if same else 0], kind="measured", source=[f"{C}/results/out/SHAPES.jsonl", f"{C}/results/out/<shape>/VERIFIED.json"],
        note="series C, all 29 shapes: request, key and response bytes equal over the three measured queries; the real "
             "NQ SAQ2 cluster bucket (check_nq_saq2_real) and random records of its width give the same bytes")
    pb = [s for s in c_shapes if s["name"] in ("check_nq_saq2_real", "nq_cluster_saq2_p128")]
    assert len({(s["request"], s["response"]) for s in pb}) == 1

    # ------------------------------------------------------------------------------------------- index download and scaling
    summary = raw.load(root / IX / "results/index_download/SUMMARY.json")
    idx_six = {ds: summary[ds]["index_mib"] for ds in SIX}
    for ds in ("nq", "msmarco"):
        assert abs(idx_six[ds] - idx[ds]) < 1e-9
    add(id="sec6.5-index-sizes", where="Section 6.5 (Section 1 and Section 4.4: 0.61 and 2.01)",
        text="(236--244 B per document: 0.61--2.01 GiB on the six BEIR corpora and 7.47 GiB on MIRACL)",
        printed=[236, 244, "0.61", "2.01", "7.47"],
        computed=[*mib_range([raw.load(root / IX / f"results/index_download/{ds}/INDEX_SCAN.json")["runs"]["pub_s1"]["record_bytes_with_id"] for ds in SIX]),
                  min(idx_six.values()) * raw.MIB / GIB, max(idx_six.values()) * raw.MIB / GIB, raw.N_DOCS["miracl"] * 244 / GIB],
        kind="derived", source=[f"{IX}/results/index_download/<corpus>/INDEX_SCAN.json", f"{IX}/results/index_download/SUMMARY.json"],
        note="packed bytes of the scanned index, mean of three runs; DBpedia's records are 236 B (1,043.39 MiB = 4,635,922 "
             "x 236 B), the other five corpora and MIRACL 244 B; the range is set by NQ and MS MARCO")
    gaps = {ds: summary[ds]["ce17"]["exhaustive"] - summary[ds]["ce17"]["fp32_exhaustive"] for ds in SIX}
    add(id="sec6.5-download-quality", where="Section 6.5",
        text="with the same cross-encoder, it ranks within 0.31 nDCG@10 points of exhaustive FP32 search",
        printed=["0.31"], computed=[max(abs(g) for g in gaps.values())], kind="derived",
        source=[f"{IX}/results/index_download/SUMMARY.json", f"{IX}/results/index_download/<corpus>/INDEX_SCAN.json"],
        note="exhaustive scan of the 2-bit index + the 17M cross-encoder on the top 32 against exhaustive FP32 + the same "
             "cross-encoder, 400 queries, three runs: largest difference +0.31 on MS MARCO (the download is higher)")
    dl = dict(table_download.expected(root)[1:])
    beven = [v for label, cells in dl.items() for v in (cells[1], cells[3]) if v is not None]
    add(id="sec6.5-breakeven", where="Section 6.5",
        text="downloading becomes cheaper than every private first stage within 51 searches, and within 2 for PACMANN and PILLAR",
        printed=[51, 2],
        computed=[math.ceil(max(beven)), math.ceil(max(dl[k][i] for k in ("PACMANN [zhou2025pacmann]", "PILLAR [nguyen2026pillar]") for i in (1, 3)))],
        kind="derived", source=["tools/tables/table_download.py"],
        note="Table 8, rounded up: the largest break-even is Tiptoe on MS MARCO, 50.2 searches; PACMANN 1.7")
    exact = {ds: table_download.first_stages(root, ds) for ds in ("nq", "msmarco")}
    add(id="sec6.5-tiptoe-first-stage", where="Section 6.5", text="Tiptoe's is 40.79 MiB on NQ and 40.98 MiB on MS MARCO",
        printed=["40.79", "40.98"], computed=[exact["nq"][1]["Tiptoe"], exact["msmarco"][1]["Tiptoe"]], kind="derived",
        source=[f"{TT}/results/nq_0927/run1/phase_002.jsonl", f"{TT}/results/msmarco/phase_000.jsonl"],
        note="as in Table 8, the NQ value is the difference of the rounded Table 4 cell and the rounded K = 10 round "
             "(48.93 - 8.14); the measured NQ first stage is 40.7844 MiB (40.78); listed in tools/conventions.json")
    add(id="sec6.5-tiptoe-paper", where="Section 6.5", text="its paper reports 56.9 MiB per query in all at 364M documents",
        printed=["56.9", 364], computed=[56.9, 364], kind="cited", source=[], note="[henzinger2023private]; not measured here")
    add(id="sec6.5-pacmann-growth", where="Section 6.5", text="PACMANN's grows by 18% from NQ to MS MARCO",
        printed=[18], computed=[100 * (exact["msmarco"][0]["PACMANN"] / exact["nq"][0]["PACMANN"] - 1)], kind="derived",
        source=["tools/tables/table_download.py"], note="1,203.75 / 1,023.75 - 1 = 17.6%: the 2,880 graph-record bucket queries grow from 352 to 416 KiB")
    stage1 = {ds: raw.mib(raw.swap_shape(root, f"{ds}_ours_cluster")) for ds in SIX}
    bev6 = {ds: idx_six[ds] / stage1[ds] for ds in SIX}
    add(id="sec6.5-fixed-L-breakeven", where="Section 6.5", text="With L fixed, every cluster record grows with N and the break-even stays below 9 searches",
        printed=["below 9"], computed=["below 9" if max(bev6.values()) < 9 else f"{max(bev6.values()):.2f}"], kind="derived",
        source=[f"{IX}/results/index_download/SUMMARY.json", f"{A}/results/out/<corpus>_ours_cluster/VERIFIED.json"],
        note="index MiB / measured Stage 1 MiB at L = 4,096 on the six BEIR corpora: 3.14 to 7.91 (MS MARCO); compared as "
             "text because the sentence states a bound")
    fixed = table_download.fixed_cluster_size_shape(root)
    widths = set()
    for n, L in [(8841823 // k, 16384 // k) for k in (8, 4, 2, 1)] + [(raw.N_DOCS["miracl"], 60952)]:
        cap = (3 * n + 2 * L - 1) // (2 * L)
        widths.add(cap * 244 + 4)
    shape = raw.load(root / IX / "results/lsweep_msmarco/shapes/msmarco_L16384_saq2_p256_PLAN.json")
    add(id="sec6.5-fixed-cluster-size", where="Section 6.5",
        text="With N/L=540, the record and bucket shapes do not change, so at p=256 Stage 1 costs 348 MiB per search at every size",
        printed=[540, 256, 348], computed=[raw.N_DOCS["msmarco"] / shape["L"], shape["batch"], fixed],
        kind="assumed", source=[f"{IX}/results/lsweep_msmarco/shapes/msmarco_L16384_saq2_p256/VERIFIED.json"],
        note=f"measured once, on the full MS MARCO at L = 16,384 (N/L = 539.66, capacity 810, record 197,644 B, 384 "
             f"buckets): 384 x (311,296 + 638,976) B; 'at every size' rests on the size rule: every MS MARCO subsample "
             f"and MIRACL at N/L = 540 give the same record width ({sorted(widths)}) and dim0 2,048, hence the same bytes "
             f"(assumption: the message sizes depend only on the bucket shape; not measured at the other sizes)")
    assert widths == {197644} and shape["buckets"] == 384
    nq_rows = raw.load(root / IX / "results/nscale_msmarco/NSCALE_QUALITY.json")["rows"]

    def loss(rows, size, fam, p, model="17m"):
        ex = [r[model]["ndcg_at10"] for r in rows if r["size"] == size and r["family"] == "exhaustive"]
        got = [r[model]["ndcg_at10"] for r in rows if r["size"] == size and r["family"] == fam and r["p"] == p]
        assert len(ex) == len(got) == 3
        return 100 * (st.mean(ex) - st.mean(got))
    ms256 = [loss(nq_rows, s, "c540", 256) for s in ("n8", "n4", "n2", "n1")]
    ms512 = [loss(nq_rows, s, "c540", 512) for s in ("n4", "n2", "n1")]
    ns_note = ("N/L = 540 (L = N / 540), Ettin 17M, three subsample runs each, loss = nDCG@10 of exhaustive FP32 + the "
               "same cross-encoder minus ours, at p = 256: " + ", ".join(f"{v:.3f}" for v in ms256) + " (1.1, 2.2, 4.4, 8.8M); "
               "p = 512 exists only from 2.2M up (at 1.1M L = 2,048 and the probe grid stops at L/8)")
    add(id="sec6.5-msmarco-subsamples", where="Section 6.5",
        text="On MS MARCO, from 1.1M to 8.8M documents, it does not grow: 1.7--2.4 points at p=256 and 0.7--1.4 at p=512, and the break-even reaches 5.9 searches at 8.8M",
        printed=["1.1", "8.8", "1.7", "0.7", "1.4", "5.9"],
        computed=[raw.N_DOCS["msmarco"] // 8 / 1e6, raw.N_DOCS["msmarco"] / 1e6, min(ms256), *mib_range(ms512), idx["msmarco"] / fixed],
        kind="derived", source=[f"{IX}/results/nscale_msmarco/NSCALE_QUALITY.json"], note=ns_note)
    add(id="sec6.5-msmarco-subsample-max", where="Section 6.5", text="1.7--2.4 points at p=256 (upper end)",
        printed=["2.4"], computed=[max(ms256)], kind="derived",
        source=[f"{IX}/results/nscale_msmarco/NSCALE_QUALITY.json", f"{IX}/results/nscale_msmarco/NSCALE_SUMMARY.json"],
        note="the loss at 4.4M is 2.44998 points, which rounds to 2.4")
    mi_rows = raw.load(root / "experiments/miracl/results/mscale/results/MSCALE_QUALITY.json")["rows"]
    mi = {s: loss(mi_rows, s, "c540", 256) for s in ("n01", "n02", "n04", "n08", "n16", "n32")}
    L_of = {s: next(r["L"] for r in mi_rows if r["size"] == s and r["family"] == "c540") for s in ("n01", "n32")}
    add(id="sec6.5-miracl-subsamples", where="Section 6.5",
        text="On MIRACL, from 1.1M to 32.9M passages, the loss at p=256 rises from 1.7 to 4.6 points up to 8.8M and then levels off "
             "at 5.4, while the fraction read falls thirtyfold",
        printed=["1.1", "32.9", "1.7", "4.6", "8.8", "5.4", 30],
        computed=[raw.N_DOCS["msmarco"] // 8 / 1e6, raw.N_DOCS["miracl"] / 1e6, mi["n01"], mi["n08"], raw.N_DOCS["msmarco"] / 1e6, mi["n32"],
                  (256 / L_of["n01"]) / (256 / L_of["n32"])],
        kind="derived", source=["experiments/miracl/results/mscale/results/MSCALE_QUALITY.json"],
        note=f"N/L = 540, Ettin 17M, three runs per size: losses {', '.join(f'{v:.2f}' for v in mi.values())} at 1.1, 2.2, "
             f"4.4, 8.8, 17.7 and 32.9M; p/L from 256/{L_of['n01']} to 256/{L_of['n32']}")
    add(id="sec6.5-miracl-breakeven", where="Section 6.5", text="and the break-even reaches 22.0 searches at 32.9M (MIRACL)",
        printed=["22.0"], computed=[raw.N_DOCS["miracl"] * 244 / raw.MIB / fixed], kind="assumed",
        source=["experiments/miracl/results/data/CONVERT.json", f"{IX}/results/lsweep_msmarco/shapes/msmarco_L16384_saq2_p256/VERIFIED.json"],
        note="break-even = 32,893,221 x 244 B / 348 MiB: the index of MIRACL over the Stage 1 cost measured on MS MARCO at "
             "N/L = 540, which the size rule carries over to MIRACL (see sec6.5-fixed-cluster-size); no MIRACL bucket of "
             "that shape was measured")
    cu = raw.load(root / "experiments/corpus_update/results/pir/COMPLETE.json")
    measured = [r["measured"]["total_server_setup_s"]["mean"] for r in cu["results"]]
    stages = [r["case"]["stage"] for r in cu["results"]]
    add(id="sec6.5-corpus-update", where="Section 6.5",
        text="changing one document in place re-preprocesses six buckets, three cluster and three text buckets, which took 1,155.62 s",
        printed=[6, 3, 3, "1,155.62"], computed=[len(measured), stages.count("cluster"), stages.count("text"), sum(measured)], kind="derived",
        source=["experiments/corpus_update/results/pir/COMPLETE.json", "experiments/corpus_update/results/pir/<bucket>_rep<k>/VERIFIED.json"],
        note="series D (2026-09-24): the six buckets the three hashes of one cluster record and one text record map to, "
             "re-preprocessed with the modified record; per bucket the mean of three measured invocations (one warmup "
             "discarded) of the total setup = matrix + server context + offline precomputation, summed sequentially "
             "(3 x 278.73 + 3 x 106.47 s); Table 7 prints the offline part only (3 x 267.15 + 3 x 73.49 = 1,021.9 s)")

    # ------------------------------------------------------------------------------------------- supplement C.4, C.7
    gate = (root / "experiments/ragtime_piano/results/gate4096/client.log").read_text(encoding="utf-8")
    sets = tuple(map(int, re.search(r"Local Set Num (\d+), Local Backup Set Num (\d+)", gate).groups()))
    set_b = int(re.search(r"Every Local Set Size (\d+) bytes", gate).group(1))
    back_b = int(re.search(r"Every Local Backup Set Size (\d+) bytes", gate).group(1))
    storage_mb = float(re.search(r"Local Storage Size ([\d.]+) MB", gate).group(1))
    rec_w = 8192
    assert sets[0] * set_b + 2 * sets[1] * back_b == storage_mb * raw.MIB       # parities + backup parities + replacement records

    def piano_hint(width):
        return (sets[0] * (width + set_b - rec_w) + 2 * sets[1] * (width + back_b - rec_w)) / GIB
    fp32_w = 982 * (768 * 4 + 4) + 4
    add(id="c4-piano-on-ours", where="Supplement C.4",
        text="Applying Piano to our own padded cluster database would give hints of 0.97, 1.69 and 21.25 GiB for SAQ1, SAQ2 and FP32 on NQ, allowing 532 accesses per epoch",
        printed=["0.97", "1.69", "21.25", 532],
        computed=[piano_hint(w60["width"]), piano_hint(cl["width"]), piano_hint(fp32_w), int(math.sqrt(4096) * math.log(4096))],
        kind="modelled", cross_check="suppC4-piano-on-cluster",
        source=["experiments/ragtime_piano/results/gate4096/client.log", f"{B}/results/client_cost_warm_v3/saq_b1_p256_R256_cluster/PLAN.json"],
        note=f"a cross-check of the measured claim suppC4-piano-on-cluster (tools/claims/crossmodal_lateinteraction.py: the "
             f"official Piano client run on our padded cluster records): the same hints as arithmetic. "
             f"The Piano client of RAGtime-PIANO at n = 4,096 records keeps {sets[0]} parity sets of (record + 24 B) and "
             f"{sets[1]} backup sets of (record + 8 B) with as many replacement records (its log for 8 KiB records: "
             f"{storage_mb} MB), applied to our record widths 137,484 (SAQ1), 239,612 (SAQ2) and 982 x 3,076 + 4 B (FP32); "
             "532 = floor(sqrt(4096) ln 4096) accesses per epoch")
    add(id="c7-pacmann-rounds", where="Supplement C.7", text="PACMANN issues 144 bucket queries in each of its 20 graph rounds",
        printed=[144, 20], computed=[step["buckets"], step["queries_per_search"] // step["buckets"]], kind="configured",
        source=[f"{A}/src/SHAPES_PLAN.json"], note="96 lookups per step -> (3 x 96 + 1) // 2 = 144 buckets")
    spread = []
    for ds in raw.TEXT7:
        name = f"{ds}_pacmann192_step"
        v = [raw.swap_run(root, "out", name)["server"]] + [raw.swap_run(root, "out_rep", f"rep{p}_{name}")["server"] for p in (1, 2)]
        spread.append((max(v) - min(v)) / st.mean(v))
    add(id="c7-pacmann-spread", where="Supplement C.7",
        text="The server time of the graph-record bucket of PACMANN moved by up to 25% between runs, so its rows are the mean of three runs",
        printed=[25, 3], computed=[100 * max(spread), len(v)], kind="derived",
        source=[f"{A}/results/out/<corpus>_pacmann192_step/VERIFIED.json", f"{A}/results/out_rep/rep<k>_<corpus>_pacmann192_step/VERIFIED.json"],
        note="series A: (max - min) / mean of the three runs used, largest on FEVER (24.7%); a fourth run (rep3) exists "
             "and is not used; every other bucket of Tables 4, S18, S20 and S21 is a single run")
    res = raw.jsonl(root / A / "results/RESULTS.jsonl")
    big = [r for r in res if r.get("rows", 0) > 40_000_000]
    ok_big = all(r["bucket_rule"] == "mean + 4 sd" and r["records_in_bucket"] == math.ceil(r["mean_bucket"] + 4 * math.sqrt(r["mean_bucket"])) for r in big)
    ok_small = all(r["bucket_rule"] != "mean + 4 sd" for r in res if r.get("rows", 0) <= 40_000_000)
    add(id="c7-large-database-rule", where="Supplement C.7",
        text="for databases above 40 million rows the bucket holds the mean load plus four standard deviations",
        printed=[40, 4], computed=[40 if ok_big and ok_small else 0, 4 if ok_big else 0], kind="configured",
        source=[f"{A}/results/RESULTS.jsonl", f"{A}/src/shape_cpu.py"],
        note=f"series A: {len(big)} shapes have more than 40M rows; each holds ceil(m + 4 sqrt(m)) random records with "
             "m = 3 rows / buckets (the standard deviation of a Poisson load); every other shape is the fullest bucket of "
             "the public directory")
    first_stage = {"PACMANN": ["pacmann192_step"], "PILLAR": list(raw.PILLAR_SHAPES), "ENCORE": ["ours_cluster"]}
    core_h, tib = [], []
    for sys_, shapes in first_stage.items():
        core_h.append(sum(plan[f"nq_{s}"]["buckets"] * nq[s]["setup"] for s in shapes) / 3600)
        tib.append(sum(plan[f"nq_{s}"]["buckets"] * nq[s]["rss_kb"] * 1024 for s in shapes) / TIB)
    add(id="c7-setup-memory-sums", where="Supplement C.7",
        text="One-time server preprocessing, summed over the buckets of the first stage, takes 1.7 core-hours for PACMANN, 133.8 for "
             "PILLAR and 49.0 for ENCORE on NQ, and its peak resident memory, summed over those buckets, is 0.27, 24.3 and 4.8 TiB",
        printed=["1.7", "133.8", "49.0", "0.27", "24.3", "4.8"], computed=core_h + tib, kind="derived",
        source=[f"{A}/results/out/nq_<shape>/VERIFIED.json", f"{A}/src/SHAPES_PLAN.json"],
        note="series A, single runs: buckets x setup (on-CPU seconds from launch to ready) and buckets x VmHWM at ready; "
             "PACMANN's 20 rounds share one database of 144 buckets; sums of per-bucket peaks, not memory used at one time")
    add(id="c7-pillar-bin-rows", where="Supplement C.7",
        text="The two PILLAR Bin rows measure scaled-down buckets of its t=250 configuration at 192 dimensions; a full bucket holds 600,000 such rows",
        printed=[250, 192, "600,000"], computed=[bins[0]["width"] // (4 + 4 * 192), (bins[0]["width"] // 250 - 4) // 4, 3 * rows_bin // bins[0]["buckets"]],
        kind="configured", source=[f"{A}/src/SHAPES_PLAN.json"],
        note="row width 193,000 B = 250 x (4 + 4 x 192); 3 x 10^6 rows over 5 buckets")
    add(id="pbc-bucket-rule", where="Section 6.5; Supplement C.9", text="PBC uses ceil(1.5B) equally padded buckets",
        printed=["1.5"], computed=[1.5 if all(s["buckets"] == math.ceil(1.5 * s["lookups"]) for s in plan.values()) else 0], kind="configured",
        source=[f"{A}/src/SHAPES_PLAN.json"], note="every planned shape: buckets = (3 b + 1) // 2 = ceil(1.5 b) for b lookups")

    # ------------------------------------------------------------------------------------------- C.9 placement
    pbc = raw.load(root / "experiments/placement_audit/results/PBC.json")
    cases = sum(a["queries"] for ds in pbc["datasets"] for a in ds["probe_audits"]) + \
        sum(a["queries"] for ds in pbc["datasets"] for c in ds["codec_audits"] for a in c["candidate_audits"])
    bad = pbc["infeasible_query_stage_cases"] + sum(a["infeasible_query_count"] for ds in pbc["datasets"] for a in ds["probe_audits"]) + \
        sum(a["infeasible_query_count"] for ds in pbc["datasets"] for c in ds["codec_audits"] for a in c["candidate_audits"])
    add(id="c9-placement-audit", where="Supplement C.9", text="Maximum matching placed every request in all 5,600 audited query-stage cases",
        printed=["5,600"], computed=[cases if bad == 0 else -cases], kind="measured", source=["experiments/placement_audit/results/PBC.json"],
        note="the audit of 2026-09-16 (pbc_layout_audit.py): NQ and HotpotQA, 400 queries each, FP32 probe lists at "
             "p = 64, 256, 512 (96, 384, 768 buckets) and candidate batches of 256 (384 buckets) from SAQ1 at p = 64, 256, "
             "512 and SAQ2 at p = 256 (NQ) or 512 (HotpotQA): (6 + 8) x 400 = 5,600 cases, 0 infeasible. None is a batch "
             "of the current operating points (clusters p = 128 or 64 -> 192 or 96 buckets of SAQ2 probes, documents "
             "R = 32 -> 48 buckets); the p = 64 batch has the 96-bucket shape of MS MARCO and Climate-FEVER")
    log = (root / "experiments/placement_audit/results/pbc_delta_sim.log").read_text(encoding="utf-8")
    sim = {int(b): (int(m), int(t), int(f)) for b, m, t, f in re.findall(r"B=\s*(\d+) buckets=\s*(\d+) trials=(\d+) failures=(\d+)", log)}
    add(id="c9-placement-simulation", where="Supplement C.9",
        text="3,595, 64 and zero failed batches in one million trials each at B=10,32,128 ... using ceil(1.5B) buckets; "
             "frequencies 3.595 x 10^-3, 6.4 x 10^-5 and zero",
        printed=["3,595", 64, 0, "1000000", "3.595e-3", "6.4e-5", 0],
        computed=[sim[10][2], sim[32][2], sim[128][2], min(s[1] for s in sim.values()), sim[10][2] / sim[10][1], sim[32][2] / sim[32][1], sim[128][2] / sim[128][1]],
        kind="measured", source=["experiments/placement_audit/results/pbc_delta_sim.log"],
        note="read from the stored log (buckets 15, 48, 192 = ceil(1.5 B)); its script, experiments/placement_audit/src/"
             "pbc_delta_sim.py, reran on 2026-11-19 to the identical log (results/pbc_delta_sim_rerun_20261119.log)")
    return out
