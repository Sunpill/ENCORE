"""Readers for the raw result files of the cost experiments.

Written for the artifact release; it is not part of any measured pipeline.

Shared by the cost table modules (tools/tables/table_swap_*.py, table_cost.py, table_warm_pir.py, table_download.py,
table_baseline_traffic_new.py, table_comm_*.py) and by tools/claims/cost.py. Only file reading and the means over the
trials of one run live here; every per-search formula is written out in the module that prints the number.

The paper's cost numbers come from four measurement series, which this file keeps apart:
  A  2026-11-19, experiments/pir_cost_same_backend: every PIR database on InsPIRe, one bucket per shape, ten queries
     after one warmup, server and client time = on-CPU seconds read from /proc/<pid>/task/*/schedstat.
  B  September, experiments/pir_buckets_nq: NQ buckets with real records, three targets after one warmup, times =
     the wall-clock timers inside the driver (Instant::now around each step).
  C  2026-11-03, experiments/communication_as_designed: message sizes of ENCORE and of the document rounds, with
     PACMANN and PILLAR accounted on Piano as designed.
  D  September, experiments/server_cpu_and_client_time and experiments/corpus_update: single numbers in the text.
"""
import json
import statistics as st
from pathlib import Path

MIB = 2 ** 20
SWAP = "experiments/pir_cost_same_backend"
TIPTOE = "experiments/tiptoe_first_stage_cost"
BUCKETS = "experiments/pir_buckets_nq"
COMM = "experiments/communication_as_designed"
N_DOCS = {"nq": 2681468, "hotpotqa": 5233329, "msmarco": 8841823, "fever": 5416568, "climate-fever": 5416593,
          "dbpedia": 4635922, "miracl": 32893221}

TEXT7 =("nq", "hotpotqa", "msmarco", "fever", "climate-fever", "dbpedia", "miracl")  # row order of the seven-corpus table
PILLAR_SHAPES = ("pillar_c3_level0", "pillar_c3_level1", "pillar_c3_level2", "pillar_c3_level3", "pillar_c3_emb")


def jsonl(path):
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]


def load(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


# ------------------------------------------------------------------------------------------------ series A
def swap_plan(root):
    """Shape name -> planned entry (system, corpus, rows, width, lookups, buckets, queries_per_search)."""
    return {s["name"]: s for s in load(root / SWAP / "src/SHAPES_PLAN.json")}


def _argument(command, flag):
    return int(command[command.index(flag) + 1])


def swap_run(root, folder, name):
    """One run of one bucket shape, from the files the harness wrote for it (results/<folder>/<name>/).

    server, client: mean over the ten measured queries of the on-CPU seconds of the server / client process during
    that query (the warmup query is left out). setup: on-CPU seconds of the server process from launch until it is
    ready. rss_kb: VmHWM of the server when it is ready. request, response, key: bytes, constant over the queries."""
    d = root / SWAP / "results" / folder / name
    v, plan = load(d / "VERIFIED.json"), load(d / "PLAN.json")
    assert v["status"] == "PASS"
    measured = [t for t in v["cpu"]["per_trial"] if not t["warmup"]]
    trials = [t for t in v["trials"] if not t["warmup"]]
    assert len(measured) == len(trials) == 10 and len({t["target"] for t in trials}) == 10
    assert all(t["whole_response_field_parity"] and t["record_byte_parity"] for t in v["trials"])
    size = {}
    for key in ("request_bytes", "response_bytes", "key_bytes"):
        values = {t[key] for t in trials}
        assert len(values) == 1, (name, key, values)       # message sizes do not depend on the target
        size[key] = values.pop()
    return dict(server=st.mean(t["cpu_server_s"] for t in measured), client=st.mean(t["cpu_client_s"] for t in measured),
                setup=v["cpu"]["server_setup_cpu_s"], rss_kb=v["cpu"]["server_peak_rss_kb"],
                request=size["request_bytes"], response=size["response_bytes"], key=size["key_bytes"],
                records=_argument(plan["server_command"], "--record-count"),
                width=_argument(plan["server_command"], "--record-bytes"))


def swap_shape(root, name):
    """A bucket shape as the paper uses it: the run of the first pass, except that the server and client time of the
    PACMANN graph-record bucket are the mean of three runs (first pass, repeat passes 1 and 2). A third repeat pass of
    that bucket exists (results/out_rep/rep3_*) and is not used."""
    s = dict(swap_run(root, "out", name), queries=swap_plan(root)[name]["queries_per_search"], runs=1)
    row = next(r for r in jsonl(root / SWAP / "results/RESULTS.jsonl") if r["name"] == name)
    assert abs(s["server"] - row["server_cpu_s"]["mean"]) < 1e-12 and abs(s["client"] - row["client_cpu_s"]["mean"]) < 1e-12
    assert (s["request"], s["response"], s["records"], s["width"]) == (row["request_bytes"], row["response_bytes"], row["records_in_bucket"], row["width"])
    if name.endswith("_pacmann192_step"):
        three = [s] + [swap_run(root, "out_rep", f"rep{p}_{name}") for p in (1, 2)]
        assert len({(r["request"], r["response"], r["records"]) for r in three}) == 1
        s.update(server=st.mean(r["server"] for r in three), client=st.mean(r["client"] for r in three), runs=3,
                 server_runs=[r["server"] for r in three])
    return s


def swap_shapes(root, corpus):
    """The nine bucket shapes of one text corpus, keyed by their short name."""
    names = ("pacmann192_step",) + PILLAR_SHAPES + ("ours_cluster", "ours_text32", "text10")
    return {n: swap_shape(root, f"{corpus}_{n}") for n in names}


def mib(shape):
    """Communication of all bucket queries of one shape in one search: queries x (request + response), in MiB.
    The request holds the fresh 96 KiB key; the eight-byte length prefixes of the socket transport are not counted."""
    return shape["queries"] * (shape["request"] + shape["response"]) / MIB


def core_s(shape):
    """Server computation of all bucket queries of one shape in one search: queries x on-CPU seconds per query."""
    return shape["queries"] * shape["server"]


# ------------------------------------------------------------------------------------------------ Tiptoe, its own scheme
def tiptoe_phase(root, corpus):
    """Tiptoe's first stage on its own scheme, phase 'k1' (one core, twenty queries after one warmup): mean MiB per
    search of its token and online messages, and mean on-CPU seconds of the server's hint-token and ranking steps.
    NQ: the September run (results/nq_0927/run1, the only phase pinned to one core, named k1_a1); MS MARCO, MIRACL:
    2026-11-19."""
    if corpus == "nq":
        d = root / TIPTOE / "results/nq_0927/run1"
        k1 = [p for p in sorted(d.glob("ack_*.json")) if load(p)["cmd"]["cpus"] == [56]]
        assert len(k1) == 1 and load(k1[0])["cmd"]["name"] == "k1_a1"
        rows = jsonl(d / k1[0].name.replace("ack_", "phase_").replace(".json", ".jsonl"))
    else:
        d = root / TIPTOE / "results" / corpus
        assert load(d / "ack_000.json")["cmd"]["name"] == "k1" and load(d / "ack_000.json")["cmd"]["cpus"] == [56]
        rows = jsonl(d / "phase_000.jsonl")
    measured = [r for r in rows if not r.get("warmup")]
    assert len(measured) == 20 and len(rows) == 21
    assert all(r["all_threads_on_cpus"] and r["decrypted_scores_verified"] for r in measured)
    return dict(mib=st.mean(r["token_up_mib"] + r["token_down_mib"] + r["online_up_mib"] + r["online_down_mib"] for r in measured),
                token_mib=st.mean(r["token_up_mib"] + r["token_down_mib"] for r in measured),
                online_mib=st.mean(r["online_up_mib"] + r["online_down_mib"] for r in measured),
                hint=st.mean(r["cpu_server_hint_token_s"] for r in measured),
                ranking=st.mean(r["cpu_server_ranking_s"] for r in measured))


# ------------------------------------------------------------------------------------------------ series B
# The six client timers of the driver that make up "Client (s)": everything the client computes for one bucket.
# The seventh client timer, client_request_write_until_response_received_s, is the wait for the server and is left out.
CLIENT_PARTS = ("client_init_s", "client_query_generate_with_fresh_keys_s", "client_request_serialize_s",
                "client_response_recover_ciphertext_s", "client_decrypt_s", "client_bytes_decode_s")


def warm_bucket(root, rel, measured):
    """One September bucket measurement (results/<rel>/VERIFIED.json and PLAN.json), all times wall-clock seconds from
    the timers inside the driver, means over the measured requests (the warmup request is left out):
    client = sum of the six CLIENT_PARTS; server = server_evaluate_and_response_encode_s; wall = the client clock from
    key generation to the decoded record (warm_single_bucket_wall_s); offline = database_dependent_offline_s, the
    time of the server's offline precomputation, measured once; setup = matrix_s + server_context_s + offline."""
    d = root / BUCKETS / "results" / rel
    v, plan = load(d / "VERIFIED.json"), load(d / "PLAN.json")
    assert v["status"] == "PASS" and all(t["whole_response_field_parity"] and t["record_byte_parity"] for t in v["trials"])
    trials = [t for t in v["trials"] if not t["warmup"]]
    assert len(trials) == measured and len(v["trials"]) == measured + 1
    size = {}
    for key in ("request_bytes", "response_bytes", "key_bytes"):
        values = {t[key] for t in trials}
        assert len(values) == 1, (rel, key, values)
        size[key] = values.pop()
    s = v["server_setup"]
    return dict(client=st.mean(sum(t[k] for k in CLIENT_PARTS) for t in trials),
                server=st.mean(t["server"]["server_evaluate_and_response_encode_s"] for t in trials),
                wall=st.mean(t["warm_single_bucket_wall_s"] for t in trials),
                offline=s["database_dependent_offline_s"],
                setup=s["matrix_s"] + s["server_context_s"] + s["database_dependent_offline_s"],
                request=size["request_bytes"], response=size["response_bytes"], key=size["key_bytes"],
                records=_argument(plan["server_command"], "--record-count"),
                width=_argument(plan["server_command"], "--record-bytes"),
                server_cpus=plan["server_cpus"], targets=len({t["target"] for t in trials}))


def four_core_bucket(root, name):
    """The four NQ buckets of the current setting (server cores 24-27, client 28-31, three targets once each after
    one warmup, real NQ records): cluster_64, cluster_128, text_32 (results/lowbudget_costs) and text_10
    (results/docround). Adds the public bucket count of the stage from the plan written beside the run."""
    folder = "docround" if name == "text_10" else "lowbudget_costs"
    b = warm_bucket(root, f"{folder}/{name}", measured=3)
    plan = load(root / BUCKETS / "results" / folder / f"{name}_PLAN.json")
    assert b["server_cpus"] == [24, 25, 26, 27] and b["targets"] == 3 and (plan["records"], plan["width"]) == (b["records"], b["width"])
    return dict(b, buckets=plan["buckets"])


def sixty_core_bucket(root, case):
    """A bucket of the older control group (server cores 0-59, client 60-63, 30 targets x 3 after one warmup)."""
    b = warm_bucket(root, f"client_cost_warm_v3/{case}", measured=90)
    assert b["server_cpus"] == list(range(60)) and b["targets"] == 30
    return b


# ------------------------------------------------------------------------------------------------ series C
def comm_shape(root, name):
    """One bucket shape of the 2026-11-03 accounting (results/out/<name>/): request, key and response bytes, equal
    over the three measured queries, and the public bucket count of the round."""
    d = root / COMM / "results/out"
    v, plan = load(d / name / "VERIFIED.json"), load(d / f"{name}_PLAN.json")
    assert v["status"] == "PASS" and all(t["whole_response_field_parity"] and t["record_byte_parity"] for t in v["trials"])
    trials = [t for t in v["trials"] if not t["warmup"]]
    assert len(trials) == 3
    size = {}
    for key in ("request_bytes", "key_bytes", "response_bytes"):
        values = {t[key] for t in trials}
        assert len(values) == 1, (name, key, values)
        size[key] = values.pop()
    row = next(r for r in jsonl(d / "SHAPES.jsonl") if r["name"] == name)
    assert (row["request"], row["key"], row["response"], row["buckets"], row["constant"]) == (
        size["request_bytes"], size["key_bytes"], size["response_bytes"], plan["buckets"], True)
    return dict(buckets=plan["buckets"], request=size["request_bytes"], key=size["key_bytes"], response=size["response_bytes"],
                records=plan["records"], width=plan["width"], content=plan["content"])


def comm_round(shape):
    """A batch-PIR round as the accounting splits it, in MiB per search: online = buckets x (request - key + response),
    pre = buckets x key (the fresh key of every bucket request can be generated before the query is known)."""
    return dict(online=shape["buckets"] * (shape["request"] - shape["key"] + shape["response"]) / MIB,
                pre=shape["buckets"] * shape["key"] / MIB)


def cost_report(path):
    """Numbers of a PACMANN cost report. The report labels them MB and KB; the tables divide by 1024 (MiB, GiB)."""
    text = Path(path).read_text(encoding="utf-8")

    def field(label):
        line = next(x for x in text.splitlines() if label in x)
        return float(line.rsplit(":", 1)[1])
    return dict(storage_mb=field("Storage (MB)"), offline_kb=field("Offline Communication Cost Per Q (KB, amt.)"),
                online_kb=field("Online Communication Per Q (KB)"))


def pacmann_run(run_dir, queries):
    """A PACMANN run with the corrected batching: MiB per search of the sub-queries it issues and of the amortized
    hint streaming. The report's online figure assumes two sub-queries per partition, so the online traffic is
    recounted: sub-queries issued per search (diag.json, sum of the err_* counters / queries) x bytes per sub-query
    (report online KB x 1024 / 1920)."""
    rep, diag = cost_report(run_dir / "cost_report.txt"), load(run_dir / "diag.json")
    assert diag["out_served"] == diag["requested_slots"] and diag["out_missing"] == 0
    issued = sum(v for k, v in diag.items() if k.startswith("err_")) / queries
    per_query = rep["online_kb"] * 1024 / 1920
    assert per_query == int(per_query)
    return dict(online=issued * per_query / MIB, epoch=rep["offline_kb"] / 1024, issued=issued, bytes_per_sub_query=int(per_query),
                storage_gib=rep["storage_mb"] / 1024)


def pacmann_adaptation(root, corpus, dim):
    """Mean over the three seeds of pacmann_run for the adaptation on one corpus (MIRACL: 799 queries, else 400)."""
    base = root / COMM / "results/inputs"
    if corpus == "miracl":
        assert dim == 192
        runs = [pacmann_run(base / "miracl/adaptation" / f"pacmann_s{s}", 799) for s in (1, 2, 3)]
    else:
        runs = [pacmann_run(base / "pacmann_adaptation" / corpus / f"pac{dim}_s{s}", 400) for s in (1, 2, 3)]
    return {k: st.mean(r[k] for r in runs) for k in runs[0]}


def pacmann_released(root, corpus):
    """Released PACMANN: online and amortized hint traffic as its own report states them (mean of three runs; on NQ
    the one September run), and its client storage."""
    base = root / COMM / "results/inputs"
    if corpus == "nq":
        reps = [cost_report(base / "released_nq/pacmann_nq/cost_report.txt")]
    elif corpus == "miracl":
        reps = [cost_report(base / "miracl/released" / f"pacmann_s{s}" / "cost_report.txt") for s in (1, 2, 3)]
    else:
        reps = [cost_report(base / "pacmann_released" / corpus / f"pacmann_s{s}" / "cost_report.txt") for s in (1, 2, 3)]
    return dict(online=st.mean(r["online_kb"] for r in reps) / 1024, epoch=st.mean(r["offline_kb"] for r in reps) / 1024,
                storage_gib=st.mean(r["storage_mb"] for r in reps) / 1024)


def tiptoe_messages(root, corpus, released):
    """Tiptoe's own messages in MiB per search: online (query up, answer down) and token (the hint-token exchange,
    which does not depend on the query). Means over the three runs recorded in the results file of the baseline runs;
    released NQ: mean over the 400 queries of the September run with the released encoder."""
    base = root / COMM / "results/inputs"
    if released and corpus == "nq":
        q = jsonl(base / "released_nq/tiptoe_nq/queries.jsonl")
        assert len(q) == 400
        return dict(online=st.mean(r["online_up_mib"] + r["online_down_mib"] for r in q),
                    token=st.mean(r["token_up_mib"] + r["token_down_mib"] for r in q))
    if released:
        runs = load(base / "released_beir5/RESULTS.json")[corpus]["tiptoe"]["comm"]
        assert len(runs) == 3
        return dict(online=st.mean(r["online"] for r in runs), token=st.mean(r["token"] for r in runs))
    runs = load(base / "seeds_pacimg/RESULTS.json")["imgquery" if corpus == "wiki6m" else corpus]["comm"]
    assert len(runs) == 3
    return dict(online=st.mean(r["online_mib"] for r in runs), token=st.mean(r["token_mib"] for r in runs))


def pillar_counts(root, corpus, encoder):
    """Row counts of our PILLAR Tree re-implementation (three builds each), written by the PILLAR baseline experiment:
    experiments/baselines_pillar/results/pillar_cmp_1104/work/<corpus>/COST_COUNTS[_minilm].json, and for MIRACL
    experiments/miracl/results/base/pillar/work/miracl/COST_COUNTS[_minilm].json."""
    name = "COST_COUNTS_minilm.json" if encoder == "minilm" else "COST_COUNTS.json"
    if corpus == "miracl":
        return load(root / "experiments/miracl/results/base/pillar/work/miracl" / name)
    return load(root / "experiments/baselines_pillar/results/pillar_cmp_1104/work" / corpus / name)
