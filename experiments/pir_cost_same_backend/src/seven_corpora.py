"""Per-search cost of PACMANN, PILLAR and ours on the same PIR for the seven text corpora, with and without the R = 32
document round, and the multiples of ours.
Variants of the per-bucket times: "original" = the first run of every shape; "mean3" = the mean of the first three runs
(the original one and repeat passes 1 and 2) for every shape that has them, the first run otherwise; "mean" = the PACMANN
step shape over all its runs (kept for comparison only). Repeat passes: results/RESULTS_rep*.jsonl, rows named rep<p>_<shape>.
usage: python seven_corpora.py   -> prints the tables, writes results/SEVEN.json"""
import json
import statistics as st
from pathlib import Path

HERE = Path(__file__).resolve().parent
MIB = 2 ** 20
DS = ("nq", "msmarco", "miracl", "dbpedia", "hotpotqa", "fever", "climate-fever")
rows = {}
for line in (HERE / "results/RESULTS.jsonl").read_text().splitlines():
    r = json.loads(line)
    rows[r["name"]] = r
rep = {}      # shape -> {pass: row}
for p in sorted(HERE.glob("results/RESULTS_rep*.jsonl")):
    for line in p.read_text().splitlines():
        r = json.loads(line)
        tag, shape = r["name"].split("_", 1)
        assert tag.startswith("rep") and int(tag[3:]) not in rep.get(shape, {}), r["name"]
        rep.setdefault(shape, {})[int(tag[3:])] = r


def runs(name, variant):
    """Rows whose per-query times are averaged for this shape."""
    have = rep.get(name, {})
    if variant == "mean3" and 1 in have and 2 in have:
        return [rows[name], have[1], have[2]]
    if variant == "mean" and name.endswith("_pacmann192_step"):
        return [rows[name]] + [have[p] for p in sorted(have)]
    return [rows[name]]


def mib(r):
    return r["queries_per_search"] * (r["request_bytes"] + r["response_bytes"]) / MIB


def total(parts, variant):
    return dict(q=sum(r["queries_per_search"] for r in parts), mib=sum(map(mib, parts)),
                cli=sum(r["queries_per_search"] * st.mean(x["client_cpu_s"]["mean"] for x in runs(r["name"], variant)) for r in parts),
                srv=sum(r["queries_per_search"] * st.mean(x["server_cpu_s"]["mean"] for x in runs(r["name"], variant)) for r in parts))


SHAPES = ("pacmann192_step", "pillar_c3_level0", "pillar_c3_level1", "pillar_c3_level2", "pillar_c3_level3", "pillar_c3_emb", "ours_cluster", "ours_text32", "text10")
step_runs = {ds: [x["server_cpu_s"]["mean"] for x in runs(f"{ds}_pacmann192_step", "mean")] for ds in DS}
print("PACMANN step shape, server core-s per bucket query: original run, repeat passes | mean of the first three, of all; (max - min) / mean over the first three")
for ds in DS:
    v = step_runs[ds]
    print(f"  {ds:14s} " + "  ".join(f"{x:.4f}" for x in v) + f"  | {st.mean(v[:3]):.4f}  {st.mean(v):.4f}  {(max(v[:3]) - min(v[:3])) / st.mean(v[:3]) * 100:.0f}%")
three = {f"{ds}_{x}": len(runs(f"{ds}_{x}", "mean3")) for ds in DS for x in SHAPES}
print("shapes with three runs:", sum(1 for n in three.values() if n == 3), "of", len(three), "| with one:", sorted(k for k, n in three.items() if n == 1)[:6], "...")
print()

# server core-s per bucket query of every run of every shape that has repeats, to see the run-to-run variation
spread = {}
for name in sorted(three):
    if three[name] == 3:
        v = [x["server_cpu_s"]["mean"] for x in runs(name, "mean3")]
        spread[name] = dict(runs=v, mean=st.mean(v), spread=(max(v) - min(v)) / st.mean(v))

summary = {"step_runs": step_runs, "runs_used_mean3": three, "spread_mean3": spread, "variants": {}}
for variant in ("original", "mean3", "mean"):
    print("=" * 30, {"original": "first run of every shape", "mean3": "mean of the first three runs where a shape has them", "mean": "PACMANN step = mean of all its runs"}[variant])
    print(f"{'corpus':14s} {'system':14s} {'queries':>8s} {'MiB':>10s} {'srv core-s':>11s} {'cli core-s':>11s} {'x MiB':>7s} {'x srv':>7s}")
    per = {}
    for ds in DS:
        step = rows[f"{ds}_pacmann192_step"]
        pil = [rows[f"{ds}_pillar_c3_{k}"] for k in ("level0", "level1", "level2", "level3", "emb")]
        t32, t10 = rows[f"{ds}_ours_text32"], rows[f"{ds}_text10"]
        per[ds] = {
            "PACMANN": total([step, t10], variant), "PACMANN + CE": total([step, t32], variant),
            "PILLAR": total(pil + [t10], variant), "PILLAR + CE": total(pil + [t32], variant),
            "Ours SAQ2": total([rows[f"{ds}_ours_cluster"], t32], variant), "K=10 round": total([t10], variant), "R=32 round": total([t32], variant),
        }
        o = per[ds]["Ours SAQ2"]
        for label in ("PACMANN", "PACMANN + CE", "PILLAR", "PILLAR + CE", "Ours SAQ2"):
            c = per[ds][label]
            c["x_mib"], c["x_srv"] = c["mib"] / o["mib"], c["srv"] / o["srv"]
            print(f"{ds:14s} {label:14s} {c['q']:8d} {c['mib']:10.2f} {c['srv']:11.1f} {c['cli']:11.1f} {c['x_mib']:7.2f} {c['x_srv']:7.2f}")
        k, r32 = per[ds]["K=10 round"], per[ds]["R=32 round"]
        print(f"{ds:14s} {'K=10 round':14s} {k['q']:8d} {k['mib']:10.2f} {k['srv']:11.1f}    | R=32 round {r32['mib']:.2f} MiB {r32['srv']:.1f} core-s")
    print()
    ranges = {}
    for label in ("PACMANN + CE", "PILLAR + CE", "PACMANN", "PILLAR"):
        for scope, dss in (("three", DS[:3]), ("seven", DS)):
            m = [per[ds][label]["x_mib"] for ds in dss]
            s = [per[ds][label]["x_srv"] for ds in dss]
            ranges[f"{label} | {scope}"] = dict(mib=[min(m), max(m)], srv=[min(s), max(s)])
            print(f"  {label:13s} over {scope:5s} corpora: communication {min(m):.2f}-{max(m):.2f} x   server {min(s):.2f}-{max(s):.2f} x")
    o_m = [per[ds]["Ours SAQ2"]["mib"] for ds in DS]
    o_s = [per[ds]["Ours SAQ2"]["srv"] for ds in DS]
    print(f"  ours over the seven text corpora: {min(o_m):.2f}-{max(o_m):.2f} MiB, {min(o_s):.1f}-{max(o_s):.1f} server core-s")
    print()
    summary["variants"][variant] = dict(per_corpus=per, ranges=ranges)
(HERE / "results/SEVEN.json").write_text(json.dumps(summary, indent=1) + "\n", newline="\n")
