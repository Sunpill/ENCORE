"""LaTeX rows of the supplementary cost tables from the measurements: the per-bucket rows of the three corpora of the main
cost table (tab:supp_swap), those of the other four text corpora, and the per-search rows of all seven (from
results/SEVEN.json written by seven_corpora.py).
usage: python make_tex_tables.py original|mean3|mean [ce|base] [existing table_swap_buckets.tex to compare the first three corpora with]
  ce|base: per-search rows of the adaptations with the cross-encoder (R = 32 document round) or without it (K = 10 round)."""
import json
import statistics as st
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
variant = sys.argv[1]
assert variant in ("original", "mean3", "mean")
rest = sys.argv[2:]
kind = rest.pop(0) if rest and rest[0] in ("ce", "base") else "ce"
rows = {}
for line in (HERE / "results/RESULTS.jsonl").read_text().splitlines():
    r = json.loads(line)
    rows[r["name"]] = r
rep = {}      # shape -> {pass: row}
for p in sorted(HERE.glob("results/RESULTS_rep*.jsonl")):
    for line in p.read_text().splitlines():
        r = json.loads(line)
        tag, shape = r["name"].split("_", 1)
        rep.setdefault(shape, {})[int(tag[3:])] = r


def runs(name):
    # original: the first run; mean3: the first three runs (the original one and repeat passes 1 and 2) where a shape has
    # them; mean: the PACMANN step shape over all its runs. As in seven_corpora.py.
    have = rep.get(name, {})
    if variant == "mean3" and 1 in have and 2 in have:
        return [rows[name], have[1], have[2]]
    if variant == "mean" and name.endswith("_pacmann192_step"):
        return [rows[name]] + [have[p] for p in sorted(have)]
    return [rows[name]]


NAMES = {"nq": "NQ", "msmarco": "MS~MARCO", "miracl": "MIRACL", "dbpedia": "DBpedia", "hotpotqa": "HotpotQA", "fever": "FEVER", "climate-fever": "Climate-FEVER"}
SHAPES = (("pacmann192_step", "PACMANN graph records"), ("pillar_c3_level0", "PILLAR tree level 0"), ("pillar_c3_level1", "PILLAR tree level 1"),
          ("pillar_c3_level2", "PILLAR tree level 2"), ("pillar_c3_level3", "PILLAR tree leaves"), ("pillar_c3_emb", "PILLAR embedding blocks"),
          ("ours_cluster", r"\ours{} clusters"), ("ours_text32", "Documents, $R=32$"), ("text10", "Documents, $K=10$"))
TIMES, END, MIDRULE = r"$\times$", " " + chr(92) * 2, chr(92) + "midrule"


def num(x, d=0):
    return f"{x:,.{d}f}".replace(",", "{,}")


def bucket_rows(dss):
    out = []
    for ds in dss:
        for i, (suffix, label) in enumerate(SHAPES):
            r = rows[f"{ds}_{suffix}"]
            server = st.mean(x["server_cpu_s"]["mean"] for x in runs(r["name"]))
            client = st.mean(x["client_cpu_s"]["mean"] for x in runs(r["name"]))
            out.append(f"{NAMES[ds] if i == 0 else ''} & {label} & {num(r['queries_per_search'])} & {num(r['records_in_bucket'])} {TIMES} {num(r['width'])} & "
                       f"{server:.3f} & {client:.3f} & {r['server_setup_cpu_s']:.1f} & {r['server_peak_rss_kb'] / 2 ** 20:.1f} & "
                       f"{r['request_bytes'] / 1024:.0f} & {r['response_bytes'] / 1024:.0f}{END}")
        out.append(MIDRULE)
    return out


MAIN, MORE = ("nq", "msmarco", "miracl"), ("hotpotqa", "fever", "climate-fever", "dbpedia")
if rest:      # with the original runs the generator must reproduce the rows that are already in the paper
    have = [l.rstrip() for l in Path(rest[0]).read_text(encoding="utf-8").splitlines()]
    gen = bucket_rows(MAIN)
    missing = [l for l in gen if l not in have]
    print(f"existing table: {len(gen) - len(missing)} of {len(gen)} generated lines found verbatim")
    for l in missing:
        print("  NOT FOUND:", l)
print("% ---- per-bucket rows, main three")
print("\n".join(bucket_rows(MAIN)))
print("% ---- per-bucket rows, other four")
print("\n".join(bucket_rows(MORE)[:-1]))
seven = json.loads((HERE / "results/SEVEN.json").read_text())["variants"][variant]["per_corpus"]
print("% ---- per-search rows, seven corpora")
for ds in ("nq", "hotpotqa", "msmarco", "fever", "climate-fever", "dbpedia", "miracl"):
    o = seven[ds]["Ours SAQ2"]
    cells = []
    for label in (("PACMANN + CE", "PILLAR + CE") if kind == "ce" else ("PACMANN", "PILLAR")):
        c = seven[ds][label]
        cells += [f"{num(c['mib'], 2)} ({c['x_mib']:.1f})", f"{num(c['srv'], 1)} ({c['x_srv']:.1f})"]
    print(f"{NAMES[ds]} & " + " & ".join(cells) + f" & {num(o['mib'], 2)} & {num(o['srv'], 1)}{END}")
