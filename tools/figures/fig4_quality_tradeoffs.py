#!/usr/bin/env python3
"""Figure 4 (quality_tradeoffs.pdf): rebuild its three plotted series from the raw per-build results, compare them
with the data file the figure was drawn from, and draw the figure again.

Written for the artifact release; it is not part of any measured pipeline.

The figure of the paper was drawn on 2026-10-29 by experiments/quality_three_seeds/figure/build_figure.py from
experiments/quality_three_seeds/figure/evidence.json. That script reads, per corpus:
    probe[].p, probe[].ndcg                               FP32 + cross-encoder, R = 32, every tested p
    quantization[].bits, .ndcg_at10, .ann_top10_agreement SAQ at 0.5 ... 4 bits, selected p, R = 32
    quality.fp32.ndcg_at10                                FP32 at the selected p
and plots
    (a) 100 * (ndcg at p = 512 - ndcg at p)               (b) 100 * (fp32 ndcg - SAQ ndcg)      (c) 100 * ann_top10_agreement
These fields are three-build means stored as fractions with four decimals, that is, the two-decimal percentages of
supplementary Tables S1 and S2. The other fields of evidence.json are older single-build (first seed) values that the
figure does not read; see the README of the experiment.

This tool
  1. recomputes every such field as the mean of the three per-build values of the raw files
         p sweep        experiments/quality_three_seeds/results/cells/*/*__extended.json.gz (per query; each per-build
                        mean is also checked against results/TABLES_extended.json)
         1 and 2 bits   experiments/quality_three_seeds/results/cells/*/*__core.json (per query)
         other bits     experiments/bit_sweep_full_split/results/bits/*/*__bits.json (per query)
     and checks that it equals the stored value at the stored precision (also the MRR and recall fields of the same
     rows, which are three-build means too but are not plotted);
  2. checks that the three plotted series built from the raw values equal those built from evidence.json;
  3. draws the figure with the plotting statements of build_figure.py, if matplotlib is installed, and compares the
     PDF with the printed one, paper/figures/quality_tradeoffs.pdf. A PDF written by matplotlib records its creation
     time; the tool writes the creation time of the printed file (2026-10-29 08:14:35, UTC+9), so with matplotlib
     3.11.1, the version that made the printed file, the two files are equal byte for byte.
Steps 1 and 2 need only the standard library.

usage: python tools/figures/fig4_quality_tradeoffs.py [--out FILE.pdf] [--no-plot]
"""
import argparse
import datetime
import hashlib
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT / "tools" / "tables"))
import _quality_raw as raw  # noqa: E402

FIGURE = ROOT / "experiments/quality_three_seeds/figure"
PRINTED = ROOT / "paper/figures/quality_tradeoffs.pdf"
PRINTED_CREATED = datetime.datetime(2026, 10, 29, 8, 14, 35)                  # local time of the run, UTC+9
BITS = ("0.5", "1", "1.5", "2", "3", "4")


def from_raw(corpus):
    """The fields of one corpus that the figure script reads (and their unplotted neighbours) as unrounded
    three-build means in percent, from the raw files."""
    probe = [dict(p=p, ndcg=raw.mean(raw.sweep3(ROOT, corpus, "exact_fp32", p, 32, "ndcg_at10")),
                  mrr=raw.mean(raw.sweep3(ROOT, corpus, "exact_fp32", p, 32, "mrr_at10")),
                  ann_top10=raw.mean(raw.sweep3(ROOT, corpus, "exact_fp32", p, 32, "ann_top10_agreement")))
             for p in raw.GRID]
    quantization = []
    for b in BITS:
        def get(metric):
            values = raw.core3(ROOT, corpus, "saq_b" + b, "ce17m", metric) if b in ("1", "2") else raw.bits3(ROOT, corpus, b, metric)
            return raw.mean(values)
        quantization.append(dict(bits=float(b), ndcg_at10=get("ndcg_at10"), mrr_at10=get("mrr_at10"),
                                 ann_top10_agreement=get("ann_top10_agreement")))
    fp32 = raw.mean(raw.core3(ROOT, corpus, "exact_fp32", "ce17m", "ndcg_at10"))
    return dict(probe=probe, quantization=quantization, fp32_ndcg=fp32)


def snap(percent, stored_fraction):
    """(the mean rounded to the precision of evidence.json, as a fraction; whether it is a tie).

    evidence.json stores a mean in percent with two decimals, divided by 100. A mean that falls exactly on xx.xx5 (the
    recall fields are multiples of 0.025) has two correct roundings; which one a program prints depends on the last
    bit of its floating-point sum. For such a tie the stored neighbour is kept and the tie is counted."""
    rounded = round(round(percent, 2) / 100, 4)
    tie = abs(abs(percent - 100 * stored_fraction) - 0.005) < 1e-9
    return (stored_fraction if tie else rounded), tie


def from_evidence(block):
    return dict(probe=[dict(p=r["p"], ndcg=r["ndcg"], mrr=r["mrr"], ann_top10=r["ann_top10"]) for r in block["probe"]],
                quantization=[dict(bits=float(r["bits"]), ndcg_at10=r["ndcg_at10"], mrr_at10=r["mrr_at10"],
                                   ann_top10_agreement=r["ann_top10_agreement"]) for r in block["quantization"]],
                fp32_ndcg=block["quality"]["fp32"]["ndcg_at10"])


def series(d):
    """The three plotted series, computed as build_figure.py computes them."""
    reference = next(r["ndcg"] for r in d["probe"] if r["p"] == 512)
    return dict(a=[(r["p"], 100 * (reference - r["ndcg"])) for r in d["probe"]],
                b=[(r["bits"], 100 * (d["fp32_ndcg"] - r["ndcg_at10"])) for r in d["quantization"]],
                c=[(r["bits"], 100 * r["ann_top10_agreement"]) for r in d["quantization"]])


def check():
    evidence = raw.load(FIGURE / "evidence.json")["datasets"]
    assert list(evidence) == list(raw.CORPORA)
    rebuilt, fields, plotted, ties, points = {}, 0, 0, 0, 0
    for corpus in raw.CORPORA:
        mine, theirs = from_raw(corpus), from_evidence(evidence[corpus])
        for a, b in zip(mine["probe"] + mine["quantization"], theirs["probe"] + theirs["quantization"]):
            assert a.keys() == b.keys() and a.get("p") == b.get("p") and a.get("bits") == b.get("bits")
            for k in a:
                if k in ("p", "bits"):
                    continue
                a[k], tie = snap(a[k], b[k])
                assert abs(a[k] - b[k]) < 1e-9, (corpus, k, a, b)
                fields, ties = fields + 1, ties + tie
                plotted += k in ("ndcg", "ndcg_at10", "ann_top10_agreement")
        mine["fp32_ndcg"], tie = snap(mine["fp32_ndcg"], theirs["fp32_ndcg"])
        assert abs(mine["fp32_ndcg"] - theirs["fp32_ndcg"]) < 1e-9, corpus
        fields, plotted, ties = fields + 1, plotted + 1, ties + tie
        s_mine, s_theirs = series(mine), series(theirs)
        for panel in "abc":
            for (x1, y1), (x2, y2) in zip(s_mine[panel], s_theirs[panel]):
                assert x1 == x2 and f"{y1:.2f}" == f"{y2:.2f}", (corpus, panel, x1, y1, y2)
                points += 1
        rebuilt[corpus] = s_mine
    print(f"evidence.json: {fields} stored fields compared with three-build means of the raw files ({plotted} of them read "
          f"by the figure script); all equal at the stored precision, {ties} of them exact rounding ties")
    print(f"plotted series (a), (b), (c): {points} points rebuilt from the raw files, all equal to two decimals")
    return rebuilt


def draw(rebuilt, out):
    """Plotting statements of experiments/quality_three_seeds/figure/build_figure.py, fed with the rebuilt series."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import ConnectionPatch, Rectangle

    colors = ["#0072B2", "#D55E00", "#009E73", "#CC79A7", "#E69F00", "#333333"]
    markers = ["o", "s", "^", "D", "v", "X"]
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8, "axes.labelsize": 8, "axes.titlesize": 8.5,
                         "xtick.labelsize": 7.5, "ytick.labelsize": 7.5, "pdf.fonttype": 42, "ps.fonttype": 42,
                         "axes.spines.top": False, "axes.spines.right": False})
    fig, axes = plt.subplots(1, 3, figsize=(7.10, 2.10))
    fig.subplots_adjust(left=.067, right=.995, bottom=.20, top=.78, wspace=.37)
    zoom_p = axes[0].inset_axes([.50, .52, .48, .46], zorder=4)
    zoom_b = axes[1].inset_axes([.49, .52, .49, .46], zorder=4)
    for corpus, color, marker in zip(raw.CORPORA, colors, markers):
        s = rebuilt[corpus]
        style = dict(color=color, marker=marker, linewidth=1, markersize=3, markeredgewidth=.45)
        px, py = zip(*s["a"])
        bx, by = zip(*s["b"])
        axes[0].plot(px, py, label=raw.LABEL[corpus], **style)
        axes[1].plot(bx, by, **style)
        axes[2].plot(bx, [y for _, y in s["c"]], **style)
        zoom_p.plot(px, py, **style)
        zoom_b.plot(bx, by, **style)
    for ax in (axes[0], zoom_p):
        ax.set_xscale("log", base=2)
        ax.axvline(128, color="#7A8791", linestyle=":", linewidth=.7, zorder=1)
    axes[0].set(xlim=(.9, 570), ylim=(-2, 61), xticks=[1, 4, 16, 64, 512], xticklabels=["1", "4", "16", "64", "512"],
                xlabel="Probed clusters, p", ylabel="nDCG loss (points)", title="(a) FP32, relative to p = 512")
    zoom_p.set(xlim=(30, 550), ylim=(-.6, 13), yticks=[0, 6, 12], xticks=[32, 128, 512], xticklabels=["32", "128", "512"])
    axes[1].set(xlim=(.38, 4.12), ylim=(-.9, 11.5), xlabel="Average bits / dimension", ylabel="nDCG loss (points)",
                title="(b) Relative to matched FP32")
    axes[2].set(xlim=(.38, 4.12), ylim=(20, 100), xlabel="Average bits / dimension", ylabel="ANN recall@10 (%)",
                title="(c) ANN recall")
    for ax in axes[1:]:
        ax.set_xticks([.5, 1, 2, 3, 4], ["0.5", "1", "2", "3", "4"])
    zoom_b.set(xlim=(.95, 4.05), ylim=(-.2, 1.4), yticks=[0, .6, 1.2], xticks=[1, 2, 3, 4])
    for ax in [*axes, zoom_p, zoom_b]:
        ax.grid(axis="y", color="#DDDDDD", linewidth=.45, zorder=0)
    for ax in (axes[0], axes[1], zoom_p, zoom_b):
        ax.axhline(0, color="#888888", linewidth=.55, linestyle="--", zorder=1)
    for parent, inset in [(axes[0], zoom_p), (axes[1], zoom_b)]:
        inset.tick_params(labelsize=7, pad=1, length=2)
        inset.set_facecolor("white")
        inset.spines[["top", "right"]].set_visible(True)
        inset.text(.97, .96, "Zoom", transform=inset.transAxes, ha="right", va="top", fontsize=6.5, color="#59636C")
        for spine in inset.spines.values():
            spine.set_color("#66717D")
            spine.set_linewidth(.5)
        left, right = inset.get_xlim()
        bottom, top = inset.get_ylim()
        parent.add_patch(Rectangle((left, bottom), right - left, top - bottom, fill=False, color="#66717D", linewidth=.65,
                                   linestyle=(0, (3, 2)), zorder=3))
        for x, corner in [(left, (0, 0)), (right, (1, 0))]:
            parent.add_artist(ConnectionPatch(xyA=(x, top), coordsA=parent.transData, xyB=corner, coordsB=inset.transAxes,
                                              color="#66717D", linewidth=.5, zorder=1))
    handles, names = axes[0].get_legend_handles_labels()
    fig.legend(handles, names, loc="upper center", bbox_to_anchor=(.52, .995), ncol=6, frameon=False, handlelength=1.4,
               columnspacing=1.15, handletextpad=.35, fontsize=8)
    # matplotlib writes a naive creation time with the offset of time.timezone; pin both to those of the printed file
    saved = time.timezone, time.daylight
    time.timezone, time.daylight = -9 * 3600, 0
    try:
        fig.savefig(out, metadata={"CreationDate": PRINTED_CREATED})
    finally:
        time.timezone, time.daylight = saved
    plt.close(fig)
    return matplotlib.__version__


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=ROOT / "experiments/quality_three_seeds/derived/quality_tradeoffs_rebuilt.pdf")
    ap.add_argument("--no-plot", action="store_true")
    args = ap.parse_args()
    rebuilt = check()
    if args.no_plot:
        return 0
    try:
        import matplotlib  # noqa: F401
    except ImportError:
        print("matplotlib is not installed: the check above ran, the figure was not drawn")
        return 0
    args.out.parent.mkdir(parents=True, exist_ok=True)
    version = draw(rebuilt, args.out)
    digest = hashlib.sha256(args.out.read_bytes()).hexdigest()
    print(f"drew {args.out} (matplotlib {version}, sha256 {digest})")
    if PRINTED.exists():
        same = args.out.read_bytes() == PRINTED.read_bytes()
        print(f"{PRINTED.relative_to(ROOT).as_posix()}: " + ("equal byte for byte" if same else
              "differs (the printed file was written by matplotlib 3.11.1; another version writes other bytes)"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
