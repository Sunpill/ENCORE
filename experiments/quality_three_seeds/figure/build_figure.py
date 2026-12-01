"""Regenerate the measured sweep figure without modifying presentation tables."""
from pathlib import Path
import json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import ConnectionPatch, Rectangle

here = Path(__file__).resolve().parent
data = json.loads((here / 'evidence.json').read_text(encoding='utf-8'))
labels = ['NQ', 'HotpotQA', 'MS MARCO', 'FEVER', 'Climate-FEVER', 'DBpedia']
colors = ['#0072B2', '#D55E00', '#009E73', '#CC79A7', '#E69F00', '#333333']
markers = ['o', 's', '^', 'D', 'v', 'X']
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 8,
                     'axes.labelsize': 8, 'axes.titlesize': 8.5,
                     'xtick.labelsize': 7.5, 'ytick.labelsize': 7.5,
                     'pdf.fonttype': 42, 'ps.fonttype': 42,
                     'axes.spines.top': False, 'axes.spines.right': False})
fig, axes = plt.subplots(1, 3, figsize=(7.10, 2.10))
fig.subplots_adjust(left=.067, right=.995, bottom=.20, top=.78, wspace=.37)
zoom_p = axes[0].inset_axes([.50, .52, .48, .46], zorder=4)
zoom_b = axes[1].inset_axes([.49, .52, .49, .46], zorder=4)

for (name, ds), label, color, marker in zip(data['datasets'].items(), labels, colors, markers):
    probe = ds['probe']
    reference = next(row['ndcg'] for row in probe if row['p'] == 512)
    px = [row['p'] for row in probe]
    py = [100 * (reference - row['ndcg']) for row in probe]
    bits = ds['quantization']
    bx = [row['bits'] for row in bits]
    by = [100 * (ds['quality']['fp32']['ndcg_at10'] - row['ndcg_at10']) for row in bits]
    agreement = [100 * row['ann_top10_agreement'] for row in bits]
    style = dict(color=color, marker=marker, linewidth=1, markersize=3,
                 markeredgewidth=.45)
    axes[0].plot(px, py, label=label, **style)
    axes[1].plot(bx, by, **style)
    axes[2].plot(bx, agreement, **style)
    # Plot identical curves; each inset only changes the viewing limits.
    zoom_p.plot(px, py, **style)
    zoom_b.plot(bx, by, **style)

for ax in (axes[0], zoom_p):
    ax.set_xscale('log', base=2)
    ax.axvline(128, color='#7A8791', linestyle=':', linewidth=.7, zorder=1)
axes[0].set(xlim=(.9, 570), ylim=(-2, 61), xticks=[1, 4, 16, 64, 512],
            xticklabels=['1', '4', '16', '64', '512'], xlabel='Probed clusters, p',
            ylabel='nDCG loss (points)', title='(a) FP32, relative to p = 512')
zoom_p.set(xlim=(30, 550), ylim=(-.6, 13), yticks=[0, 6, 12],
           xticks=[32, 128, 512], xticklabels=['32', '128', '512'])
axes[1].set(xlim=(.38, 4.12), ylim=(-.9, 11.5), xlabel='Average bits / dimension',
            ylabel='nDCG loss (points)', title='(b) Relative to matched FP32')
axes[2].set(xlim=(.38, 4.12), ylim=(20, 100), xlabel='Average bits / dimension',
            ylabel='ANN recall@10 (%)', title='(c) ANN recall')
for ax in axes[1:]:
    ax.set_xticks([.5, 1, 2, 3, 4], ['0.5', '1', '2', '3', '4'])
zoom_b.set(xlim=(.95, 4.05), ylim=(-.2, 1.4), yticks=[0, .6, 1.2], xticks=[1, 2, 3, 4])
for ax in [*axes, zoom_p, zoom_b]:
    ax.grid(axis='y', color='#DDDDDD', linewidth=.45, zorder=0)
for ax in (axes[0], axes[1], zoom_p, zoom_b):
    ax.axhline(0, color='#888888', linewidth=.55, linestyle='--', zorder=1)
for parent, inset in [(axes[0], zoom_p), (axes[1], zoom_b)]:
    inset.tick_params(labelsize=7, pad=1, length=2)
    inset.set_facecolor('white')
    inset.spines[['top', 'right']].set_visible(True)
    inset.text(.97, .96, 'Zoom', transform=inset.transAxes, ha='right', va='top',
               fontsize=6.5, color='#59636C')
    for spine in inset.spines.values():
        spine.set_color('#66717D')
        spine.set_linewidth(.5)
    left, right = inset.get_xlim()
    bottom, top = inset.get_ylim()
    parent.add_patch(Rectangle((left, bottom), right-left, top-bottom,
                              fill=False, color='#66717D', linewidth=.65,
                              linestyle=(0, (3, 2)), zorder=3))
    for x, corner in [(left, (0, 0)), (right, (1, 0))]:
        parent.add_artist(ConnectionPatch(xyA=(x, top), coordsA=parent.transData,
                                         xyB=corner, coordsB=inset.transAxes,
                                         color='#66717D', linewidth=.5, zorder=1))
handles, names = axes[0].get_legend_handles_labels()
fig.legend(handles, names, loc='upper center', bbox_to_anchor=(.52, .995),
           ncol=6, frameon=False, handlelength=1.4, columnspacing=1.15,
           handletextpad=.35, fontsize=8)
fig.savefig(here / 'quality_tradeoffs.pdf')
fig.savefig(here / 'quality_tradeoffs.png', dpi=240)
plt.close(fig)
