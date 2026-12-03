#!/usr/bin/env python3
"""Draw the community sweep: run 1's comparison, and AMI by layer.

EXPLORATORY, NOT REGISTERED. Reads kg/communities/representation/
summary-four-encoders.json and layer-sweep.json (written by
kg/community_sweep.py) and nothing else: no Neo4j, no per-site data.

HOW TO RUN (from the repo root, in WSL)
    .venv-app/bin/python kg/plot_community_sweep.py OUT_DIR

WHAT THEY SHOW
    four-encoders-comparison   run 1, drawn as the 10-30 comparison figure is
                               (plot_representation_communities.py), with
                               HuBERT and WavLM rows.
    four-encoders-crosstab     run 1, each community's /d/ share with Wilson
                               and word-resampled intervals, as in 10-30.
    layer-sweep                AMI of the seeded partition by layer, one line
                               per encoder, one panel per grouping (all eight);
                               bands are the range over stability seeds 1-20;
                               MFCC as a level line with its seed range.
    layer-sweep-intervals      /t/-/d/ and speaker only, one panel per encoder:
                               the seeded AMI with its seed band and its
                               word-resampled 95% interval, beside MFCC's. The
                               interval gives scale; nothing is called by it.

THE BUCKEYE RULE
    Aggregates only. Labels are encoder names, layer numbers and AMI values;
    no words, lemmas, site IDs or speaker codes.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import plot_representation_communities as prc  # noqa: E402
from plot_communities import GRID, INK, INK_2, SURFACE, style  # noqa: E402

DIR = Path(__file__).resolve().parent / "communities" / "representation"
RUN1 = DIR / "summary-four-encoders.json"
SWEEP = DIR / "layer-sweep.json"

NAMES = {"wavjepa": "WavJEPA", "wav2vec2": "wav2vec2-base", "hubert": "HuBERT base",
         "wavlm": "WavLM base", "mfcc": "MFCC"}
# The dataviz skill's reference categorical slots 1-4, in fixed order.
COLOURS = {"wavjepa": "#2a78d6", "wav2vec2": "#eb6834", "hubert": "#1baf7a",
           "wavlm": "#eda100"}
MFCC = "#52514e"
PANELS = [("label", "underlying /t/–/d/"), ("speaker", "speaker"),
          ("pair", "vowel–following pair"), ("word", "word"),
          ("vowel", "preceding vowel"), ("following", "following segment"),
          ("lemma", "lemma"), ("site_phone", "Site–Phone partition")]
CAPTION = ("Exploratory, not registered: no predictions written before the run, no probe "
           "trained. ɾ span, 10,334 sites from 40 speakers; normalized input; kNN graph "
           "(z-scored, cosine, k = 15), Louvain at resolution 1, seed 20261030.")


def run1_figures(out: Path) -> list[Path]:
    s = json.loads(RUN1.read_text())
    prc.NAMES.update(NAMES)
    # Two lines, below the /t/-/d/ panel's two-line axis label.
    prc.CAPTION = "\n\n\n" + CAPTION.replace(" ɾ span", "\nɾ span")
    a, b = out / "four-encoders-comparison.png", out / "four-encoders-crosstab.png"
    prc.comparison_figure(s, a)
    top = max(max(c["word_resampled_95"][1], c["wilson_95"][1])
              for v in s["representations"].values() for c in v["communities"])
    prc.crosstab_figure(s, b, width=30, wrap_titles=True, xmax=min(1.0, top + 0.03))
    return [a, b]


def sweep_figure(s: dict, out: Path) -> Path:
    layers = np.arange(13)
    fig, axes = plt.subplots(2, 4, figsize=(17, 8.2), facecolor=SURFACE, sharex=True)
    for ax, (t, title) in zip(axes.flat, PANELS):
        style(ax)
        mf = s["mfcc"]
        lo, hi = mf["stability"]["ami_range"][t]
        ax.axhspan(lo, hi, color=MFCC, alpha=0.12, lw=0, zorder=1)
        ax.axhline(mf["comparison"][t], color=MFCC, lw=1.5, ls=(0, (4, 3)), zorder=2)
        for e, rows in s["encoders"].items():
            r = [rows[str(l)] for l in layers]
            y = [x["comparison"][t] for x in r]
            band = np.array([x["stability"]["ami_range"][t] for x in r])
            ax.fill_between(layers, band[:, 0], band[:, 1], color=COLOURS[e], alpha=0.18,
                            lw=0, zorder=2)
            ax.plot(layers, y, color=COLOURS[e], lw=2, marker="o", ms=4,
                    markeredgecolor=SURFACE, markeredgewidth=1, zorder=3)
        ax.set_title(title, color=INK, fontsize=11, loc="left")
        ax.set_ylim(bottom=0)
        ax.grid(axis="y", color=GRID, lw=0.6)
        ax.set_axisbelow(True)
        ax.set_xticks(layers[::2])
        ax.tick_params(labelsize=8.5, colors=INK_2)
    for ax in axes[1]:
        ax.set_xlabel("layer", color=INK_2, fontsize=9)
    for ax in axes[:, 0]:
        ax.set_ylabel("AMI with the grouping", color=INK_2, fontsize=9)
    handles = [plt.Line2D([], [], color=COLOURS[e], lw=2, marker="o", ms=4, label=NAMES[e])
               for e in COLOURS]
    handles.append(plt.Line2D([], [], color=MFCC, lw=1.5, ls=(0, (4, 3)), label="MFCC (no layers)"))
    fig.legend(handles=handles, loc="upper right", ncol=5, frameon=False, labelcolor=INK_2,
               fontsize=9.5, bbox_to_anchor=(0.995, 1.0))
    fig.suptitle("What each layer's communities share with each grouping "
                 "(adjusted mutual information)", color=INK, fontsize=13, x=0.01, ha="left",
                 y=1.0)
    fig.text(0.01, -0.035, CAPTION + "\nLine: the seeded partition. Band: the range over "
             "stability seeds 1–20 (Louvain's instability, not sampling uncertainty). "
             "Each panel has its own y-axis; /t/–/d/ is an order of magnitude below the rest.",
             color=INK_2, fontsize=8.5)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    path = out / "layer-sweep.png"
    fig.savefig(path, dpi=200, bbox_inches="tight", facecolor=SURFACE)
    plt.close(fig)
    return path


def intervals_figure(s: dict, out: Path) -> Path:
    layers = np.arange(13)
    fig, axes = plt.subplots(2, 4, figsize=(17, 7.6), facecolor=SURFACE, sharex=True,
                             sharey="row")
    mf = s["mfcc"]
    for row, (t, title) in enumerate((("label", "underlying /t/–/d/"), ("speaker", "speaker"))):
        for ax, (e, rows) in zip(axes[row], s["encoders"].items()):
            style(ax)
            mlo, mhi = mf["ami_word_resampled_95"][t]
            ax.axhspan(mlo, mhi, color=MFCC, alpha=0.12, lw=0, zorder=1)
            ax.axhline(mf["comparison"][t], color=MFCC, lw=1.5, ls=(0, (4, 3)), zorder=2)
            r = [rows[str(l)] for l in layers]
            band = np.array([x["stability"]["ami_range"][t] for x in r])
            iv = np.array([x["ami_word_resampled_95"][t] for x in r])
            y = np.array([x["comparison"][t] for x in r])
            ax.fill_between(layers, band[:, 0], band[:, 1], color=COLOURS[e], alpha=0.18,
                            lw=0, zorder=2)
            ax.vlines(layers, iv[:, 0], iv[:, 1], color=INK, lw=1.2, zorder=3)
            ax.plot(layers, y, color=COLOURS[e], lw=2, marker="o", ms=5,
                    markeredgecolor=SURFACE, markeredgewidth=1.5, zorder=4)
            ax.set_title(f"{NAMES[e]}: {title}", color=INK, fontsize=10.5, loc="left")
            ax.grid(axis="y", color=GRID, lw=0.6)
            ax.set_axisbelow(True)
            ax.set_xticks(layers[::2])
            ax.tick_params(labelsize=8.5, colors=INK_2)
        axes[row, 0].set_ylabel(f"AMI with {title}", color=INK_2, fontsize=9)
    for ax in axes[1]:
        ax.set_xlabel("layer", color=INK_2, fontsize=9)
    handles = [plt.Line2D([], [], color=INK_2, lw=2, marker="o", ms=5, label="seeded partition"),
               plt.Rectangle((0, 0), 1, 1, color=INK_2, alpha=0.18, label="range over seeds 1–20"),
               plt.Line2D([], [], color=INK, lw=1.2, label="95% interval, words resampled"),
               plt.Line2D([], [], color=MFCC, lw=1.5, ls=(0, (4, 3)), label="MFCC"),
               plt.Rectangle((0, 0), 1, 1, color=MFCC, alpha=0.12,
                             label="MFCC's interval, words resampled")]
    fig.legend(handles=handles, loc="upper left", ncol=5, frameon=False, labelcolor=INK_2,
               fontsize=9, bbox_to_anchor=(0.005, 0.975))
    fig.suptitle("/t/–/d/ and speaker by layer: how far the AMI moves with the words and "
                 "with the seed", color=INK, fontsize=13, x=0.01, ha="left", y=1.0)
    fig.text(0.01, -0.005, CAPTION + "\nWord interval: over the fixed seeded partition, words "
             "(type_key) drawn with replacement, all of a word's tokens kept; 1,000 draws, "
             "2.5–97.5 percentiles.\nIt shows scale only and no comparison is called by it. "
             "Resampling repeats tokens, and each copy keeps its speaker and its community, "
             "which raises the speaker AMI.\nFor speaker, the seeded value sits below the "
             "interval at 30 of 52 layers, so read that interval's width, not its position. "
             "For /t/–/d/ it contains the seeded value at all 52.",
             color=INK_2, fontsize=8.5, va="top")
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    path = out / "layer-sweep-intervals.png"
    fig.savefig(path, dpi=200, bbox_inches="tight", facecolor=SURFACE)
    plt.close(fig)
    return path


def main() -> None:
    out = Path(sys.argv[1])
    out.mkdir(parents=True, exist_ok=True)
    paths = run1_figures(out) if RUN1.exists() else []
    if SWEEP.exists():
        s = json.loads(SWEEP.read_text())
        paths += [sweep_figure(s, out), intervals_figure(s, out)]
    print("wrote " + ", ".join(str(p) for p in paths))


if __name__ == "__main__":
    main()
