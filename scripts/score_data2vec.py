#!/usr/bin/env python3
"""data2vec on the span grid's pooled design, scored: exploratory, nothing called.

HOW TO RUN (in .venv-app, after `run_probes.py span-grid`, `span-grid-conv` and
`span-grid-data2vec`)
    .venv-app/bin/python scripts/score_data2vec.py

WHY IT IS EXPLORATORY
    The scope-check brief (Obsidian, Challenges/challenge-6, 2026-12-02) asked
    for the minimum data2vec run, the pooled span grid with normalized and raw
    input, as exploratory: no §8 registration, so no comparison here is called.
    Every gap is reported with its paired word-type bootstrap 95% interval
    (one direction is enough: with the best layer re-picked on both sides,
    b - a is exactly -(a - b) in every resample).

    data2vec shares the LibriSpeech encoders' data, 20 ms frames and conv
    geometry, and WavJEPA's EMA teacher and top-8 layer-averaged latent
    targets. It differs from WavJEPA in data and also in frame rate, the
    absence of a separate predictor, and its masking, so where it lands does
    not isolate data from objective (the brief's Outcome, Check 1).

WHAT IT REPORTS
    D-WJ    each span, data2vec - WavJEPA
    D-MFCC  each span, data2vec - MFCC
    D-LS    each span, data2vec - wav2vec2, - HuBERT, - WavLM
    C6      data2vec's best layer per span with its interval, and the raw
            variant's; the other encoders' for comparison
    RAW     each span, data2vec_raw - data2vec

THE EXPLORATORY READING, fixed in this file before any data2vec score was read
    Per span, from the normalized data2vec's best layer:
      "with the LibriSpeech three"  data2vec - WavJEPA's interval lies above 0,
                                    and its score is nearer the nearest
                                    LibriSpeech encoder's than WavJEPA's
      "with WavJEPA"                each data2vec - LibriSpeech interval lies
                                    below 0, and its score is nearer WavJEPA's
                                    than the nearest LibriSpeech encoder's
      "between"                     anything else
    A description of where it lands, not a test: no threshold, no correction.

TRIPWIRES, before anything new is read
    WavJEPA, wav2vec2-base and MFCC re-scored must equal the committed
    span-grid-results-20261029.csv, and HuBERT, WavLM and the raw variants
    conv-encoders-results-20261124.csv, value for value at six decimals.

WHAT IT WRITES
    results/span-grid/  aggregates only, nothing Buckeye-derived:
        data2vec-results-<date>.csv      representation x span x layer
        data2vec-cells-<date>.csv        each cell at each block's best layer
        data2vec-comparisons-<date>.csv  every gap, and C6
        data2vec-summary-<date>.txt      read first
        run-manifest-data2vec.json
    /data/embeddings/span-run-20261029/grid/predictions-data2vec.parquet, per site.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import run_probes as rp  # noqa: E402
import score_span_grid as sg  # noqa: E402
from capstone import seeds  # noqa: E402

DATE = "20261202"
OLD = rp.SPAN_REPRESENTATIONS                        # wavjepa, wav2vec2, mfcc
CONV = rp.CONV_REPRESENTATIONS                       # hubert, wavlm, *_raw
NEW = rp.DATA2VEC_REPRESENTATIONS                    # data2vec, data2vec_raw
LS = ("wav2vec2", "hubert", "wavlm")
BLOCKS = ([(rep, span) for rep in (*OLD, *CONV, *NEW) for span in rp.SPANS]
          + sg.BASELINES)
SPLIT_SCHEME = sg.SPLIT_SCHEME


def check_committed(rows, reps, csv_name, n_expected):
    """Re-scored rows of `reps` must equal the committed CSV at six decimals."""
    import pandas as pd

    old = pd.read_csv(sg.OUT / csv_name, dtype=str)
    old = old[old.representation.isin(reps)].astype({"layer": int})
    new = pd.DataFrame([r for r in rows if r["representation"] in reps])
    new = new.astype({"layer": int})
    cols = [c for c in old.columns if c not in ("representation", "span", "layer")]
    merged = old.merge(new, on=["representation", "span", "layer"], suffixes=("_old", ""))
    if len(merged) != len(old) or len(old) != n_expected:
        raise SystemExit(f"{csv_name}: re-scored {len(merged)} of {len(old)} rows, "
                         f"expected {n_expected}")
    bad = [c for c in cols
           if (merged[c].map(lambda v: f"{v:.6f}" if isinstance(v, float) else str(v))
               != merged[f"{c}_old"]).any()]
    if bad:
        raise SystemExit(f"re-scoring {csv_name}'s blocks moved {bad}; nothing new is read")
    return len(merged)


def reading(ba, gaps):
    """The docstring's exploratory reading for one span."""
    d2v, wj = ba["data2vec"], ba["wavjepa"]
    nearest_ls = min(LS, key=lambda e: abs(d2v - ba[e]))
    near_ls = abs(d2v - ba[nearest_ls]) < abs(d2v - wj)
    if gaps["D-WJ"][1] > 0 and near_ls:
        return "with the LibriSpeech three", nearest_ls
    if all(gaps["D-LS", e][2] < 0 for e in LS) and not near_ls:
        return "with WavJEPA", nearest_ls
    return "between", nearest_ls


def main() -> int:
    import pandas as pd

    from capstone.predictions import build_manifest, write_prediction_columns

    sg.check_against_criterion_1()
    d = rp.SpanData()
    rp.check_conv_features(d)
    d2v_manifest = rp.check_conv_features(d, rp.DATA2VEC_SPANS_DIR, NEW,
                                          rp.DATA2VEC_REVISIONS)
    manifest = build_manifest(
        rp.INVENTORY, split_scheme=SPLIT_SCHEME, seeds=seeds.REGISTERED,
        n_sites_scored=int(d.in_grid.sum()), synthetic=False,
        encoders=tuple(f"{r}_{s}" for r, s in BLOCKS), run_id=f"data2vec-{DATE}")
    ctx = sg.setup(d)
    W, tix, y = ctx["W"], ctx["tix"], ctx["y"]

    rows, cell_rows, summary, correct, pred_cols = [], [], {}, {}, []
    for rep, span in BLOCKS:
        r, c, s, cor, col = sg.score_block(ctx, rep, span)
        rows += r
        cell_rows += c
        summary[rep, span] = s
        correct[rep, span] = cor
        if rep in NEW:
            pred_cols.append(col)
    n_old = check_committed(rows, OLD, f"span-grid-results-{rp.SPAN_DATE}.csv",
                            (13 + 13 + 1) * len(rp.SPANS))
    n_conv = check_committed(rows, CONV, "conv-encoders-results-20261124.csv",
                             13 * len(CONV) * len(rp.SPANS))
    print(f"tripwires: {n_old} 10-29 rows and {n_conv} 11-24 rows identical", flush=True)

    comps = []
    gaps = {}

    def compare(cid, a, b, per):
        gap, lo, hi = sg.paired_best_gap(W, tix, y, correct[a], correct[b])
        comps.append({"comparison": cid, "per": per, "a": "_".join(a), "b": "_".join(b),
                      "gap": gap, "ci_lo": lo, "ci_hi": hi, "call": "reported"})
        return gap, lo, hi

    readings = {}
    for span in rp.SPANS:
        g = {"D-WJ": compare("D-WJ", ("data2vec", span), ("wavjepa", span), span),
             "D-MFCC": compare("D-MFCC", ("data2vec", span), ("mfcc", span), span)}
        for e in LS:
            g["D-LS", e] = compare("D-LS", ("data2vec", span), (e, span), span)
        gaps[span] = g
        ba = {rep: summary[rep, span]["ba"] for rep in ("data2vec", "wavjepa", *LS)}
        readings[span] = reading(ba, g)
    for span in rp.SPANS:
        compare("RAW", ("data2vec_raw", span), ("data2vec", span), span)
    for rep in NEW:
        for span in rp.SPANS:
            s = summary[rep, span]
            comps.append({"comparison": "C6" if rep == "data2vec" else "C6-raw",
                          "per": rep, "a": f"{rep}_{span}", "b": "",
                          "gap": float(s["best_layer"]), "ci_lo": s["best_lo"],
                          "ci_hi": s["best_hi"], "call": "best layer; no threshold"})

    # ---------------------------------------------------------- write
    sg.OUT.mkdir(parents=True, exist_ok=True)
    pd.DataFrame([r for r in rows if r["representation"] in NEW]).to_csv(
        sg.OUT / f"data2vec-results-{DATE}.csv", index=False, float_format="%.6f")
    pd.DataFrame([r for r in cell_rows if r["representation"] in NEW]).to_csv(
        sg.OUT / f"data2vec-cells-{DATE}.csv", index=False, float_format="%.6f")
    pd.DataFrame(comps).to_csv(sg.OUT / f"data2vec-comparisons-{DATE}.csv", index=False,
                               float_format="%.6f")
    write_prediction_columns(pred_cols, d.inv.site_id.to_numpy(), d.in_grid, d.is_d,
                             rp.GRID_DIR / "predictions-data2vec.parquet", synthetic=False)
    manifest.write(sg.OUT / "run-manifest-data2vec.json")

    nc = sum(summary[b]["nonconverged"] + summary[b]["nonconverged_control"]
             for b in summary if b[0] in NEW)
    fits = sum(summary[b]["fits"] for b in summary if b[0] in NEW)
    lines = [
        "Span grid, pooled design — data2vec audio base, normalized and raw "
        "(EXPLORATORY: not registered, nothing called)",
        f"Run {DATE}. `joint`, out-of-fold over 25 cells, {len(ctx['g']):,} sites "
        f"({int(y.sum()):,} /d/), the grid's sites, folds and probes. Chance is 0.50.",
        "",
        f"code commit       {manifest.code_commit}",
        f"features          {rp.DATA2VEC_SPANS_DIR} (extracted at "
        f"{d2v_manifest['code_commit']}); revisions {d2v_manifest['checkpoint_revisions']}",
        "seeds             " + ", ".join(f"{k} {v}" for k, v in seeds.REGISTERED.items()),
        f"new fits          {fits:,}, {nc} did not converge (none refit)",
        f"tripwires         {n_old} rows equal span-grid-results-{rp.SPAN_DATE}.csv; "
        f"{n_conv} rows equal conv-encoders-results-20261124.csv",
        "",
        "Per span x representation, at the best layer (95% word-type bootstrap interval)",
        "-------------------------------------------------------------------------------",
        f"{'block':<20}{'best':>5}  {'bal. acc.':>9}  {'95% CI':>17}  {'best-layer CI':>13}  "
        f"{'ctrl p':>6}  {'lemma':>6}  {'unclip':>6}  cells min/med/max",
    ]
    for span in rp.SPANS:
        for rep in ("data2vec", "data2vec_raw", "wavjepa", *LS, "mfcc"):
            s = summary[rep, span]
            lines.append(
                f"{rep + '_' + span:<20}{s['best_layer']:>5}  {s['ba']:>9.4f}  "
                f"[{s['lo']:.4f}, {s['hi']:.4f}]  "
                f"{'[%.0f, %.0f]' % (s['best_lo'], s['best_hi']):>13}  "
                f"{s['control_p']:>6.4f}  {s['lemma_ba']:>6.4f}  {s['unclipped_ba']:>6.4f}  "
                + "/".join(f"{c:.3f}" for c in s["cells"]))
        lines.append("")
    heads = {"D-WJ": "Reported, not called: data2vec against WavJEPA, MFCC and the "
                     "LibriSpeech three (paired 95% interval)",
             "RAW": "Reported, not called: raw input minus normalized"}
    seen = set()
    for c in comps:
        if c["comparison"].startswith("C6"):
            continue
        h = "D-WJ" if c["comparison"].startswith("D-") else c["comparison"]
        if h in heads and h not in seen:
            seen.add(h)
            lines += ["", heads[h], "-" * len(heads[h])]
        lines.append(f"{c['comparison']:<7} {c['a']:<18} - {c['b']:<14} {c['gap']:+.4f}  "
                     f"[{c['ci_lo']:+.4f}, {c['ci_hi']:+.4f}]")
    lines += ["", "C6, best layer (2.5-97.5 percentile of its index over the resamples)"]
    for rep in ("data2vec", "data2vec_raw", "wavjepa", *LS):
        for span in rp.SPANS:
            s = summary[rep, span]
            lines.append(f"    {rep + '_' + span:<18} layer {s['best_layer']:>2}  "
                         f"[{s['best_lo']:.0f}, {s['best_hi']:.0f}]")
    lines += ["", "Exploratory reading (rule fixed in this script's docstring before any "
              "data2vec score was read)"]
    for span in rp.SPANS:
        where, nearest = readings[span]
        lines.append(f"    {span:<4} {where}  (nearest LibriSpeech encoder: {nearest})")
    lines += ["", "Nothing here is called: data2vec is not registered (exploratory, "
              "2026-12-02)."]
    text = "\n".join(lines) + "\n"
    (sg.OUT / f"data2vec-summary-{DATE}.txt").write_text(text)
    print(text)
    print(f"wrote {sg.OUT}/data2vec-*-{DATE}.* and "
          f"{rp.GRID_DIR / 'predictions-data2vec.parquet'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
