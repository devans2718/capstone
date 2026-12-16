#!/usr/bin/env python3
"""Three checks scored together: independent layers, an excerpt MFCC, and
intervals over speakers as well as word types. Exploratory, not registered.

HOW TO RUN (in .venv-app, after fit_inner_layers.py's mfcc and inner stages)
    .venv-app/bin/python scripts/score_final_checks.py --smoke   # random predictions
    .venv-app/bin/python scripts/score_final_checks.py

    Fits nothing. --smoke replaces every prediction with a coin flip, checks the
    committed intervals, runs every comparison and writes to a temporary
    directory, so a bug shows up before a score does.

THE THREE CHANGES
    Layers     fit_inner_layers.py: each test cell's layer comes from its
               training speakers and word types ("inner"). The span grid's own
               choice, the best layer re-selected per resample, is beside it
               ("best"). Only cropped blocks have "best" alone.
    Baseline   extract_mfcc_excerpt.py: the whole excerpt in 11 time bins. The
               encoders are read against whichever of its two variants scores
               higher, which favours the baseline.
    Intervals  10,000 resamples. A site's weight is its speaker's draw times its
               word type's draw ("crossed"); "type" is the registered bootstrap
               and "speaker" draws speakers alone. The crossed one is read.
               The inner layers are held fixed across resamples.

HOW A LEAD IS READ, fixed before any score was seen
    holds          gap >= 0.05 and lower bound > 0
    smaller        gap < 0.05 and lower bound > 0
    not resolved   the interval includes 0
    reversed       upper bound < 0

    The headline is wav2vec 2.0, HuBERT and WavLM on the four spans against the
    excerpt MFCC, inner layers, crossed interval:
      all 12 hold             the lead survives a baseline with the same audio
      all 12 above zero       a smaller lead, with its range
      some above zero         named one by one; no general lead is claimed
      none above zero         no lead shown over an MFCC given the same audio,
                              which is not the same as showing they are equal
      any reversed            said so
    If the excerpt MFCC scores below a span MFCC it is not the stronger baseline
    there; both are kept. If its control task fails (p < 0.05) nothing else is
    read and the script stops.

    The transfer probe is re-scored at the inner layers beside its registered
    result, and does not replace it.

WHAT IT WRITES, results/span-grid/, aggregates only
    final-checks-scores-<date>.csv, final-checks-comparisons-<date>.csv,
    final-checks-layers-<date>.csv, final-checks-summary-<date>.txt,
    run-manifest-final-checks.json
"""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import fit_inner_layers as fi  # noqa: E402
import run_probes as rp  # noqa: E402
import score_span_grid as sg  # noqa: E402
import score_transfer as st  # noqa: E402
from capstone import seeds  # noqa: E402

DATE = "20261215"
SPEAKER_BOOTSTRAP = 20261215
KINDS = ("type", "speaker", "crossed")
HEADLINE = ("wav2vec2", "hubert", "wavlm")
ENCODERS = (*HEADLINE, "wavjepa", "data2vec")
SPANS = rp.SPANS
TRANSFER = {v: k for k, v in rp.TRANSFER_SPANS.items()}      # flap span -> stop span
COMMITTED = ("span-grid-results-20261029.csv", "conv-encoders-results-20261124.csv",
             "data2vec-results-20261202.csv", "context-results-20261124.csv",
             "masked-results-20261126.csv", "cropped-results-20261126.csv")


class Boot:
    """Balanced accuracy of rows of `correct` in each resample, for each kind."""

    def __init__(self, y, tix, n_types, spk):
        import numpy as np
        import scipy.sparse as sp

        from capstone.probes.scoring import resample_weights

        self.y, self.n_types, self.n_spk = y, n_types, int(spk.max()) + 1
        T = resample_weights(n_types, seeds.BOOTSTRAP).astype(np.float64)
        S = resample_weights(self.n_spk, SPEAKER_BOOTSTRAP).astype(np.float64)
        self.pair, self.pair_of = np.unique(spk * n_types + tix, return_inverse=True)
        s, t = self.pair // n_types, self.pair % n_types
        self.W = {"type": T[:, t], "speaker": S[:, s]}
        self.W["crossed"] = self.W["type"] * self.W["speaker"]

    def __call__(self, correct):
        import numpy as np

        correct = np.atleast_2d(correct)
        n = len(self.pair)

        def count(mask):
            return np.stack([np.bincount(self.pair_of, weights=m, minlength=n) for m in mask])

        c_d, c_t = count(correct & self.y), count(correct & ~self.y)
        n_d, n_t = count(self.y[None])[0], count(~self.y[None])[0]
        return {k: 0.5 * ((W @ c_d.T) / (W @ n_d)[:, None] + (W @ c_t.T) / (W @ n_t)[:, None])
                for k, W in self.W.items()}


def reading(gap, lo, hi):
    if hi < 0:
        return "reversed"
    if lo <= 0:
        return "not resolved"
    return "holds" if gap >= 0.05 else "smaller"


def headline(readings):
    up = sum(r in ("holds", "smaller") for r in readings)
    tail = "; some reversed" if "reversed" in readings else ""
    if all(r == "holds" for r in readings):
        return "the lead survives a baseline with the same audio"
    if up == len(readings):
        return "a smaller lead"
    if up:
        return "mixed: no general lead" + tail
    return "no lead shown over an MFCC given the same audio" + tail


def main() -> int:
    import numpy as np
    import pandas as pd

    from capstone.predictions import build_manifest
    from capstone.probes import criteria as C
    from capstone.probes.controls import null_mappings
    from capstone.probes.scoring import balanced_accuracy_from_correct as ba_of
    from capstone.probes.scoring import interval

    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--smoke", action="store_true")
    smoke = ap.parse_args().smoke
    rng = np.random.default_rng(0)

    d = rp.SpanData()
    manifest = build_manifest(
        rp.INVENTORY, split_scheme=sg.SPLIT_SCHEME + " Layers: inner validation over each "
        "test cell's 16 training cells.",
        seeds={**seeds.REGISTERED, "speaker_bootstrap": SPEAKER_BOOTSTRAP},
        n_sites_scored=int(d.in_grid.sum()), synthetic=False,
        encoders=(*ENCODERS, "mfcc", "mfccexcerpt"), run_id=f"final-checks-{DATE}")
    g = np.flatnonzero(d.in_grid)
    y, tix = d.is_d[g], d.type_idx[g]
    a, b = fi.axes(d)
    a, b = a[g], b[g]
    boot_of = Boot(y, tix, len(d.types), d.speaker_code[g])

    def outer(path):
        z = np.load(path)
        if (z["fold"][g] != fi.N * a + b).any() or np.isnan(z["real"][:, g]).any():
            raise SystemExit(f"{path.name}: not scored on the grid's sites and folds")
        return z["real"][:, g] > 0.5

    def grid_path(rep, span):
        return rp.GRID_DIR / rp.block_name("probe", rep, span, "joint", False)

    # ------------------------------------------------ the committed intervals
    old = pd.concat([pd.read_csv(sg.OUT / f) for f in COMMITTED])
    real_correct, n_checked = {}, 0

    def correct_of(rep, span):
        """Every layer's correctness, and the check that this script's word-type
        interval is the committed one."""
        nonlocal n_checked
        if (rep, span) not in real_correct:
            cor = outer(grid_path(rep, span)) == y
            rows = old[(old.representation == rep) & (old.span == span)].sort_values("layer")
            if len(rows) != len(cor):
                raise SystemExit(f"{rep}_{span}: {len(rows)} committed layers, {len(cor)} here")
            boot = boot_of(cor)
            lo, hi = interval(boot["type"])
            for name, got in (("balanced_acc", [ba_of(y, c) for c in cor]),
                              ("ci_lo", lo), ("ci_hi", hi)):
                if np.abs(np.asarray(got) - rows[name].to_numpy()).max() > 1.01e-6:
                    raise SystemExit(f"{rep}_{span}: {name} is not the committed one")
            n_checked += len(cor)
            if smoke:
                cor = rng.random(cor.shape) < 0.5
                boot = boot_of(cor)
            real_correct[rep, span] = (cor, boot)
        return real_correct[rep, span]

    # ------------------------------------------------ what gets compared
    # name -> (point, {kind: (B,)}); layer choice is already applied.
    score, layer_rows, chosen = {}, [], {}

    def add_best(name, cor, boot):
        score[name, "best"] = (max(ba_of(y, c) for c in cor),
                               {k: v.max(axis=1) for k, v in boot.items()})

    def add_fixed(name, sel, row):
        score[name, sel] = (ba_of(y, row), {k: v[:, 0] for k, v in boot_of(row).items()})

    def choose(rep, span):
        """The inner layer of each test cell, and the layer each site is scored at."""
        pred = np.load(fi.RUN / f"inner_{rep}_{span}.npz")["pred"][:, g]
        if smoke:
            pred = np.where(pred >= 0, rng.integers(0, 2, pred.shape, dtype=np.int8), -1)
        at = np.full(len(g), -1)
        for i in range(fi.N):
            for j in range(fi.N):
                m = (a != i) & (b != j)
                p = pred[:, m, i, j]
                if (p < 0).any():
                    raise SystemExit(f"{rep}_{span}: an inner prediction is missing")
                inner = np.array([ba_of(y[m], q == y[m]) for q in p])
                L = int(inner.argmax())
                at[(a == i) & (b == j)] = L
                layer_rows.append({"representation": rep, "span": span, "speaker_fold": i,
                                   "type_fold": j, "layer": L, "inner_balanced_acc": inner[L]})
        chosen[rep, span] = at
        return at

    sites = np.arange(len(g))

    # The excerpt MFCC first: its control decides whether anything else is read.
    nulls = null_mappings(len(d.types), d.share, seeds.CONTROL_NULL)
    control = {}
    for v in fi.EXCERPT_VARIANTS:
        path = fi.RUN / rp.block_name("probe", "mfccexcerpt", v, "joint", False)
        cor = outer(path) == y
        ctrl = np.load(path)["control"][:, g] > 0.5
        if smoke:
            cor, ctrl = rng.random(cor.shape) < 0.5, rng.random(ctrl.shape) < 0.5
        control[v] = C.criterion_2(ctrl, tix, d.control_mapping, nulls)[1]["p_value"]
        add_fixed(f"mfccexcerpt_{v}", "only", cor[0])
    used = max(fi.EXCERPT_VARIANTS, key=lambda v: score[f"mfccexcerpt_{v}", "only"][0])
    if control[used] < 0.05 and not smoke:
        raise SystemExit(f"the excerpt MFCC's control task fails (p = {control[used]:.4f}); "
                         "nothing else is read")

    for span in (*SPANS, "ctx"):
        add_fixed(f"mfcc_{span}", "only", correct_of("mfcc", span)[0][0])
    for span in rp.MFCC_DURATION_SPANS:
        add_fixed(f"mfcc_duration_{span}", "only", correct_of("mfcc_duration", span)[0][0])
        add_fixed(f"mfcc_duration_crop_{span}", "only",
                  correct_of("mfcc_duration", f"crop_{span}")[0][0])
    for span in SPANS:
        add_fixed(f"mfcc_crop_{span}", "only", correct_of("mfcc", f"crop_{span}")[0][0])
    for rep, span in fi.BLOCKS:
        cor, boot = correct_of(rep, span)
        add_best(f"{rep}_{span}", cor, boot)
        add_fixed(f"{rep}_{span}", "inner", cor[choose(rep, span), sites])
    for rep in fi.MAIN:
        for span in SPANS:
            add_best(f"{rep}_crop_{span}", *correct_of(rep, f"crop_{span}"))

    # The transfer probe, at the registered layers and at the inner ones.
    layers = st.fixed_layers()
    for rep in fi.MAIN:
        for span in SPANS:
            cor = outer(rp.TRANSFER_RUN_DIR
                        / rp.transfer_block_name(rep, TRANSFER[span], "040")) == y
            if smoke:
                cor = rng.random(cor.shape) < 0.5
            add_fixed(f"{rep}_transfer_{span}", "registered", cor[layers[rep, span]])
            add_fixed(f"{rep}_transfer_{span}", "inner", cor[chosen[rep, span], sites])

    # ------------------------------------------------ the comparisons
    comps = []

    def compare(group, x, z=None):
        """x - z (or x - 0.5), x and z being (name, selection)."""
        p, bx = score[x]
        q, bz = score[z] if z else (0.5, {k: 0.5 for k in KINDS})
        row = {"group": group, "a": x[0], "a_layer": x[1], "b": z[0] if z else "0.5",
               "b_layer": z[1] if z else "", "gap": p - q}
        for k in KINDS:
            lo, hi = interval((bx[k] - bz[k])[:, None])
            row |= {f"{k}_lo": float(lo[0]), f"{k}_hi": float(hi[0])}
        row["reading"] = reading(p - q, row["crossed_lo"], row["crossed_hi"])
        row["reading_type_only"] = reading(p - q, row["type_lo"], row["type_hi"])
        comps.append(row)
        return row

    for sel in ("inner", "best"):
        for rep in ENCODERS:
            for span in SPANS:
                x = (f"{rep}_{span}", sel)
                for v in fi.EXCERPT_VARIANTS:
                    compare(f"excerpt-{v}", x, (f"mfccexcerpt_{v}", "only"))
                compare("span-mfcc", x, (f"mfcc_{span}", "only"))
                if span in rp.MFCC_DURATION_SPANS:
                    compare("span-mfcc-duration", x, (f"mfcc_duration_{span}", "only"))
                if rep != "wavjepa":
                    compare("wavjepa", x, (f"wavjepa_{span}", sel))
        for rep in fi.MAIN:
            for span in ("ctx", "mask_ctx"):
                compare(f"{span}-chance", (f"{rep}_{span}", sel))
    compare("ctx-chance", ("mfcc_ctx", "only"))
    for v in fi.EXCERPT_VARIANTS:
        compare("excerpt-chance", (f"mfccexcerpt_{v}", "only"))
        for span in SPANS:
            compare("excerpt-span-mfcc", (f"mfccexcerpt_{v}", "only"), (f"mfcc_{span}", "only"))
    for sel in ("registered", "inner"):
        for rep in fi.MAIN:
            for span in SPANS:
                compare("transfer-chance", (f"{rep}_transfer_{span}", sel))
    for rep in fi.MAIN:
        for span in SPANS:
            x = (f"{rep}_crop_{span}", "best")
            compare("pooled-cropped", (f"{rep}_{span}", "best"), x)
            compare("cropped-mfcc", x, (f"mfcc_crop_{span}", "only"))
            if span in rp.MFCC_DURATION_SPANS:
                compare("cropped-mfcc-duration", x, (f"mfcc_duration_crop_{span}", "only"))

    # Committed gaps, as a check on the paired arithmetic.
    n_gaps = 0
    if not smoke:
        c5 = pd.concat([pd.read_csv(sg.OUT / f) for f in (
            "span-grid-comparisons-20261029.csv", "cropped-comparisons-20261126.csv")])
        c5 = {(r.a, r.b): (r.gap, r.ci_lo, r.ci_hi) for r in c5.itertuples()}
        for r in comps:
            if r["a_layer"] == "best" and (r["a"], r["b"]) in c5:
                got = (r["gap"], r["type_lo"], r["type_hi"])
                if max(abs(p - q) for p, q in zip(got, c5[r["a"], r["b"]])) > 1.01e-6:
                    raise SystemExit(f"{r['a']} - {r['b']}: not the committed gap")
                n_gaps += 1
        print(f"{n_gaps} committed gaps reproduced")
    print(f"{n_checked} committed layer scores and word-type intervals reproduced")

    # ------------------------------------------------ write
    out_dir = Path(tempfile.mkdtemp()) if smoke else sg.OUT
    score_rows = []
    for (name, sel), (p, bs) in score.items():
        row = {"name": name, "layer_choice": sel, "n": len(g), "n_d": int(y.sum()),
               "balanced_acc": p}
        for k in KINDS:
            lo, hi = interval(bs[k][:, None])
            row |= {f"{k}_lo": float(lo[0]), f"{k}_hi": float(hi[0])}
        score_rows.append(row)
    for rows, name in ((score_rows, "scores"), (comps, "comparisons"), (layer_rows, "layers")):
        pd.DataFrame(rows).to_csv(out_dir / f"final-checks-{name}-{DATE}.csv", index=False,
                                  float_format="%.6f")
    manifest.write(out_dir / "run-manifest-final-checks.json")

    S = {(r["name"], r["layer_choice"]): r for r in score_rows}
    G = {(r["group"], r["a"], r["a_layer"], r["b"]): r for r in comps}
    head = [G[f"excerpt-{used}", f"{rep}_{span}", "inner", f"mfccexcerpt_{used}"]
            for rep in HEADLINE for span in SPANS]
    fits = {n: json.loads((fi.RUN / f"fit-{n}.json").read_text())["code_commit"]
            for n in ("mfcc", "inner")}
    nonconv = sum(int((~np.load(fi.RUN / f"inner_{r}_{s}.npz")["converged"]).sum())
                  for r, s in fi.BLOCKS)

    def ci(r, k="crossed"):
        return f"[{r[f'{k}_lo']:+.4f}, {r[f'{k}_hi']:+.4f}]"

    lines = [
        "Final checks: inner-chosen layers, an excerpt MFCC, speaker and word-type intervals",
        f"Run {DATE}. Exploratory, not registered. {len(g):,} sites ({int(y.sum()):,} /d/), "
        f"{boot_of.n_spk} speakers. Chance is 0.50.",
        "",
        f"code commit       {manifest.code_commit}",
        f"fits at           excerpt MFCC {fits['mfcc']}; inner {fits['inner']}",
        "seeds             " + ", ".join(f"{k} {v}" for k, v in manifest.seeds.items()),
        f"inner fits        {1300 * len(fi.BLOCKS):,}, {nonconv} did not converge (none refit)",
        f"tripwire          {n_checked} layer scores and intervals, {n_gaps} gaps, as committed",
        "",
        "HEADLINE: " + headline([r["reading"] for r in head]),
        f"    three LibriSpeech encoders x four spans - excerpt MFCC ({used}), inner layers, "
        "crossed interval",
        "    " + ", ".join(f"{k} {v}" for k, v in Counter(r["reading"] for r in head).items()),
        "",
        "Excerpt MFCC (crossed interval)",
    ]
    for v in fi.EXCERPT_VARIANTS:
        r = S[f"mfccexcerpt_{v}", "only"]
        lines.append(f"    {v:<7} {r['balanced_acc']:.4f}  [{r['crossed_lo']:.4f}, "
                     f"{r['crossed_hi']:.4f}]  control p = {control[v]:.4f}"
                     + ("   <- used" if v == used else ""))
    lines += ["", "Scores: inner layers with the crossed interval, then best layer with the "
              "word-type interval",
              f"    {'block':<22}{'inner':>7}  {'crossed':>16}  {'best':>7}  {'word-type':>16}  "
              "inner layers (cells)"]
    for rep, span in fi.BLOCKS:
        i, z = S[f"{rep}_{span}", "inner"], S[f"{rep}_{span}", "best"]
        n_at = Counter(r["layer"] for r in layer_rows
                       if (r["representation"], r["span"]) == (rep, span))
        lines.append(f"    {rep + '_' + span:<22}{i['balanced_acc']:>7.4f}  "
                     f"[{i['crossed_lo']:.4f}, {i['crossed_hi']:.4f}]  {z['balanced_acc']:>7.4f}  "
                     f"[{z['type_lo']:.4f}, {z['type_hi']:.4f}]  "
                     + " ".join(f"{L}({n})" for L, n in sorted(n_at.items())))
    for name in [f"mfcc_{s}" for s in (*SPANS, "ctx")] \
            + [f"mfcc_duration_{s}" for s in rp.MFCC_DURATION_SPANS]:
        r = S[name, "only"]
        lines.append(f"    {name:<22}{r['balanced_acc']:>7.4f}  [{r['crossed_lo']:.4f}, "
                     f"{r['crossed_hi']:.4f}]")
    lines += ["", "Gaps: crossed interval and reading; the word-type interval and its reading"]
    for group in dict.fromkeys(r["group"] for r in comps):
        lines += ["", group]
        for r in (r for r in comps if r["group"] == group):
            lines.append(f"    {r['a']:<22}{r['a_layer']:<11}- {r['b']:<24}{r['gap']:+.4f}  "
                         f"{ci(r)}  {r['reading']:<13} {ci(r, 'type')}  {r['reading_type_only']}")
    text = "\n".join(lines) + "\n"
    (out_dir / f"final-checks-summary-{DATE}.txt").write_text(text)
    print(f"smoke: {len(score)} scores, {len(comps)} comparisons -> {out_dir}" if smoke else text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
