#!/usr/bin/env python3
"""How well do the flap's neighbouring words alone predict its label? Exploratory.

HOW TO RUN (in .venv-app; CPU only, a few minutes)
    .venv-app/bin/python scripts/measure_neighbour_lookup.py

WHY THIS EXISTS (the paper's "Leaks and Shortcuts", 2026-12-06)
    The joint split holds out each flap's own word type and speaker, but not the
    words around it. The cropped and flap-masked designs put the span grid's
    signal in the context, within 200 ms of the flap, which is where a cue from
    a neighbouring word would sit: a word that tends to follow /t/-final words
    can occur in training and test alike. The transfer probe weighs against
    such a cue but does not rule it out. This measures how much of the label
    the neighbouring words carry on their own, with no audio, scored the way
    the probes are.

WHY IT IS EXPLORATORY
    No §8 registration (Daniel, 2026-12-02: from here on we report what we see).
    Nothing is called. The reading below is a description, fixed in this file
    before any neighbour score was read.

WHAT IT REPORTS (the span grid's 10,334 sites; the inventory's prev_word and
next_word columns, lowercased; an empty neighbour, a pause, is its own key)
    1. In-sample lookup accuracy, the method of the paper's 99.5% word lookup
       (scripts/analyze_flap_lexical_structure.py: each key's majority label,
       plain accuracy, no split), for the following word, the preceding word,
       both, and the flap's own word; beside always answering /t/.
    2. Out of fold under the joint split, the span grid's 25 cells:
         probe   the registered probe (capstone.probes.linear: standardized,
                 L2 logistic regression, C = 1, class weights balanced) on
                 one-hot neighbour features
         lookup  the pilot's word lookup (capstone.probes.controls.lookup_predict:
                 majority label per key, unseen keys get the training majority)
       Balanced accuracy with the span grid's word-type bootstrap 95% interval
       (10,000 resamples, the registered seed), for the following word, the
       preceding word and both. By position too (word-final flaps and the rest),
       point estimates only.

TRIPWIRES
    sg.setup's counts (10,334 sites, 2,513 /d/, 983 type keys) must hold.
    The flap's own word, one-hot through the same probe under the joint split,
    must score near chance (its interval must include 0.5): the split holds its
    types out, and if that score were high, something here would be leaking.
    The in-sample own-word accuracy must be within 0.002 of the paper's 0.995
    (it is computed on the grid's 10,334 sites, not the inventory's 10,392).

THE EXPLORATORY READING, fixed before any neighbour score was read
    For the probe on both neighbours, out of fold:
      "weak"         the interval's upper bound is at most 0.55
      "comparable"   the interval reaches 0.61, the low end of the LibriSpeech
                     encoders' best-layer scores on the span grid
      "between"      anything else
    A description, not a test: no threshold is registered, nothing is called.

WHAT IT WRITES
    results/span-grid/  aggregates only, no word forms:
        neighbour-lookup-<date>.csv       every score, with its interval
        neighbour-lookup-summary-<date>.txt   read first
        run-manifest-neighbour-lookup.json
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import run_probes as rp  # noqa: E402
import score_span_grid as sg  # noqa: E402
from capstone import seeds  # noqa: E402

DATE = time.strftime("%Y%m%d")
FEATURE_SETS = {"next": ("next_word",), "prev": ("prev_word",),
                "both": ("prev_word", "next_word"), "own": ("word",)}
NONE_KEY = "<none>"   # an empty neighbour column: a pause or the track's edge


def keys_of(inv, column):
    """Lowercased keys for one column, empty as NONE_KEY; the flap's own word by type_key."""
    from capstone.splits import type_key

    if column == "word":
        return [type_key(w) for w in inv.word]
    return [(str(w).lower() if str(w) else NONE_KEY) for w in inv[column]]


def one_hot(keys_by_col, columns, rows):
    """Dense one-hot of each column's keys over `rows`, columns side by side."""
    import numpy as np

    blocks = []
    for col in columns:
        keys = [keys_by_col[col][i] for i in rows]
        vocab = {k: j for j, k in enumerate(sorted(set(keys)))}
        X = np.zeros((len(rows), len(vocab)), dtype=np.float64)
        X[np.arange(len(rows)), [vocab[k] for k in keys]] = 1.0
        blocks.append(X)
    return np.hstack(blocks)


def in_sample_accuracy(keys, y):
    """Each key's majority label, plain accuracy, no split (ties go to /t/)."""
    from collections import Counter

    n_d, n_all = Counter(), Counter()
    for k, d in zip(keys, y):
        n_all[k] += 1
        n_d[k] += int(d)
    hits = sum((n_d[k] * 2 > n_all[k]) == bool(d) for k, d in zip(keys, y))
    return hits / len(y)


def reading(lo, hi):
    if hi <= 0.55:
        return "weak"
    if hi >= 0.61:
        return "comparable"
    return "between"


def main() -> int:
    import numpy as np
    import pandas as pd

    from capstone.predictions import build_manifest
    from capstone.probes.controls import lookup_predict, type_index
    from capstone.probes.linear import fit_predict
    from capstone.probes.scoring import (balanced_accuracy, boot_balanced_accuracy,
                                         interval)

    d = rp.SpanData()
    manifest = build_manifest(
        rp.INVENTORY, split_scheme=sg.SPLIT_SCHEME, seeds=seeds.REGISTERED,
        n_sites_scored=int(d.in_grid.sum()), synthetic=False,
        encoders=tuple(f"neighbour_{k}" for k in FEATURE_SETS),
        run_id=f"neighbour-lookup-{DATE}")
    ctx = sg.setup(d)                       # asserts the grid's counts
    g, y, tix, W = ctx["g"], ctx["y"], ctx["tix"], ctx["W"]
    inv = d.inv
    pos_in_g = np.full(d.n, -1)
    pos_in_g[g] = np.arange(len(g))

    # The span grid's cells: the joint split over the eligible sites, then the
    # 55 exclusions dropped from every cell's train and test sets (run_block).
    splits = [(s.train[d.in_grid[s.train]], s.test[d.in_grid[s.test]])
              for s in d.splits("joint", False)]
    assert sum(len(te) for _, te in splits) == len(g)

    word_final = np.array([int(i) == len(c) - 1 for i, c in
                           zip(inv.phone_idx_in_word, inv.canonical_phones)])[g]
    keys_by_col = {c: keys_of(inv, c) for c in ("prev_word", "next_word", "word")}

    def joined(cols):
        """One key per grid site: the feature set's columns joined."""
        return ["\t".join(keys_by_col[c][i] for c in cols) for i in g]

    # ---------------------------------------------------------------- 1. in sample
    in_sample = {name: in_sample_accuracy(joined(cols), y)
                 for name, cols in FEATURE_SETS.items()}
    always_t = float((~y).mean())
    if abs(in_sample["own"] - 0.995) > 0.002:
        raise SystemExit(f"in-sample own-word accuracy {in_sample['own']:.4f}, "
                         "not the paper's 0.995: the keys are not the word lookup's")

    # ---------------------------------------------------------------- 2. out of fold
    rows, readings, nonconverged = [], {}, 0
    for name, cols in FEATURE_SETS.items():
        X = one_hot(keys_by_col, cols, g)
        probe = np.zeros(len(g), dtype=bool)
        _, kidx = type_index(joined(cols))
        lookup = np.zeros(len(g), dtype=bool)
        for train, test in splits:
            tr, te = pos_in_g[train], pos_in_g[test]
            p, conv = fit_predict(X[tr], y[tr], X[te])
            nonconverged += not conv
            probe[te] = p > 0.5
            lookup[te] = lookup_predict(kidx[tr], y[tr], kidx[te])
        for predictor, pred in (("probe", probe), ("lookup", lookup)):
            cor = pred == y
            ba = balanced_accuracy(y, pred)
            lo, hi = interval(boot_balanced_accuracy(W, tix, y, cor[None, :]))
            rows.append({"features": name, "predictor": predictor, "subset": "all",
                         "n": len(g), "n_d": int(y.sum()), "balanced_acc": ba,
                         "ci_lo": float(lo[0]), "ci_hi": float(hi[0]),
                         "in_sample_acc": in_sample[name]})
            for subset, m in (("word-final", word_final), ("other", ~word_final)):
                rows.append({"features": name, "predictor": predictor, "subset": subset,
                             "n": int(m.sum()), "n_d": int(y[m].sum()),
                             "balanced_acc": balanced_accuracy(y[m], pred[m]),
                             "ci_lo": np.nan, "ci_hi": np.nan, "in_sample_acc": np.nan})
            if predictor == "probe":
                readings[name] = (ba, float(lo[0]), float(hi[0]))

    own_ba, own_lo, own_hi = readings["own"]
    if not own_lo <= 0.5 <= own_hi:
        raise SystemExit(f"the flap's own word scores {own_ba:.4f} [{own_lo:.4f}, "
                         f"{own_hi:.4f}] under the joint split: something is leaking")

    # ---------------------------------------------------------------- write
    sg.OUT.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(sg.OUT / f"neighbour-lookup-{DATE}.csv", index=False,
                              float_format="%.6f")
    manifest.write(sg.OUT / "run-manifest-neighbour-lookup.json")

    lines = [
        "Neighbouring words alone, as predictors of the flap's label (EXPLORATORY: "
        "not registered, nothing called)",
        f"Run {DATE}. The span grid's {len(g):,} sites ({int(y.sum()):,} /d/), "
        f"{int(word_final.sum()):,} word-final. No audio.",
        "",
        f"code commit       {manifest.code_commit}",
        "seeds             " + ", ".join(f"{k} {v}" for k, v in seeds.REGISTERED.items()),
        f"probe fits        {len(FEATURE_SETS) * len(splits)}, {nonconverged} did not converge "
        "(none refit)",
        "",
        "1. In-sample lookup accuracy (each key's majority label, no split; the method "
        "of the paper's 99.5%)",
        f"    always /t/        {always_t:.4f}",
    ]
    for name in FEATURE_SETS:
        lines.append(f"    {name:<17} {in_sample[name]:.4f}")
    lines += ["", "2. Out of fold, joint split (balanced accuracy, 95% word-type bootstrap "
              "interval; by position, point estimates)",
              f"    {'features':<9}{'predictor':<10}{'all':>8}  {'95% CI':>17}  "
              f"{'word-final':>10}  {'other':>7}"]
    by = {(r["features"], r["predictor"], r["subset"]): r for r in rows}
    for name in FEATURE_SETS:
        for predictor in ("probe", "lookup"):
            a = by[name, predictor, "all"]
            lines.append(
                f"    {name:<9}{predictor:<10}{a['balanced_acc']:>8.4f}  "
                f"[{a['ci_lo']:.4f}, {a['ci_hi']:.4f}]  "
                f"{by[name, predictor, 'word-final']['balanced_acc']:>10.4f}  "
                f"{by[name, predictor, 'other']['balanced_acc']:>7.4f}")
    ba, lo, hi = readings["both"]
    lines += ["", "Tripwire: the flap's own word under the joint split scores "
              f"{own_ba:.4f} [{own_lo:.4f}, {own_hi:.4f}], interval includes 0.5.",
              "", "Exploratory reading (rule fixed in this script's docstring before any "
              "neighbour score was read)",
              f"    probe on both neighbours: {ba:.4f} [{lo:.4f}, {hi:.4f}] -> "
              f"{reading(lo, hi)}",
              "", "Nothing here is called: the neighbour lookup is not registered "
              "(exploratory, 2026-12-06)."]
    text = "\n".join(lines) + "\n"
    (sg.OUT / f"neighbour-lookup-summary-{DATE}.txt").write_text(text)
    print(text)
    print(f"wrote {sg.OUT}/neighbour-lookup-*-{DATE}.* and run-manifest-neighbour-lookup.json")
    return 0


if __name__ == "__main__":
    sys.exit(main())
