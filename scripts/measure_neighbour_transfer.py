#!/usr/bin/env python3
"""Do the stops' neighbouring words predict the flaps' labels? Exploratory.

HOW TO RUN (in .venv-app; CPU only, a few minutes; the corpus and /data mounted)
    .venv-app/bin/python scripts/measure_neighbour_transfer.py --dry-run
    .venv-app/bin/python scripts/measure_neighbour_transfer.py

    --dry-run loads everything and checks it, finds each stop's neighbours and
    prints counts, and fits nothing: no score exists after it.

WHY THIS EXISTS (the paper's "Leaks and Shortcuts", outside reads 2026-12-09)
    The transfer probe learns from clear stops and transfers to the flaps. The
    paper used to argue that a neighbouring-word cue learned on stops would seldom
    apply to flaps, because the stops sat in other contexts. They don't: the
    stops are drawn from the flaps' own word types and positions, in the same
    phone context (count_transfer_candidates.py). So the argument was dropped, and
    nothing in the paper weighs against a neighbouring-word shortcut in the
    transfer. This measures it directly: the neighbour probe of
    measure_neighbour_lookup.py, with no audio, trained on the transfer probe's
    stops and scored on the flaps, in the transfer probe's own 25 cells.

WHY IT IS EXPLORATORY
    No §8 registration (Daniel, 2026-12-02: from here on we report what we see).
    Nothing is called. The reading below is a description, fixed in this file
    before any score was computed.

WHAT IT REPORTS
    Training stops: the registered 0.40 set (2,247 stops, 1,011 /d/, 252 types),
    clamped stops dropped as the transfer probe drops them. Test sites: the span
    grid's 10,334 flaps. Cells: TransferStops.cells, so each cell trains on the
    stops sharing neither its speaker fold nor its type fold, exactly as the
    audio transfer probe does.
    Each stop's neighbours are found by count_flap_sites' rule, the one that gave
    the flap inventory its prev_word and next_word columns: the .words entries
    either side, kept only if they abut the stop's word within ADJACENCY_TOL,
    lowercased, an empty neighbour (a pause) its own key.
      1. In-sample lookup accuracy on the stops themselves (each key's majority
         label, plain accuracy, no split), beside always answering /t/.
      2. Stops -> flaps, out of fold: the probe (capstone.probes.linear) on
         one-hot neighbour features, and the word lookup (lookup_predict), for the
         following word, the preceding word and both. Balanced accuracy over the
         flaps with the span grid's word-type bootstrap 95% interval.
    Beside them, for comparison, the flap-trained neighbour probe on both
    neighbours from measure_neighbour_lookup's committed results (0.5748).

TRIPWIRES
    sg.setup's grid counts and TransferStops' registered counts must hold.
    Every stop's word must be found once on its track's .words tier.
    The stop's own word, one-hot through the same probe, must score near chance on
    the flaps (interval includes 0.5): the cells hold the test cell's types out of
    the training stops.

THE EXPLORATORY READING, fixed before any score was computed
    For the probe on both neighbours, stops -> flaps:
      "no carry-over"  the interval's upper bound is at most 0.55: what the stops'
                       neighbours say about their labels does not carry to the flaps
      "carries over"   the interval reaches 0.575, the flap-trained neighbour
                       probe's score: the stops' neighbours predict the flaps' labels
                       about as well as the flaps' own neighbours do
      "between"        anything else
    A description, not a test: no threshold is registered, nothing is called.

WHAT IT WRITES
    results/span-grid/  aggregates only, no word forms:
        neighbour-transfer-<date>.csv          every score, with its interval
        neighbour-transfer-summary-<date>.txt  read first
        run-manifest-neighbour-transfer.json
"""

from __future__ import annotations

import argparse
import sys
import time
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import run_probes as rp  # noqa: E402
import score_span_grid as sg  # noqa: E402
from capstone import seeds  # noqa: E402
from count_flap_sites import ADJACENCY_TOL, DEFAULT_ROOT, read_words  # noqa: E402
from measure_neighbour_lookup import NONE_KEY, in_sample_accuracy  # noqa: E402

DATE = time.strftime("%Y%m%d")
TSET = "040"
FEATURE_SETS = {"next": ("next_word",), "prev": ("prev_word",),
                "both": ("prev_word", "next_word"), "own": ("word",)}
FLAP_TRAINED_BOTH = 0.5748   # measure_neighbour_lookup, 20261206, probe on both


def stop_neighbours(rows):
    """prev_word and next_word for each stop row, by count_flap_sites' adjacency rule.

    Finds the stop's word on its track's .words tier: the one entry whose interval
    holds the stop's start and whose word is the row's. The start, not the whole
    stop: the .phones tier's stop can run past its word's end on the .words tier
    (three stops by 0.02-0.04 s, 2026-12-09 dry run), as the two tiers' boundaries
    disagree slightly. Stops if any stop's word is found other than exactly once,
    since its neighbours would then be a guess.
    """
    by_track = {}
    for path in sorted(DEFAULT_ROOT.rglob("*.words")):
        by_track[path.stem] = list(read_words(path))
    if not by_track:
        raise SystemExit(f"no .words files under {DEFAULT_ROOT}: is the corpus mounted?")

    prev, nxt, problems = [], [], []
    for r in rows:
        entries = by_track.get(r["track"])
        if entries is None:
            problems.append(f"{r['site_id']}: no .words file for track {r['track']}")
            prev.append(""), nxt.append("")
            continue
        s = float(r["start"])
        hits = [i for i, (ws, we, w, *_rest) in enumerate(entries)
                if w == r["word"] and ws - ADJACENCY_TOL <= s < we]
        if len(hits) != 1:
            problems.append(f"{r['site_id']}: its word found {len(hits)} times")
            prev.append(""), nxt.append("")
            continue
        i = hits[0]
        w_start, w_end = entries[i][0], entries[i][1]
        p = ""
        if i > 0 and w_start - entries[i - 1][1] <= ADJACENCY_TOL:
            p = entries[i - 1][2]
        n = ""
        if i + 1 < len(entries) and entries[i + 1][0] - w_end <= ADJACENCY_TOL:
            n = entries[i + 1][2]
        prev.append(p)
        nxt.append(n)
    if problems:
        raise SystemExit(f"{len(problems)} stops without a sure word entry: "
                         + "; ".join(problems[:5]))
    return prev, nxt


def key(w):
    return str(w).lower() if str(w) else NONE_KEY


def one_hot(train_keys, test_keys):
    """One-hot over the training keys; a test key unseen in training is all zeros."""
    import numpy as np

    vocab = {k: j for j, k in enumerate(sorted(set(train_keys)))}
    Xtr = np.zeros((len(train_keys), len(vocab)))
    Xtr[np.arange(len(train_keys)), [vocab[k] for k in train_keys]] = 1.0
    Xte = np.zeros((len(test_keys), len(vocab)))
    for i, k in enumerate(test_keys):
        if k in vocab:
            Xte[i, vocab[k]] = 1.0
    return Xtr, Xte


def reading(lo, hi):
    if hi <= 0.55:
        return "no carry-over"
    if hi >= FLAP_TRAINED_BOTH:
        return "carries over"
    return "between"


def main() -> int:
    import numpy as np
    import pandas as pd

    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--dry-run", action="store_true",
                    help="check inputs and count neighbours; fit and score nothing")
    args = ap.parse_args()

    from capstone.splits import type_key

    d = rp.SpanData()
    ctx = sg.setup(d)                       # asserts the grid's counts
    g, y, tix, W = ctx["g"], ctx["y"], ctx["tix"], ctx["W"]
    st = rp.TransferStops(d)                # asserts the registered stop counts
    cells = st.cells(d, TSET)
    pos_in_g = np.full(d.n, -1)
    pos_in_g[g] = np.arange(len(g))
    inv = d.inv

    s_prev, s_next = stop_neighbours(st.rows)
    stop_keys = {"prev_word": [key(w) for w in s_prev],
                 "next_word": [key(w) for w in s_next],
                 "word": [type_key(r["word"]) for r in st.rows]}
    flap_keys = {"prev_word": [key(inv.prev_word[i]) for i in g],
                 "next_word": [key(inv.next_word[i]) for i in g],
                 "word": [type_key(inv.word[i]) for i in g]}
    in_set = np.flatnonzero(st.sets[TSET])

    def joined(keys_by_col, cols, idx):
        return ["\t".join(keys_by_col[c][i] for c in cols) for i in idx]

    print(f"stops in the {TSET} set (clamped dropped): {len(in_set):,}, "
          f"{int(st.is_d[in_set].sum()):,} /d/; flaps {len(g):,}; cells {len(cells)}")
    for col in ("prev_word", "next_word"):
        sk = [stop_keys[col][i] for i in in_set]
        fk = set(flap_keys[col])
        print(f"  {col}: stops with a pause {sum(k == NONE_KEY for k in sk):,}; "
              f"{len(set(sk)):,} keys, {len(set(sk) & fk):,} also among the flaps'")
    if args.dry_run:
        print("dry run: nothing fitted, nothing scored")
        return 0

    from capstone.predictions import build_manifest
    from capstone.probes.controls import lookup_predict, type_index
    from capstone.probes.linear import fit_predict
    from capstone.probes.scoring import (balanced_accuracy, boot_balanced_accuracy,
                                         interval)

    manifest = build_manifest(
        rp.INVENTORY, split_scheme=sg.SPLIT_SCHEME, seeds=seeds.REGISTERED,
        n_sites_scored=len(g), synthetic=False,
        encoders=tuple(f"neighbour_transfer_{k}" for k in FEATURE_SETS),
        run_id=f"neighbour-transfer-{DATE}")

    # ---------------------------------------------------------------- 1. in sample, stops
    y_stop = st.is_d[in_set]
    in_sample = {name: in_sample_accuracy(joined(stop_keys, cols, in_set), y_stop)
                 for name, cols in FEATURE_SETS.items()}
    always_t = float((~y_stop).mean())

    # ---------------------------------------------------------------- 2. stops -> flaps
    rows, readings, nonconverged = [], {}, 0
    for name, cols in FEATURE_SETS.items():
        s_joined = joined(stop_keys, cols, range(st.n))
        f_joined = joined(flap_keys, cols, range(len(g)))
        probe = np.zeros(len(g), dtype=bool)
        lookup = np.zeros(len(g), dtype=bool)
        # One key index over stops and flaps together, so a key means the same in both.
        _, kidx = type_index(s_joined + f_joined)
        k_stop, k_flap = kidx[:st.n], kidx[st.n:]
        for _, train, test in cells:
            te = pos_in_g[test]
            Xtr, Xte = one_hot([s_joined[i] for i in train], [f_joined[i] for i in te])
            p, conv = fit_predict(Xtr, st.is_d[train], Xte)
            nonconverged += not conv
            probe[te] = p > 0.5
            lookup[te] = lookup_predict(k_stop[train], st.is_d[train], k_flap[te])
        for predictor, pred in (("probe", probe), ("lookup", lookup)):
            cor = pred == y
            ba = balanced_accuracy(y, pred)
            lo, hi = interval(boot_balanced_accuracy(W, tix, y, cor[None, :]))
            rows.append({"features": name, "predictor": predictor, "train": f"stops_{TSET}",
                         "test": "flaps", "n_train": len(in_set), "n_test": len(g),
                         "n_test_d": int(y.sum()), "balanced_acc": ba,
                         "ci_lo": float(lo[0]), "ci_hi": float(hi[0]),
                         "in_sample_acc_stops": in_sample[name]})
            if predictor == "probe":
                readings[name] = (ba, float(lo[0]), float(hi[0]))

    own_ba, own_lo, own_hi = readings["own"]
    if not own_lo <= 0.5 <= own_hi:
        raise SystemExit(f"the stop's own word scores {own_ba:.4f} [{own_lo:.4f}, "
                         f"{own_hi:.4f}] on the flaps: the cells are leaking types")

    # ---------------------------------------------------------------- write
    sg.OUT.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(sg.OUT / f"neighbour-transfer-{DATE}.csv", index=False,
                              float_format="%.6f")
    manifest.write(sg.OUT / "run-manifest-neighbour-transfer.json")

    ba, lo, hi = readings["both"]
    lines = [
        "Neighbouring words alone, trained on the transfer probe's stops and scored on "
        "the flaps (EXPLORATORY: not registered, nothing called)",
        f"Run {DATE}. Training: the {TSET} stop set, {len(in_set):,} stops "
        f"({int(y_stop.sum()):,} /d/). Test: the span grid's {len(g):,} flaps "
        f"({int(y.sum()):,} /d/), in the transfer probe's {len(cells)} cells. No audio.",
        "",
        f"code commit       {manifest.code_commit}",
        "seeds             " + ", ".join(f"{k} {v}" for k, v in seeds.REGISTERED.items()),
        f"probe fits        {len(FEATURE_SETS) * len(cells)}, {nonconverged} did not converge "
        "(none refit)",
        "",
        "1. In-sample lookup accuracy on the stops (each key's majority label, no split)",
        f"    always /t/        {always_t:.4f}",
    ]
    for name in FEATURE_SETS:
        lines.append(f"    {name:<17} {in_sample[name]:.4f}")
    lines += ["", "2. Stops -> flaps, out of fold (balanced accuracy, 95% word-type bootstrap "
              "interval)", f"    {'features':<9}{'predictor':<10}{'all':>8}  {'95% CI':>17}"]
    by = {(r["features"], r["predictor"]): r for r in rows}
    for name in FEATURE_SETS:
        for predictor in ("probe", "lookup"):
            a = by[name, predictor]
            lines.append(f"    {name:<9}{predictor:<10}{a['balanced_acc']:>8.4f}  "
                         f"[{a['ci_lo']:.4f}, {a['ci_hi']:.4f}]")
    lines += ["", f"For comparison: the flap-trained probe on both neighbours scores "
              f"{FLAP_TRAINED_BOTH:.4f} (measure_neighbour_lookup, 20261206).",
              "", "Tripwire: the stop's own word on the flaps scores "
              f"{own_ba:.4f} [{own_lo:.4f}, {own_hi:.4f}], interval includes 0.5.",
              "", "Exploratory reading (rule fixed in this script's docstring before any "
              "score was computed)",
              f"    probe on both neighbours, stops -> flaps: {ba:.4f} [{lo:.4f}, {hi:.4f}] "
              f"-> {reading(lo, hi)}",
              "", "Nothing here is called: not registered (exploratory, 2026-12-09)."]
    text = "\n".join(lines) + "\n"
    (sg.OUT / f"neighbour-transfer-summary-{DATE}.txt").write_text(text)
    print(text)
    print(f"wrote {sg.OUT}/neighbour-transfer-*-{DATE}.* and run-manifest-neighbour-transfer.json")
    return 0


if __name__ == "__main__":
    sys.exit(main())
