#!/usr/bin/env python3
"""Can the probes tell /t/ from /d/ when the flap's word sounds the same? Exploratory.

HOW TO RUN (in .venv-app; CPU only)
    .venv-app/bin/python scripts/measure_sound_alikes.py --dry-run
    .venv-app/bin/python scripts/measure_sound_alikes.py [--jobs N]

    --dry-run counts the pairs and scores only a probe that sees transcriptions
    (no audio features); no encoder, MFCC or neighbouring-word score exists after it.

THE QUESTION (the paper's "Recognizing the Word")
    An encoder could reach the label by recognizing the flap's own word from its
    sounds. The joint split keeps the probe from memorizing a word's label, but
    not the encoder from recognizing the word. Is that the whole explanation?

THE TEST
    Some flaps sit in words transcribed identically, flap included, with
    different labels: got and god before a vowel are both [g aa dx]. The
    inventory marks them (surface_ambiguous). Within such a group, the word's
    transcribed sounds cannot separate /t/ from /d/. So: over pairs of one /d/
    and one /t/ flap from the same group, how often does the probe give the /d/
    flap the higher P(/d/)? Ties count half.

WHY THE PROBES ARE REFIT
    The span grid's saved predictions cannot be used. Under the joint split, with
    god held out, got is usually in training and teaches the probe that the
    shared form is /t/. A probe that sees only the transcribed form then scores far
    below 0.5 on these pairs (reported below), so 0.5 would not be chance.
    Here each group is held out whole: for a group and a speaker fold, the probe
    trains on the flaps of the other four speaker folds whose word types do not
    occur in the group, and scores the group's flaps in that fold. Only pairs
    scored by the same probe are compared. A predictor that sees only the
    transcribed form then scores exactly 0.5.

WHAT IT SCORES
    The registered probe (capstone.probes.linear) at one layer per representation,
    its best layer on the span grid, read from the committed results' best layers
    and fixed below, on two spans: the flap's frames (r) and the frames outside it
    (ctx). The encoder hears the whole excerpt in both. WavJEPA, wav2vec 2.0,
    HuBERT, WavLM and MFCC; beside them the neighbouring words one-hot, as in
    measure_neighbour_lookup.py, and the transcribed form alone.
    95% intervals from the span grid's word-type bootstrap: a pair's weight is the
    product of its two types' draws. Also each score without the group that has
    the most pairs.
    For scale, the same pairwise measure over every /d/-/t/ pair scored by one
    probe, sound-alike or not, from the span grid's saved predictions.

THE PREDICTION (Daniel, 2026-12-12, before any of these scores was computed)
    Above 0.5: recognizing the flap's own word is not the whole explanation.

THE READING, fixed before any score was computed
    The main score is wav2vec 2.0 base on the flap's frames.
      "above"         the interval's lower bound is above 0.5. Something other than
                      the word's transcribed sounds separates these flaps: a trace
                      the transcription leaves out, such as vowel length, or the
                      words around. Own-word recognition from its sounds is not
                      the whole explanation.
      "inconclusive"  the interval includes 0.5. This fits own-word recognition,
                      and also a weak signal or too few pairs. It rules nothing in.
      "below"         the upper bound is under 0.5. Not expected; look for a fault
                      in the design before reading anything into it.
    "Above" does not show that own-word recognition plays no part, on these flaps
    or the others. A description, not a test: nothing is registered or called.

TRIPWIRES
    sg.setup's grid counts. The transcribed form alone must score exactly 0.5
    under the refit. Every group must carry both labels, with no word type on both
    sides of a pair.

WHAT IT WRITES
    results/span-grid/  aggregates only, no word forms:
        sound-alikes-<date>.csv          every score, with its interval
        sound-alikes-summary-<date>.txt  read first
        run-manifest-sound-alikes.json
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import run_probes as rp  # noqa: E402
import score_span_grid as sg  # noqa: E402
from capstone import seeds  # noqa: E402
from measure_neighbour_transfer import key, one_hot  # noqa: E402

DATE = time.strftime("%Y%m%d")
# (representation, span) -> (feature directory, layer). Layers: the paper's Table I
# for r and Table VII for ctx, checked against the saved span-grid blocks in main().
BLOCKS = {
    ("wav2vec2", "r"): (rp.SPANS_DIR, 9),
    ("hubert", "r"): (rp.CONV_SPANS_DIR, 11),
    ("wavlm", "r"): (rp.CONV_SPANS_DIR, 12),
    ("wavjepa", "r"): (rp.SPANS_DIR, 3),
    ("mfcc", "r"): (rp.SPANS_DIR, 0),
    ("wav2vec2", "ctx"): (rp.CONTEXT_DIR, 8),
    ("hubert", "ctx"): (rp.CONV_SPANS_DIR, 10),
    ("wavlm", "ctx"): (rp.CONV_SPANS_DIR, 10),
    ("wavjepa", "ctx"): (rp.CONTEXT_DIR, 4),
    ("mfcc", "ctx"): (rp.CONTEXT_DIR, 0),
}
MAIN = ("wav2vec2", "r")


class Pairs:
    """The sound-alike groups, their /d/-/t/ pairs within a speaker fold, and the
    cells to fit. Indices are positions within the grid's 10,334 sites."""

    def __init__(self, d, ctx):
        import numpy as np

        g, self.y, self.tix = ctx["g"], ctx["y"], ctx["tix"]
        inv = d.inv
        self.form = np.array([" ".join(p) + f"|{int(i)}" for p, i in
                              zip(inv.actual_phones, inv.phone_idx_in_word)])[g]
        self.speaker_fold = self._speaker_folds(d, g, inv.speaker.to_numpy())
        # (form, speaker fold, train sites, test sites, /d/ sites, /t/ sites)
        self.cells = []
        for form in sorted(set(self.form)):
            group = np.flatnonzero(self.form == form)
            if self.y[group].all() or not self.y[group].any():
                continue
            types = np.unique(self.tix[group])
            if set(self.tix[group[self.y[group]]]) & set(self.tix[group[~self.y[group]]]):
                raise SystemExit("a word type carries both labels within one group")
            allowed = ~np.isin(self.tix, types)
            for f in range(5):
                test = group[self.speaker_fold[group] == f]
                dd, tt = test[self.y[test]], test[~self.y[test]]
                if len(dd) and len(tt):
                    train = np.flatnonzero(allowed & (self.speaker_fold != f))
                    self.cells.append((form, f, train, test, dd, tt))
        self.n_pairs = sum(len(c[4]) * len(c[5]) for c in self.cells)
        by_form = {}
        for c in self.cells:
            by_form[c[0]] = by_form.get(c[0], 0) + len(c[4]) * len(c[5])
        self.by_form = dict(sorted(by_form.items(), key=lambda kv: -kv[1]))
        self.largest = next(iter(self.by_form))

    @staticmethod
    def _speaker_folds(d, g, speaker):
        """Each grid site's speaker fold, recovered from the joint split's test cells:
        a speaker's sites are tested in the five cells of its fold and no others."""
        import numpy as np

        cells_of = {}
        for k, s in enumerate(d.splits("joint", False)):
            for sp in set(speaker[s.test]):
                cells_of.setdefault(sp, set()).add(k)
        folds = sorted({tuple(sorted(v)) for v in cells_of.values()})
        if len(folds) != 5 or len({k for f in folds for k in f}) != 25:
            raise SystemExit(f"expected 5 speaker folds over 25 cells, found {folds}")
        number = {sp: folds.index(tuple(sorted(v))) for sp, v in cells_of.items()}
        return np.array([number[s] for s in speaker[g]])


def pair_wins(p_d, p_t):
    """(len(p_d), len(p_t)): 1 where the /d/ flap has the higher P(/d/), 0.5 on a tie."""
    import numpy as np

    diff = np.subtract.outer(p_d, p_t)
    return np.where(np.abs(diff) <= 1e-12, 0.5, (diff > 0).astype(float))


def score(pairs, outputs, W, skip=None):
    """The pairwise score and its 95% word-type bootstrap interval.

    outputs: per cell, P(/d/) for the cell's test sites. skip: a form to leave out.
    """
    import numpy as np

    from capstone.probes.scoring import interval

    wins, counts = {}, {}
    for (form, _, _, test, dd, tt), p in zip(pairs.cells, outputs):
        if form == skip:
            continue
        at = dict(zip(test, p))
        w = pair_wins(np.array([at[i] for i in dd]), np.array([at[i] for i in tt]))
        for a, i in enumerate(dd):
            for b, j in enumerate(tt):
                k = (pairs.tix[i], pairs.tix[j])
                wins[k] = wins.get(k, 0.0) + w[a, b]
                counts[k] = counts.get(k, 0) + 1
    ks = list(counts)
    w, n = np.array([wins[k] for k in ks]), np.array([counts[k] for k in ks], dtype=float)
    weight = (W[:, [k[0] for k in ks]] * W[:, [k[1] for k in ks]]).astype(np.float64)
    with np.errstate(invalid="ignore", divide="ignore"):
        lo, hi = interval((weight @ w) / (weight @ n))
    return float(w.sum() / n.sum()), float(lo), float(hi), int(n.sum())


def fit_cell(path, layer, rows, train, test, y):
    """One refit on audio features; (P(/d/) on the cell's test sites, converged)."""
    import numpy as np

    from capstone.probes.linear import fit_predict

    X = np.load(path, mmap_mode="r")
    return fit_predict(np.asarray(X[rows[train], layer]), y[train],
                       np.asarray(X[rows[test], layer]))


def fit_keys(columns, train, test, y):
    """The same on one-hot keys; a key unseen in training is all zeros."""
    import numpy as np

    from capstone.probes.linear import fit_predict

    parts = [one_hot([c[i] for i in train], [c[i] for i in test]) for c in columns]
    return fit_predict(np.hstack([p[0] for p in parts]), y[train],
                       np.hstack([p[1] for p in parts]))


def same_probe_score(p, fold, y, form=None):
    """The pairwise score over /d/-/t/ pairs tested in the same joint-split cell;
    with `form`, over sound-alike pairs of any cell instead (the biased version)."""
    import numpy as np

    total = n = 0
    groups = fold if form is None else form
    for k in sorted(set(groups)):
        i = np.flatnonzero(groups == k)
        dd, tt = i[y[i]], i[~y[i]]
        if len(dd) and len(tt):
            w = pair_wins(p[dd], p[tt])
            total, n = total + w.sum(), n + w.size
    return float(total / n)


def joint_form_score(d, ctx, pairs):
    """What the transcribed form alone scores on sound-alike pairs under the joint
    split: the bias that rules out the saved predictions."""
    import numpy as np

    g, y = ctx["g"], ctx["y"]
    pos = np.full(d.n, -1)
    pos[g] = np.arange(len(g))
    p = np.zeros(len(g))
    for s in d.splits("joint", False):
        tr, te = pos[s.train[d.in_grid[s.train]]], pos[s.test[d.in_grid[s.test]]]
        p[te], _ = fit_keys([pairs.form], tr, te, y)
    return same_probe_score(p, None, y, form=pairs.form)


def reading(lo, hi):
    return "above" if lo > 0.5 else "below" if hi < 0.5 else "inconclusive"


def main() -> int:
    import numpy as np
    import pandas as pd
    from joblib import Parallel, delayed

    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--dry-run", action="store_true",
                    help="count the pairs and check the chance level; score no representation")
    ap.add_argument("--jobs", type=int, default=8)
    args = ap.parse_args()

    from capstone.predictions import build_manifest
    from capstone.probes.scoring import balanced_accuracy

    d = rp.SpanData()
    ctx = sg.setup(d)                       # asserts the grid's counts
    rp.check_conv_features(d)
    rp.check_context_features(d)
    g, y, W = ctx["g"], ctx["y"], ctx["W"]
    pairs = Pairs(d, ctx)
    n_d = len({i for c in pairs.cells for i in c[4]})
    n_t = len({i for c in pairs.cells for i in c[5]})
    types_d = len({pairs.tix[i] for c in pairs.cells for i in c[4]})
    types_t = len({pairs.tix[i] for c in pairs.cells for i in c[5]})
    shares = np.array(list(pairs.by_form.values())) / pairs.n_pairs
    joint_form = joint_form_score(d, ctx, pairs)
    run = Parallel(n_jobs=args.jobs)
    form_out = run(delayed(fit_keys)([pairs.form], c[2], c[3], y) for c in pairs.cells)
    form_refit = score(pairs, [o[0] for o in form_out], W)[0]
    if form_refit != 0.5:
        raise SystemExit(f"the transcribed form alone scores {form_refit}, not 0.5")

    head = [
        f"Pairs: {pairs.n_pairs:,} /d/-/t/ pairs, same transcribed word and speaker fold, in "
        f"{len(pairs.by_form)} groups and {len(pairs.cells)} cells",
        f"    {n_d:,} /d/ flaps of {types_d} word types, {n_t:,} /t/ flaps of {types_t}; the "
        f"largest group holds {shares[0]:.2f} of the pairs, the largest five {shares[:5].sum():.2f}",
        f"Transcribed form alone, on sound-alike pairs: {joint_form:.4f} under the joint split "
        f"(why its predictions are not used), {form_refit:.4f} with groups held out whole"]
    if args.dry_run:
        print("\n".join(head) + "\ndry run: no representation scored, nothing written")
        return 0

    # The layers must be the span grid's own best layers.
    overall = {}
    for (rep, span), (_, layer) in BLOCKS.items():
        z = np.load(rp.GRID_DIR / rp.block_name("probe", rep, span, "joint", False))
        real = z["real"][:, g]
        best = int(np.argmax([balanced_accuracy(y, p > 0.5) for p in real]))
        if best != layer:
            raise SystemExit(f"{rep}_{span}: the span grid's best layer is {best}, not {layer}")
        overall[rep, span] = same_probe_score(real[layer], z["fold"][g], y)

    manifest = build_manifest(
        rp.INVENTORY, split_scheme="sound-alike group and speaker fold held out",
        seeds=seeds.REGISTERED, n_sites_scored=n_d + n_t, synthetic=False,
        encoders=tuple(f"sound_alikes_{r}_{s}" for r, s in BLOCKS),
        run_id=f"sound-alikes-{DATE}")

    prev = [key(w) for w in d.inv.prev_word.to_numpy()[g]]
    nxt = [key(w) for w in d.inv.next_word.to_numpy()[g]]
    results = {}
    for (rep, span), (features, layer) in BLOCKS.items():
        path = rp.features_path(rep, span, features)
        results[rep, span, layer] = run(
            delayed(fit_cell)(path, layer, g, c[2], c[3], y) for c in pairs.cells)
        print(f"  fitted {rep} {span}", flush=True)
    for name, cols in (("preceding word", [prev]), ("following word", [nxt]),
                       ("both neighbours", [prev, nxt])):
        results[name, "no audio", ""] = run(
            delayed(fit_keys)(cols, c[2], c[3], y) for c in pairs.cells)

    rows, not_converged = [], 0
    for (rep, span, layer), out in results.items():
        not_converged += sum(not o[1] for o in out)
        preds = [o[0] for o in out]
        s, lo, hi, n = score(pairs, preds, W)
        s1, lo1, hi1, n1 = score(pairs, preds, W, skip=pairs.largest)
        rows.append({"representation": rep, "span": span, "layer": layer, "n_pairs": n,
                     "pair_score": s, "ci_lo": lo, "ci_hi": hi,
                     "n_pairs_without_largest": n1, "without_largest": s1,
                     "without_largest_ci_lo": lo1, "without_largest_ci_hi": hi1,
                     "all_pairs_same_probe": overall.get((rep, span), np.nan)})
    main_row = next(r for r in rows if (r["representation"], r["span"]) == MAIN)

    lines = [
        "Sound-alikes: /t/ against /d/ where the flap's word is transcribed the same "
        "(EXPLORATORY: not registered, nothing called)",
        f"Run {DATE}. Score: how often the /d/ flap of a pair gets the higher P(/d/). "
        "Chance is 0.50.", "",
        f"code commit       {manifest.code_commit}",
        f"probe fits        {sum(len(o) for o in results.values()):,}, {not_converged} did not "
        "converge (none refit)", "", *head, "",
        f"    {'representation':<17}{'span':<10}{'layer':>5}{'score':>8}  {'95% CI':>17}"
        f"{'no largest':>12}  {'95% CI':>17}{'all pairs':>11}"]
    for r in rows:
        every = "" if np.isnan(r["all_pairs_same_probe"]) else f"{r['all_pairs_same_probe']:.4f}"
        lines.append(
            f"    {r['representation']:<17}{r['span']:<10}{r['layer']:>5}{r['pair_score']:>8.4f}  "
            f"[{r['ci_lo']:.4f}, {r['ci_hi']:.4f}]{r['without_largest']:>12.4f}  "
            f"[{r['without_largest_ci_lo']:.4f}, {r['without_largest_ci_hi']:.4f}]{every:>11}")
    lines += ["", "no largest: without the group that has the most pairs. all pairs: every "
              "/d/-/t/ pair scored by one probe of the span grid, for scale.", "",
              "Prediction (Daniel, before any score): above 0.5.",
              "Reading (rule fixed in this script's docstring before any score), wav2vec 2.0 base "
              "on the flap's frames:",
              f"    {main_row['pair_score']:.4f} [{main_row['ci_lo']:.4f}, "
              f"{main_row['ci_hi']:.4f}] -> {reading(main_row['ci_lo'], main_row['ci_hi'])}"]
    text = "\n".join(lines) + "\n"
    sg.OUT.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(sg.OUT / f"sound-alikes-{DATE}.csv", index=False,
                              float_format="%.6f")
    (sg.OUT / f"sound-alikes-summary-{DATE}.txt").write_text(text)
    manifest.write(sg.OUT / "run-manifest-sound-alikes.json")
    print(text)
    print(f"wrote {sg.OUT}/sound-alikes-*-{DATE}.* and run-manifest-sound-alikes.json")
    return 0


if __name__ == "__main__":
    sys.exit(main())
