#!/usr/bin/env python3
"""The positive control, scored: how well the /t/-/d/ probe reads clear stops,
whole excerpt and stop alone (span-grid §8, 2026-12-17). Exploratory.

HOW TO RUN (in .venv-app, after scripts/fit_positive_control.py)
    .venv-app/bin/python scripts/score_positive_control.py --smoke   # coin flips
    .venv-app/bin/python scripts/score_positive_control.py

    Fits nothing. --smoke replaces every prediction with a coin flip and writes
    to a temporary directory, so a bug shows up before a score does.

LAYERS ARE FIXED BY THE FLAPS
    Each encoder is read at its best layer on the flap in the span grid, the
    whole excerpt heard: WavJEPA 3, wav2vec 2.0 9, HuBERT 11, WavLM 12, MFCC its
    one. The same layer serves the whole excerpt, the crop and the size-matched
    flaps. Wider spans take the matching flap span's layer, as the transfer
    probe did. The best layer on the stops is also given, labelled: it is picked
    on the scores it reports.

WHAT IT JUDGES, each window separately
    The prediction: the best of the five representations beats 0.659, the best
    flap score in the paper.
        held             score above 0.659, and so is its 95% lower bound
        held narrowly    score above 0.659, lower bound not
        did not hold     score at or below 0.659
    Whether the setup reads the contrast at all: score at least 0.05 over chance
    and lower bound above 0.5 (§6's numbers).
    The best representation is re-selected in every resample.

COMPARISONS
    stops - flaps at the same training size: both sides resampled with the same
    word-type draws (the flaps' 991-type index); the flap side is averaged over
    its 10 draws within each resample.
    whole - crop, and padded - whole: paired, on the same stops.

WHAT IT WRITES, results/span-grid/, aggregates only
    positive-control-scores-<date>.csv, positive-control-comparisons-<date>.csv,
    positive-control-groupnorm-<date>.csv, positive-control-summary-<date>.txt,
    run-manifest-positive-control.json
"""

from __future__ import annotations

import argparse
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import fit_positive_control as fp  # noqa: E402
import run_probes as rp  # noqa: E402
import score_span_grid as sg  # noqa: E402
import score_transfer as tr  # noqa: E402
from capstone import seeds  # noqa: E402

DATE = "20261217"
BAR = 0.659                 # WavLM, flap + following segment, layer 11 (paper, span grid)
SHORT_MS = 40.0             # 93% of the flaps are no longer than this
REPS = fp.REPS
SPLIT_SCHEME = ("capstone.splits, `joint` (span grid §8, 2026-12-17): the pilot's 5x5 grid; "
                "2,034 stops take the folds of their speaker and word type; trained and tested "
                "on stops, out-of-fold over 25 cells. The flap probes' training sets are cut to "
                "the stop probes' /t/ and /d/ counts per cell, 10 draws.")


def main() -> int:
    import numpy as np
    import pandas as pd

    from capstone.predictions import build_manifest
    from capstone.probes.controls import type_index
    from capstone.probes.scoring import (balanced_accuracy, boot_balanced_accuracy, interval,
                                         resample_weights)
    from capstone.splits import type_key

    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    out_dir = Path(tempfile.mkdtemp()) if args.smoke else sg.OUT
    if not args.smoke and (out_dir / f"positive-control-summary-{DATE}.txt").exists():
        raise SystemExit("already scored; the registration says once")
    manifest = build_manifest(
        rp.INVENTORY, split_scheme=SPLIT_SCHEME,
        seeds={**seeds.REGISTERED, "size_match": seeds.SIZE_MATCH},
        n_sites_scored=2_034, synthetic=args.smoke, encoders=REPS,
        run_id=f"positive-control-{DATE}")
    c = fp.Control(args.smoke)
    d, st, run = c.d, c.st, fp.run_dir(args.smoke)
    committed = tr.fixed_layers()
    layer_of = {(rep, fs): committed[rep, fs] for rep in REPS for fs in rp.SPANS}
    coin = np.random.default_rng(0)
    fits = nonconv = 0

    def load(kind, rep, window, idx):
        """Predicted /d/ as (draws, layers, sites), every site scored."""
        nonlocal fits, nonconv
        z = np.load(run / f"{kind}_{rep}_{window}.npz")
        real = z["real"][:, :, idx]
        if np.isnan(real).any() or (z["fold"] >= 0).sum() != len(idx):
            raise SystemExit(f"{kind}_{rep}_{window}: scored sites are not the expected ones")
        fits += z["converged"].size
        nonconv += int((~z["converged"]).sum())
        if args.smoke:
            n_layers = 1 if rep in ("mfcc", "duration") else 13
            return coin.random((2 if kind == "flaps" else 1, n_layers, len(idx))) > 0.5
        return real > 0.5

    def flap_layer(rep, window):
        if rep == "duration":
            return 0
        span = window.removeprefix("whole_").removesuffix("_all")
        return layer_of[rep, rp.TRANSFER_SPANS.get(span, "r")]

    # ------------------------------------------------------------ the stops
    keys = [type_key(r["word"]) for r in st.rows]
    joint_of = {t: k for k, t in enumerate(d.types)}
    W_joint = resample_weights(len(d.types), seeds.BOOTSTRAP)
    ms = np.array([(float(r["end"]) - float(r["start"])) * 1000 for r in st.rows])

    class Sites:
        """A set of stops with its labels and its own word-type bootstrap."""

        def __init__(self, mask):
            self.idx = np.flatnonzero(mask)
            self.y = st.is_d[self.idx]
            types, self.tix = type_index([keys[i] for i in self.idx])
            self.W = resample_weights(len(types), seeds.BOOTSTRAP)
            self.n_types = len(types)
            self.joint = np.array([joint_of[keys[i]] for i in self.idx])

    S = {"fit": Sites(c.fit), "all": Sites(c.all), "short": Sites(c.fit & (ms <= SHORT_MS))}
    rows, boots, scores = [], {}, {}

    def ci(samples):
        lo, hi = interval(np.asarray(samples)[:, None])
        return float(lo[0]), float(hi[0])

    def add_rows(kind, rep, window, subset, n, n_d, ba, boot, recalls):
        fixed = flap_layer(rep, window)
        best = int(np.argmax(ba))
        for L in range(len(ba)):
            lo, hi = ci(boot[:, L])
            rows.append({"sites": kind, "representation": rep, "window": window,
                         "subset": subset, "layer": L, "n": n, "n_d": n_d,
                         "balanced_acc": ba[L], "ci_lo": lo, "ci_hi": hi,
                         "recall_t": recalls[L][0], "recall_d": recalls[L][1],
                         "flap_chosen_layer": L == fixed, "best_layer": L == best})
        scores[kind, rep, window, subset] = {"ba": ba, "fixed": fixed, "best": best}
        boots[kind, rep, window, subset] = boot

    joint_boot = {}
    stop_pred = {}
    blocks = [("duration", "s")] + [(rep, w) for w in fp.STOP_WINDOWS for rep in REPS]
    for rep, w in blocks:
        whole_set = S["all"] if w.endswith("_all") else S["fit"]
        pred = load("stops", rep, w, whole_set.idx)[0]
        subsets = [("all" if w.endswith("_all") else "fit", np.ones(len(whole_set.idx), bool))]
        if w in ("s", "whole_s", "crop_s"):
            subsets.append(("short", ms[whole_set.idx] <= SHORT_MS))
        for name, keep in subsets:
            s, p = S[name], pred[:, keep]
            assert len(s.idx) == keep.sum()
            ba = np.array([balanced_accuracy(s.y, q) for q in p])
            boot = boot_balanced_accuracy(s.W, s.tix, s.y, p == s.y)
            add_rows("stops", rep, w, name, len(s.y), int(s.y.sum()), ba, boot,
                     [(float((~q[~s.y]).mean()), float(q[s.y].mean())) for q in p])
        if w in ("whole_s", "crop_s", "pad_s"):
            stop_pred[rep, w] = pred
            joint_boot["stops", rep, w] = boot_balanced_accuracy(
                W_joint, S["fit"].joint, S["fit"].y, pred == S["fit"].y)

    # ---------------------------------------------- the flaps, size-matched
    g = np.flatnonzero(d.in_grid)
    yg, tg = d.is_d[g], d.type_idx[g]
    for w in fp.FLAP_WINDOWS:
        for rep in REPS:
            pred = load("flaps", rep, w, g)
            per_draw = np.array([[balanced_accuracy(yg, q) for q in p] for p in pred])
            boot = np.mean([boot_balanced_accuracy(W_joint, tg, yg, p == yg) for p in pred], axis=0)
            add_rows("flaps, size-matched", rep, w, "fit", len(g), int(yg.sum()),
                     per_draw.mean(axis=0), boot,
                     [(float(np.mean([(~p[L][~yg]).mean() for p in pred])),
                       float(np.mean([p[L][yg].mean() for p in pred])))
                      for L in range(pred.shape[1])])
            scores["flaps, size-matched", rep, w, "fit"]["draw_sd"] = per_draw.std(axis=0, ddof=1)
            joint_boot["flaps", rep, w] = boot

    # ------------------------------------------------------------ judgements
    def at_fixed(kind, window, subset="fit"):
        ks = [(kind, rep, window, subset) for rep in REPS]
        ba = np.array([scores[k]["ba"][scores[k]["fixed"]] for k in ks])
        return ba, np.stack([boots[k][:, scores[k]["fixed"]] for k in ks], axis=1)

    def judge(window):
        ba, boot = at_fixed("stops", window)
        lo, hi = ci(np.nanmax(boot, axis=1))
        top = float(ba.max())
        held = "held" if lo > BAR else ("held narrowly" if top > BAR else "did not hold")
        return {"window": window, "best": REPS[int(ba.argmax())], "ba": top, "lo": lo, "hi": hi,
                "prediction": held, "reads": sg.call(top - 0.5, lo - 0.5) == "effect"}

    judged = {w: judge(w) for w in ("whole_s", "crop_s")}

    comps = []

    def compare(name, per, a, b, gap, boot):
        lo, hi = ci(boot)
        comps.append({"comparison": name, "representation": per, "a": a, "b": b,
                      "gap": float(gap), "ci_lo": lo, "ci_hi": hi})

    for sw, fw in (("whole_s", "whole_r"), ("crop_s", "crop_r")):
        ls = {rep: scores["stops", rep, sw, "fit"]["fixed"] for rep in REPS}
        a = {rep: scores["stops", rep, sw, "fit"]["ba"][ls[rep]] for rep in REPS}
        b = {rep: scores["flaps, size-matched", rep, fw, "fit"]["ba"][ls[rep]] for rep in REPS}
        A = {rep: joint_boot["stops", rep, sw][:, ls[rep]] for rep in REPS}
        B = {rep: joint_boot["flaps", rep, fw][:, ls[rep]] for rep in REPS}
        compare("stops - flaps", "best of five", sw, fw, max(a.values()) - max(b.values()),
                np.nanmax([A[r] for r in REPS], axis=0) - np.nanmax([B[r] for r in REPS], axis=0))
        for rep in REPS:
            compare("stops - flaps", rep, sw, fw, a[rep] - b[rep], A[rep] - B[rep])
    for name, hi_w, lo_w in (("whole - crop", "whole_s", "crop_s"), ("padded - whole", "pad_s", "whole_s")):
        for rep in REPS:
            L = scores["stops", rep, "whole_s", "fit"]["fixed"]
            compare(name, rep, hi_w, lo_w,
                    scores["stops", rep, hi_w, "fit"]["ba"][L] - scores["stops", rep, lo_w, "fit"]["ba"][L],
                    boots["stops", rep, hi_w, "fit"][:, L] - boots["stops", rep, lo_w, "fit"][:, L])
    for rep in REPS:
        L = scores["flaps, size-matched", rep, "whole_r", "fit"]["fixed"]
        compare("whole - crop, flaps size-matched", rep, "whole_r", "crop_r",
                scores["flaps, size-matched", rep, "whole_r", "fit"]["ba"][L]
                - scores["flaps, size-matched", rep, "crop_r", "fit"]["ba"][L],
                joint_boot["flaps", rep, "whole_r"][:, L] - joint_boot["flaps", rep, "crop_r"][:, L])

    # ------------------------------------------------ the GroupNorm measure
    gn = np.load(fp.cropped_stops_dir(args.smoke) / "groupnorm.npy")
    flap_gn = pd.read_csv(sg.OUT / "cropped-groupnorm-20261126.csv")
    gn_rows = []
    for e_i, rep in enumerate(REPS[:4]):
        for j, (inp, flap_inp) in enumerate((("crop_s", "crop_r"), ("pad_s", "pad"))):
            f = flap_gn[(flap_gn.measure == "groupnorm") & (flap_gn.representation == rep)
                        & (flap_gn.input == flap_inp)].iloc[0]
            for subset in ("fit", "short"):
                v = gn[S[subset].idx, e_i, j, 0]
                gn_rows.append({"representation": rep, "input": inp, "subset": subset,
                                "factor_median": float(np.exp(np.median(v))),
                                "factor_p95": float(np.exp(np.percentile(v, 95))),
                                "flap_factor_median": float(np.exp(f.log_sd_median)),
                                "flap_factor_p95": float(np.exp(f.log_sd_p95))})

    # ---------------------------------------------------------------- write
    pd.DataFrame(rows).to_csv(out_dir / f"positive-control-scores-{DATE}.csv", index=False,
                              float_format="%.6f")
    pd.DataFrame(comps).to_csv(out_dir / f"positive-control-comparisons-{DATE}.csv", index=False,
                               float_format="%.6f")
    pd.DataFrame(gn_rows).to_csv(out_dir / f"positive-control-groupnorm-{DATE}.csv", index=False,
                                 float_format="%.6f")
    manifest.write(out_dir / "run-manifest-positive-control.json")

    s = S["fit"]
    lines = [
        "Span grid — the positive control: /t/ vs /d/ trained and tested on clear stops "
        "(§8, 2026-12-17). Exploratory.",
        f"{len(s.y):,} stops ({int((~s.y).sum()):,} /t/, {int(s.y.sum()):,} /d/), {s.n_types} "
        "word types, `joint`, out-of-fold over 25 cells. Chance is 0.50.",
        "",
        f"code commit       {manifest.code_commit}",
        f"features          extracted at {c.manifest['code_commit']}; the full excerpt reproduces "
        "the stored features on every stop",
        f"fits              {fits:,}, {nonconv} did not converge (none refit)",
        "",
        "The prediction: stops beat 0.659, each window on its own",
        "---------------------------------------------------------",
    ]
    for w, name in (("whole_s", "whole excerpt heard"), ("crop_s", "stop alone heard")):
        j = judged[w]
        lines.append(f"{name:<20} best {j['best']:<9} {j['ba']:.3f} [{j['lo']:.3f}, {j['hi']:.3f}]  "
                     f"{j['prediction']}; contrast read at all: {'yes' if j['reads'] else 'no'}")
    lines += ["", "At the layers the flaps chose (95% word-type bootstrap interval)",
              "-----------------------------------------------------------------",
              f"{'sites':<21}{'window':<13}{'subset':<7}{'rep':<10}{'layer':>5}  {'bal. acc.':>9}  "
              f"{'95% CI':>16}  {'rec t':>5} {'rec d':>5}  best on these scores"]
    table = {(r["sites"], r["representation"], r["window"], r["subset"], r["layer"]): r for r in rows}
    for (kind, rep, w, sub), v in scores.items():
        r, b = table[kind, rep, w, sub, v["fixed"]], table[kind, rep, w, sub, v["best"]]
        lines.append(f"{kind:<21}{w:<13}{sub:<7}{rep:<10}{v['fixed']:>5}  {r['balanced_acc']:>9.3f}  "
                     f"[{r['ci_lo']:.3f}, {r['ci_hi']:.3f}]  {r['recall_t']:.3f} {r['recall_d']:.3f}  "
                     f"{b['balanced_acc']:.3f} (layer {v['best']})"
                     + (f"; sd over draws {v['draw_sd'][v['fixed']]:.3f}" if "draw_sd" in v else ""))
    lines += ["", "Comparisons, at the same layers", "-------------------------------"]
    lines += [f"{x['comparison']:<34}{x['representation']:<13}{x['a']:<8} - {x['b']:<8} "
              f"{x['gap']:+.3f}  [{x['ci_lo']:+.3f}, {x['ci_hi']:+.3f}]" for x in comps]
    lines += ["", "How much the input changes the speech's scale at the first GroupNorm "
              "(median factor, 95th percentile)"]
    lines += [f"    {r['representation']:<10}{r['input']:<8}{r['subset']:<7}"
              f"{r['factor_median']:.2f} ({r['factor_p95']:.2f})   flaps "
              f"{r['flap_factor_median']:.2f} ({r['flap_factor_p95']:.2f})" for r in gn_rows]
    lines += ["", f"short: the {len(S['short'].y):,} stops of at most {SHORT_MS:.0f} ms "
              f"({int((~S['short'].y).sum())} /t/, {int(S['short'].y.sum())} /d/), re-scored, not refit."]
    text = "\n".join(lines) + "\n"
    (out_dir / f"positive-control-summary-{DATE}.txt").write_text(text)
    print("smoke: every table built from coin flips" if args.smoke else text)
    print(f"wrote {out_dir}/positive-control-*-{DATE}.*")
    return 0


if __name__ == "__main__":
    sys.exit(main())
