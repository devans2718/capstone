#!/usr/bin/env python3
"""How much of the flap's neighbouring words does the encoder hear? Exploratory.

HOW TO RUN (in .venv-app; CPU only, under a minute; the corpus mounted)
    .venv-app/bin/python scripts/measure_neighbour_coverage.py --dry-run
    .venv-app/bin/python scripts/measure_neighbour_coverage.py

    --dry-run measures and prints everything, and writes nothing.

WHY THIS EXISTS (the paper's "Leaks and Shortcuts")
    measure_neighbour_lookup.py gives a probe the identity of the words either
    side of the flap's word, and it predicts the label above chance. An encoder
    is not given those words: it hears the flap with 200 ms of audio on each
    side, so it can only use what falls inside that window. This measures how
    much of each neighbouring word does, and how often the flap's own word fits.

WHAT IT REPORTS (the span grid's 10,334 sites; no audio is read, only the
corpus's word boundaries and the inventory)
    1. The share of each neighbouring word's duration inside the excerpt
       [flap start - 200 ms, flap end + 200 ms]: how many are not heard at all,
       partly heard, or heard in full, and the median share. Over real
       neighbours only; pauses are counted separately. By the flap's position
       in its word too.
    2. How often the flap's own word lies wholly inside the excerpt.
    3. Durations: every word in the corpus, the two neighbours, the flap's own
       word, its stretch before the flap, and the flap.

WHAT IT DOES NOT SAY
    Whether an encoder recognizes a word it hears, in part or in full, or uses it.

WHY IT IS EXPLORATORY
    No section 8 registration, and it scores no probe, so nothing is called.

TRIPWIRES
    sg.setup's grid counts must hold. Every flap's word must be found exactly
    once on its track's .words tier, and the entries either side must be the
    inventory's prev_word and next_word.

WHAT IT WRITES
    results/span-grid/  aggregates only, no word forms:
        neighbour-coverage-<date>.csv          every share and duration
        neighbour-coverage-summary-<date>.txt  read first
        run-manifest-neighbour-coverage.json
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
from count_flap_sites import DEFAULT_ROOT, read_words  # noqa: E402

DATE = time.strftime("%Y%m%d")
SAMPLE_RATE = 16_000
CONTEXT_S = 0.200      # the excerpt's audio on each side of the flap
MATCH_TOL_S = 0.005    # inventory boundaries are rounded to samples
FULL = 0.999           # a share at or above this counts as heard in full
PERCENTILES = (10, 25, 50, 75, 90)


def share_heard(start, end, lo, hi):
    """The share of [start, end] that lies inside [lo, hi]."""
    return max(0.0, min(end, hi) - max(start, lo)) / (end - start)


def measure(inv):
    """One row per site: each neighbour's share heard and duration, and the own word's.

    A pause (an empty neighbour in the inventory) is NaN. Stops if a site's word
    is not found exactly once, or if an adjacent entry is not the inventory's
    neighbour, since its share would then be a guess. Also returns the duration
    of every word in the corpus, in ms.
    """
    import numpy as np
    import pandas as pd

    tracks = {p.stem: list(read_words(p)) for p in sorted(DEFAULT_ROOT.rglob("*.words"))}
    if not tracks:
        raise SystemExit(f"no .words files under {DEFAULT_ROOT}: is the corpus mounted?")

    rows, problems = [], []
    for r in inv.itertuples():
        w_start, w_end = r.word_start_sample / SAMPLE_RATE, r.word_end_sample / SAMPLE_RATE
        entries = tracks[r.track]
        hits = [i for i, e in enumerate(entries) if e[2] == r.word
                and abs(e[0] - w_start) < MATCH_TOL_S and abs(e[1] - w_end) < MATCH_TOL_S]
        if len(hits) != 1:
            problems.append(f"{r.site_id}: its word found {len(hits)} times")
            continue
        lo, hi = r.start - CONTEXT_S, r.end + CONTEXT_S
        last = len(r.canonical_phones) - 1
        row = {"position": ("word-final" if r.phone_idx_in_word == last
                            else "word-initial" if r.phone_idx_in_word == 0 else "word-medial"),
               "own_ms": (w_end - w_start) * 1000,
               "own_before_ms": (r.start - w_start) * 1000,
               "flap_ms": r.duration_ms,
               "own_heard": share_heard(w_start, w_end, lo, hi)}
        for side, j, word in (("prev", hits[0] - 1, r.prev_word),
                              ("next", hits[0] + 1, r.next_word)):
            row[f"{side}_heard"] = row[f"{side}_ms"] = np.nan
            if not str(word):
                continue
            start, end, found = entries[j][:3]
            if found.lower() != str(word).lower():
                problems.append(f"{r.site_id}: {side} entry is not the inventory's")
                continue
            row[f"{side}_heard"] = share_heard(start, end, lo, hi)
            row[f"{side}_ms"] = (end - start) * 1000
        rows.append(row)
    if problems:
        raise SystemExit(f"{len(problems)} sites without sure neighbours: "
                         + "; ".join(problems[:5]))
    corpus_ms = np.array([(e[1] - e[0]) * 1000 for es in tracks.values() for e in es])
    return pd.DataFrame(rows), corpus_ms


def summarize(m, corpus_ms):
    """Every reported number, as long-format rows: measure, subset, n, statistic, value."""
    import numpy as np

    out = []

    def add(measure_, subset, n, **stats):
        out.extend({"measure": measure_, "subset": subset, "n": n, "statistic": k,
                    "value": float(v)} for k, v in stats.items())

    subsets = [("all", np.ones(len(m), dtype=bool))]
    subsets += [(p, (m.position == p).to_numpy())
                for p in ("word-final", "word-medial", "word-initial")]
    for name, mask in subsets:
        sub = m[mask]
        for side in ("prev", "next"):
            heard = sub[f"{side}_heard"].dropna()
            add(f"{side}_heard", name, len(heard),
                pause_share_of_sites=1 - len(heard) / len(sub),
                none=(heard == 0).mean(), part=((heard > 0) & (heard < FULL)).mean(),
                full=(heard >= FULL).mean(), median_share=heard.median())
        add("own_heard", name, len(sub), full=(sub.own_heard >= FULL).mean(),
            median_share=sub.own_heard.median())
    durations = [("corpus_word_ms", corpus_ms)]
    durations += [(c, m[c].dropna().to_numpy())
                  for c in ("prev_ms", "next_ms", "own_ms", "own_before_ms", "flap_ms")]
    for name, v in durations:
        add(name, "all", len(v), **{f"p{p}": np.percentile(v, p) for p in PERCENTILES})
    return out


def render(rows, commit):
    """The summary text, from summarize()'s rows."""
    val = {(r["measure"], r["subset"], r["statistic"]): r["value"] for r in rows}
    n = {(r["measure"], r["subset"]): r["n"] for r in rows}
    lines = [
        "How much of the flap's neighbouring words the encoder hears (EXPLORATORY: not "
        "registered, no probe scored, nothing called)",
        f"Run {DATE}. The span grid's {n['own_heard', 'all']:,} sites. Excerpt: the flap and "
        f"{CONTEXT_S * 1000:.0f} ms on each side.",
        "", f"code commit       {commit}", "",
        "1. Share of each neighbouring word inside the excerpt (pauses left out of the shares)",
        f"    {'neighbour':<11}{'flap position':<15}{'n':>7}{'pauses':>9}{'none':>8}"
        f"{'part':>8}{'full':>8}{'median':>9}"]
    subsets = ("all", "word-final", "word-medial", "word-initial")
    for side, label in (("prev", "preceding"), ("next", "following")):
        for s in subsets:
            k = f"{side}_heard"
            lines.append(
                f"    {label:<11}{s:<15}{n[k, s]:>7,}{val[k, s, 'pause_share_of_sites']:>9.3f}"
                f"{val[k, s, 'none']:>8.3f}{val[k, s, 'part']:>8.3f}{val[k, s, 'full']:>8.3f}"
                f"{val[k, s, 'median_share']:>9.2f}")
    lines += ["", "2. The flap's own word, wholly inside the excerpt"]
    lines += [f"    {s:<15}{n['own_heard', s]:>7,}{val['own_heard', s, 'full']:>8.3f}"
              for s in subsets]
    lines += ["", "3. Durations, ms",
              f"    {'':<34}{'n':>8}" + "".join(f"{'p' + str(p):>7}" for p in PERCENTILES)]
    for k, label in (("corpus_word_ms", "every word in the corpus"),
                     ("prev_ms", "preceding word"), ("next_ms", "following word"),
                     ("own_ms", "the flap's own word"),
                     ("own_before_ms", "the own word, before the flap"),
                     ("flap_ms", "the flap")):
        lines.append(f"    {label:<34}{n[k, 'all']:>8,}"
                     + "".join(f"{val[k, 'all', f'p{p}']:>7.0f}" for p in PERCENTILES))
    return "\n".join(lines) + "\n"


def main() -> int:
    import pandas as pd

    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--dry-run", action="store_true", help="measure and print; write nothing")
    args = ap.parse_args()

    from capstone.predictions import build_manifest

    d = rp.SpanData()
    sg.setup(d)                             # asserts the grid's counts
    grid = d.inv[d.in_grid].reset_index(drop=True)
    rows = summarize(*measure(grid))
    if args.dry_run:
        print(render(rows, "(dry run: nothing written)"))
        return 0

    manifest = build_manifest(
        rp.INVENTORY, split_scheme=sg.SPLIT_SCHEME, seeds=seeds.REGISTERED,
        n_sites_scored=len(grid), synthetic=False, encoders=("neighbour_coverage",),
        run_id=f"neighbour-coverage-{DATE}")
    text = render(rows, manifest.code_commit)
    sg.OUT.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(sg.OUT / f"neighbour-coverage-{DATE}.csv", index=False,
                              float_format="%.6f")
    (sg.OUT / f"neighbour-coverage-summary-{DATE}.txt").write_text(text)
    manifest.write(sg.OUT / "run-manifest-neighbour-coverage.json")
    print(text)
    print(f"wrote {sg.OUT}/neighbour-coverage-*-{DATE}.* and run-manifest-neighbour-coverage.json")
    return 0


if __name__ == "__main__":
    sys.exit(main())
