#!/usr/bin/env python3
"""The positive control's probes: /t/ vs /d/ trained and tested on clear stops,
and on flaps with the training set cut to the stops' size (span-grid §8, 2026-12-17).

HOW TO RUN (in .venv-app, after scripts/extract_cropped_stops.py)
    .venv-app/bin/python scripts/fit_positive_control.py [--smoke]

    Prints fit counts only, never a score. Scoring is
    scripts/score_positive_control.py. Blocks are cached, so it resumes.
    --smoke: one layer and one draw on the smoke extraction, in its own directory.

THE STOPS
    The 2,034 stops that fit the flaps' input length, in the joint split's 25
    cells: a stop is scored by a probe trained on no stop from its speaker fold
    or its word-type fold. TransferStops gives each stop the flaps' own folds.
    Windows, all pooled over the stop's frames unless the name says otherwise:
        whole_{s,vs,sv,vsv}  the whole excerpt heard (stored features)
        crop_s               only the stop heard
        pad_s                the whole excerpt, padded as the crops are
        whole_s_all          whole_s on all 2,246 stops, the long ones included
    And duration: the stop's length in ms as the probe's only feature.

THE SIZE-MATCHED FLAPS
    In each cell, the flap probe's training set is cut to the stop probe's
    number of /t/ and of /d/, drawn without replacement, 10 draws, seeded by
    (20261217, draw, cell) and shared by every representation, layer and window.
    Tested on all of the cell's flaps. Windows: whole_r and crop_r.

WHAT IT WRITES, under GRID_DIR/positive-control[-smoke]/ (/data)
    stops_<rep>_<window>.npz   real (layers, 2433), fold, converged
    flaps_<rep>_<window>.npz   real (draws, layers, 10392), converged
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import extract_cropped_stops as ecs  # noqa: E402
import run_probes as rp  # noqa: E402
from capstone import seeds  # noqa: E402

N = 5
N_DRAWS = 10
REPS = rp.CROPPED_REPRESENTATIONS                 # wavjepa, wav2vec2, hubert, wavlm, mfcc
WHOLE = tuple(f"whole_{s}" for s in rp.TRANSFER_SPANS)
STOP_WINDOWS = ("whole_s", "crop_s", "pad_s", *WHOLE[1:], "whole_s_all")
FLAP_WINDOWS = ("whole_r", "crop_r")


def run_dir(smoke):
    return rp.GRID_DIR / ("positive-control" + ("-smoke" if smoke else ""))


def cropped_stops_dir(smoke):
    base = rp.TRANSFER_STOPS_DIR.name.removeprefix("transfer-stops-")
    return rp.TRANSFER_STOPS_DIR.parent / (f"cropped-stops-{base}" + ("-smoke" if smoke else ""))


def stop_path(rep, window, smoke):
    if window in ecs.INPUTS:
        return cropped_stops_dir(smoke) / f"{rep}_{window}.npy"
    span = window.removeprefix("whole_").removesuffix("_all")
    return rp.features_path(rep, span, rp.transfer_dirs(rep)[0])


def flap_path(rep, window):
    if window == "crop_r":
        return rp.features_path(rep, "crop_r", rp.CROPPED_DIR)
    return rp.features_path(rep, "r", rp.transfer_dirs(rep)[1])


class Control:
    """The grid, the stops, the cells and the checks every stage makes first."""

    def __init__(self, smoke):
        import numpy as np

        self.smoke = smoke
        self.d = d = rp.SpanData()
        rp.check_conv_features(d)
        rp.check_cropped_features(d)
        self.st = st = rp.TransferStops(d)
        self.fit = np.zeros(st.n, dtype=bool)
        self.fit[ecs.fitting_stops(st.rows)] = True
        self.all = st.sets["040"]

        out = cropped_stops_dir(smoke)
        m = json.loads((out / "extract-manifest.json").read_text())
        problems = []
        if (out / "site_ids.txt").read_text().split() != [r["site_id"] for r in st.rows]:
            problems.append("rows are not in the stops TSV's order")
        if m["stops_tsv_sha256"] != st.tsv_sha256:
            problems.append("encoded from another stops TSV")
        if m["checkpoint_revisions"] != rp.CROPPED_REVISIONS:
            problems.append("other checkpoint revisions")
        if m["L_samples"] != ecs.L:
            problems.append("another input length")
        if any(r["rows_differing"] for r in m["s_vs_stored"].values()):
            problems.append("the full excerpt does not reproduce the stored features")
        if not smoke and (m["limit"] or m["code_commit"].endswith("-dirty")):
            problems.append("a smoke test, or extracted from a dirty tree")
        for rep in REPS:
            for k in ecs.INPUTS:
                seen = ~np.isnan(np.load(stop_path(rep, k, smoke), mmap_mode="r")[:, 0, 0])
                if smoke:
                    self.fit &= seen
                elif (seen != self.fit).any():
                    problems.append(f"{rep}_{k}: encoded rows are not the stops that fit")
        if problems:
            raise SystemExit(f"{out}: " + "; ".join(problems))
        self.manifest = m

    def stop_cells(self, mask):
        """(cell, train, test) over the 25 cells, with the leak check."""
        import numpy as np

        from capstone.splits import type_key

        st = self.st
        speaker = np.array([r["speaker"] for r in st.rows])
        types = np.array([type_key(r["word"]) for r in st.rows])
        out, seen = [], np.zeros(st.n, dtype=int)
        for i in range(N):
            for j in range(N):
                train = np.flatnonzero(mask & (st.a != i) & (st.b != j))
                test = np.flatnonzero(mask & (st.a == i) & (st.b == j))
                assert not set(speaker[train]) & set(speaker[test])
                assert not set(types[train]) & set(types[test])
                y = st.is_d[train]
                assert 0 < y.sum() < len(y)
                seen[test] += 1
                out.append((N * i + j, train, test))
        assert (seen == mask).all()
        return out

    def flap_cells(self, draw):
        """(cell, train, test): the cell's flaps, and a training set with the stop
        probe's /t/ and /d/ counts, drawn from the cell's training flaps."""
        import numpy as np

        d, fold = self.d, np.where(self.d.in_grid, self.st.flap_fold, -1)
        out = []
        for k, stop_train, _ in self.stop_cells(self.fit):
            i, j = divmod(k, N)
            pool = np.flatnonzero((fold >= 0) & (fold // N != i) & (fold % N != j))
            test = np.flatnonzero(fold == k)
            n_d = int(self.st.is_d[stop_train].sum())
            n_t = len(stop_train) - n_d
            rng = np.random.default_rng([seeds.SIZE_MATCH, draw, k])
            train = np.sort(np.concatenate([
                rng.choice(pool[~d.is_d[pool]], n_t, replace=False),
                rng.choice(pool[d.is_d[pool]], n_d, replace=False)]))
            assert not set(d.speaker_code[train]) & set(d.speaker_code[test])
            assert not set(d.type_idx[train]) & set(d.type_idx[test])
            out.append((k, train, test))
        return out


def fit_block(out, path, is_d, n, draws, smoke, n_jobs):
    """One probe per draw x layer x cell. Stops have a single draw."""
    import numpy as np
    from joblib import Parallel, delayed

    if out.exists():
        return 0
    n_layers = 1 if smoke else np.load(path, mmap_mode="r").shape[1]
    jobs = [(r, L, c) for r in range(len(draws)) for L in range(n_layers)
            for c in range(N * N)]
    results = Parallel(n_jobs=n_jobs)(
        delayed(rp._fit)(path, L, draws[r][c][1], draws[r][c][2], is_d[draws[r][c][1]])
        for r, L, c in jobs)
    real = np.full((len(draws), n_layers, n), np.nan)
    converged = np.zeros((len(draws), n_layers, N * N), dtype=bool)
    for (r, L, c), (pred, conv) in zip(jobs, results):
        real[r, L, draws[r][c][2]] = pred
        converged[r, L, c] = conv
    fold = np.full(n, -1)
    for k, _, test in draws[0]:
        fold[test] = k
    tmp = out.with_name("partial.npz")
    np.savez_compressed(tmp, real=real, converged=converged, fold=fold)
    tmp.rename(out)
    print(f"  {out.name}: {len(jobs)} fits, {int((~converged).sum())} did not converge",
          flush=True)
    return len(jobs)


def main() -> int:
    import numpy as np

    from capstone.predictions import code_commit

    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--jobs", type=int, default=-1)
    args = ap.parse_args()
    commit = code_commit()
    t0 = time.perf_counter()
    c = Control(args.smoke)
    st, d = c.st, c.d
    run = run_dir(args.smoke)
    run.mkdir(parents=True, exist_ok=True)

    cells = {False: [c.stop_cells(c.fit)], True: [c.stop_cells(c.all)]}
    sizes = np.array([len(train) for _, train, _ in cells[False][0]])
    print(f"stops: {int(c.fit.sum()):,} ({int(st.is_d[c.fit].sum()):,} /d/), training sets "
          f"{sizes.min():,}-{sizes.max():,}; no speaker or word type shared in any cell",
          flush=True)

    # The stop's duration as a feature file of its own.
    ms = np.array([(float(r["end"]) - float(r["start"])) * 1000 for r in st.rows])
    np.save(run / "duration.npy", ms.astype(np.float32)[:, None, None])
    blocks = [("duration", "s", run / "duration.npy")]
    blocks += [(rep, w, stop_path(rep, w, args.smoke)) for w in STOP_WINDOWS for rep in REPS]
    for rep, w, path in blocks:
        fit_block(run / f"stops_{rep}_{w}.npz", path, st.is_d, st.n,
                  cells[w.endswith("_all")], args.smoke, args.jobs)
    draws = [c.flap_cells(r) for r in range(1 if args.smoke else N_DRAWS)]
    print(f"flaps cut to the stops' training sizes: {len(draws)} draws; "
          f"{(time.perf_counter() - t0) / 60:.1f} min so far", flush=True)
    for w in FLAP_WINDOWS:
        for rep in REPS:
            fit_block(run / f"flaps_{rep}_{w}.npz", flap_path(rep, w), d.is_d, d.n, draws,
                      args.smoke, args.jobs)
    minutes = (time.perf_counter() - t0) / 60
    (run / "fit.json").write_text(json.dumps({"code_commit": commit, "minutes": minutes}) + "\n")
    print(f"done in {minutes:.1f} min -> {run}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
