#!/usr/bin/env python3
"""Inner validation for the layer choice, and the excerpt MFCC's probes.

HOW TO RUN (in .venv-app)
    .venv-app/bin/python scripts/fit_inner_layers.py check   # the folds, and a refit
    .venv-app/bin/python scripts/fit_inner_layers.py mfcc    # after extract_mfcc_excerpt.py
    .venv-app/bin/python scripts/fit_inner_layers.py inner   # ~2 h on 16 cores; resumes
    Scoring is scripts/score_final_checks.py. Nothing here prints a score.

WHY
    The span grid reports each block at its best layer, picked on the same
    predictions that are scored. Here each test cell's layer is picked from
    that cell's training speakers and word types only.

HOW
    The joint split is a 5 x 5 grid of speaker folds and word-type folds. For
    test cell (i, j), each of its 16 training cells (a, b) is held out in turn,
    and a probe is trained on the cells outside speaker folds {i, a} and type
    folds {j, b}. The layer with the highest balanced accuracy pooled over the
    16 held-out cells is the cell's layer; ties go to the lower layer.

    A training set is a pair of speaker folds and a pair of type folds left out,
    so there are 10 x 10 = 100 per layer. Each scores the four cells it left out,
    and the prediction for (a, b) serves the test cell (i, j) at the opposite
    corner. These probes train on 9 cells, where the scored probes train on 16.

WHAT IT WRITES, under GRID_DIR/final-checks/ (/data)
    inner_<rep>_<span>.npz   pred (layers, sites, 5, 5) int8: the site's inner
                             prediction (1 = /d/) when choosing for test cell
                             (i, j); -1 where the site shares a fold with it
    probe_mfccexcerpt_{full,static}_joint.npz   run_probes.run_block's format
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from itertools import combinations
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import run_probes as rp  # noqa: E402

N = 5
RUN = rp.GRID_DIR / "final-checks"
EXCERPT_DIR = Path("/data/embeddings/mfcc-excerpt-b378c303ca90")
EXCERPT_VARIANTS = ("full", "static")
MAIN = ("wav2vec2", "hubert", "wavlm", "wavjepa")


def features_dir(rep, span):
    if span == "mask_ctx":
        return rp.CROPPED_DIR
    if rep == "data2vec":
        return rp.DATA2VEC_SPANS_DIR
    if rep in rp.CONV_REPRESENTATIONS:
        return rp.CONV_SPANS_DIR
    return rp.CONTEXT_DIR if span == "ctx" else rp.SPANS_DIR


# In the order they would be given up, last first.
BLOCKS = [(rep, span) for rep in MAIN for span in rp.SPANS] \
    + [("data2vec", span) for span in rp.SPANS] \
    + [(rep, span) for rep in MAIN for span in ("ctx", "mask_ctx")]


def axes(d):
    """(speaker fold, type fold) per site, -1 outside the grid, from iter_splits."""
    import numpy as np

    fold = np.full(d.n, -1)
    for s in d.splits("joint", False):
        fold[s.test] = s.fold
    fold[~d.in_grid] = -1
    return np.where(fold >= 0, fold // N, -1), np.where(fold >= 0, fold % N, -1)


def training_sets(a, b):
    """The 100 (speaker pair, type pair, train, test) sets; test is the four cells
    the pairs cross in."""
    import numpy as np

    inside = a >= 0
    out = []
    for sp in combinations(range(N), 2):
        for tp in combinations(range(N), 2):
            in_s, in_t = np.isin(a, sp), np.isin(b, tp)
            out.append((sp, tp, np.flatnonzero(inside & ~in_s & ~in_t),
                        np.flatnonzero(in_s & in_t)))
    return out


def served(pair, fold):
    """The other fold of the pair: the test cell's, for a site in `fold`."""
    import numpy as np

    return np.where(fold == pair[0], pair[1], pair[0])


def run_inner(d, a, b, sets, rep, span, n_jobs):
    import numpy as np
    from joblib import Parallel, delayed

    out = RUN / f"inner_{rep}_{span}.npz"
    if out.exists():
        return
    path = rp.features_path(rep, span, features_dir(rep, span))
    X = np.load(path, mmap_mode="r")
    if X.shape[0] != d.n or np.isnan(X[d.in_grid, 0, 0]).any():
        raise SystemExit(f"{path}: a grid site has no features")
    n_layers = X.shape[1]
    jobs = [(L, k) for L in range(n_layers) for k in range(len(sets))]
    results = Parallel(n_jobs=n_jobs)(
        delayed(rp._fit)(path, L, sets[k][2], sets[k][3], d.is_d[sets[k][2]])
        for L, k in jobs)
    pred = np.full((n_layers, d.n, N, N), -1, dtype=np.int8)
    converged = np.zeros((n_layers, len(sets)), dtype=bool)
    for (L, k), (p, conv) in zip(jobs, results):
        sp, tp, _, test = sets[k]
        pred[L, test, served(sp, a[test]), served(tp, b[test])] = p > 0.5
        converged[L, k] = conv
    if ((pred >= 0).sum(axis=(2, 3))[:, d.in_grid] != (N - 1) ** 2).any():
        raise SystemExit(f"{rep}_{span}: a site does not have 16 inner predictions")
    RUN.mkdir(parents=True, exist_ok=True)
    tmp = out.with_name("partial.npz")
    np.savez_compressed(tmp, pred=pred, converged=converged)
    tmp.rename(out)
    print(f"  {out.name}: {len(jobs)} fits, {int((~converged).sum())} did not converge", flush=True)


def check(d, a, b, sets, n_jobs) -> int:
    """The sets leak no speaker or type and serve each choice once, and refitting
    two outer cells gives their saved predictions back."""
    import numpy as np
    from joblib import Parallel, delayed

    speaker, types = d.speaker_code, d.type_idx
    uses = np.zeros((N, N, N, N), dtype=int)
    for sp, tp, train, test in sets:
        for i, x in (sp, sp[::-1]):
            for j, z in (tp, tp[::-1]):
                uses[i, j, x, z] += 1
                held = (a == x) & (b == z)
                cell = (a == i) & (b == j)
                for other in (held, cell):
                    assert not set(speaker[train]) & set(speaker[other])
                    assert not set(types[train]) & set(types[other])
                assert not set(speaker[held]) & set(speaker[cell])
                assert not set(types[held]) & set(types[cell])
    want = np.array([[[[int(i != x and j != z) for z in range(N)] for x in range(N)]
                      for j in range(N)] for i in range(N)])
    assert len(sets) == 100 and (uses == want).all()
    share = np.mean([len(s[2]) for s in sets]) / d.in_grid.sum()
    print(f"folds: 100 training sets, each serving 4 of the 400 choices, none sharing a "
          f"speaker or word type with a cell it serves; mean {share:.1%} of sites")

    path = rp.features_path("wav2vec2", "r", rp.SPANS_DIR)
    saved = np.load(rp.GRID_DIR / rp.block_name("probe", "wav2vec2", "r", "joint", False))["real"]
    cells = [(0, 0), (3, 2)]
    jobs = [(np.flatnonzero(d.in_grid & (a != i) & (b != j)),
             np.flatnonzero((a == i) & (b == j))) for i, j in cells]
    res = Parallel(n_jobs=n_jobs)(delayed(rp._fit)(path, 9, tr, te, d.is_d[tr]) for tr, te in jobs)
    worst = max(float(np.abs(p - saved[9, te]).max()) for (p, _), (_, te) in zip(res, jobs))
    print(f"refit of two outer cells: max |difference| from the saved predictions {worst:.3e}")
    return 0 if worst == 0 else 1


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("stage", choices=("check", "mfcc", "inner"))
    ap.add_argument("--jobs", type=int, default=-1)
    args = ap.parse_args()

    from capstone.predictions import code_commit

    commit = code_commit()
    d = rp.SpanData()
    if args.stage == "mfcc":
        if (EXCERPT_DIR / "site_ids.txt").read_text().split() != list(d.inv.site_id):
            raise SystemExit(f"{EXCERPT_DIR}/site_ids.txt is not in inventory order")
        for v in EXCERPT_VARIANTS:
            rp.run_block(d, "probe", "mfccexcerpt", v, "joint", False, args.jobs,
                         features=EXCERPT_DIR, run_dir=RUN, sites=d.in_grid)
        (RUN / "fit-mfcc.json").write_text(json.dumps({"code_commit": commit}) + "\n")
        return 0

    a, b = axes(d)
    sets = training_sets(a, b)
    if args.stage == "check":
        return check(d, a, b, sets, args.jobs)
    rp.check_conv_features(d)
    rp.check_conv_features(d, rp.DATA2VEC_SPANS_DIR, rp.DATA2VEC_REPRESENTATIONS,
                           rp.DATA2VEC_REVISIONS)
    rp.check_context_features(d)
    rp.check_cropped_features(d)
    t0 = time.perf_counter()
    for k, (rep, span) in enumerate(BLOCKS, 1):
        run_inner(d, a, b, sets, rep, span, args.jobs)
        print(f"    {k} of {len(BLOCKS)}; {(time.perf_counter() - t0) / 60:.1f} min", flush=True)
    (RUN / "fit-inner.json").write_text(json.dumps(
        {"code_commit": commit, "minutes": (time.perf_counter() - t0) / 60}) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
