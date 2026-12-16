#!/usr/bin/env python3
"""An MFCC baseline over the whole excerpt, in time order.

HOW TO RUN (librosa is not in .venv-app, so it is layered on for this run only)
    uv run --no-project --python .venv-app/bin/python --with librosa==0.11.0 \\
        --with soundfile --with pyarrow --with pandas --with numpy==2.2.6 \\
        python scripts/extract_mfcc_excerpt.py [--limit N]

WHY
    The span grid's MFCC baseline averages the frames inside a span. The encoders
    read the whole excerpt whichever span is pooled, so a lead over that baseline
    can come from audio the baseline never had. This one has the same audio.

WHAT IT DOES
    Each site's excerpt is cut exactly as extract_span_features.py cuts it, and
    its 39 MFCC dimensions per frame are computed by the same function. Frames
    are averaged in 11 bins by frame centre: five of 40 ms before the flap, the
    flap, five of 40 ms after. The 11 means are concatenated in time order.

WHAT IT WRITES, under /data/embeddings/mfcc-excerpt-<inventory hash[:12]>/
    mfccexcerpt_full.npy     (10392, 1, 429) float32, all 39 dimensions
    mfccexcerpt_static.npy   (10392, 1, 143) float32, the 13 static coefficients
    site_ids.txt, extract-manifest.json
    Rows are in inventory order; the 3 clamped sites stay NaN. Buckeye-derived,
    so /data only.

WHAT IT STOPS ON
    An empty bin, or a flap bin that differs from the stored mfcc_r.npy in any
    value: the environment would then not be the one the registered baseline was
    extracted in.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from extract_site_features import (CONTEXT_MS, CORPUS, DELTA_WIDTH,  # noqa: E402
                                   EMBEDDINGS, HOP, MFCC, SAMPLE_RATE, WIN,
                                   mfcc_frames, read_sites)
from extract_span_features import mean_pool  # noqa: E402

N_SIDE = 5
BIN = 640                      # samples: 40 ms
N_BINS = 2 * N_SIDE + 1
N_STATIC = 13


def bin_edges(t0: int, t1: int):
    """[start, end) of each bin in samples from the excerpt's start, in time order."""
    before = [(t0 - BIN * (k + 1), t0 - BIN * k) for k in reversed(range(N_SIDE))]
    after = [(t1 + BIN * k, t1 + BIN * (k + 1)) for k in range(N_SIDE)]
    return [*before, (t0, t1), *after]


def main() -> int:
    import librosa
    import numpy as np
    import soundfile as sf

    from capstone.encoders.extraction import excerpt_samples, plan_excerpt
    from capstone.predictions import code_commit

    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--limit", type=int, default=None, help="a smoke test; writes nothing")
    limit = ap.parse_args().limit

    commit = code_commit()
    sites, inv_hash = read_sites()
    stored = np.load(EMBEDDINGS / f"spans-{inv_hash[:12]}" / "mfcc_r.npy")
    full = np.full((len(sites), 1, 39 * N_BINS), np.nan, dtype=np.float32)

    by_track: dict[str, list[int]] = {}
    for i, s in enumerate(sites):
        if not s["excerpt_clamped"]:
            by_track.setdefault(s["track"], []).append(i)

    done = []
    smallest = np.full(N_BINS, 10**6)
    for track, members in sorted(by_track.items()):
        wav, sr = sf.read(CORPUS / sites[members[0]]["speaker"] / f"{track}.wav", dtype="float32")
        if sr != SAMPLE_RATE or wav.ndim != 1:
            raise SystemExit(f"{track}.wav: {sr} Hz, shape {wav.shape}")
        for i in members:
            s = sites[i]
            ex = plan_excerpt(s["start"] * 1000, s["end"] * 1000,
                              len(wav) / SAMPLE_RATE * 1000, context_ms=CONTEXT_MS)
            if ex.clamped:
                raise SystemExit(f"{s['site_id']}: clamped here, not in the inventory")
            a, b = excerpt_samples(ex, SAMPLE_RATE)
            m = mfcc_frames(wav[a:b]).T[None]                       # (1, frames, 39)
            t0 = int(round(ex.target_start_local_ms / 1000 * SAMPLE_RATE))
            t1 = int(round(ex.target_end_local_ms / 1000 * SAMPLE_RATE))
            centres = HOP * np.arange(m.shape[1]) + WIN / 2
            for k, (lo, hi) in enumerate(bin_edges(t0, t1)):
                idx = np.flatnonzero((centres >= lo) & (centres < hi))
                if not len(idx):
                    raise SystemExit(f"{s['site_id']}: bin {k} has no frame")
                smallest[k] = min(smallest[k], len(idx))
                full[i, :, 39 * k:39 * (k + 1)] = mean_pool(m, idx)
            done.append(i)
            if limit and len(done) >= limit:
                break
        if limit and len(done) >= limit:
            break

    flap = full[done][:, :, 39 * N_SIDE:39 * (N_SIDE + 1)]
    diff = np.abs(flap - stored[done])
    same = int((flap == stored[done]).all(axis=(1, 2)).sum())
    print(f"flap bin vs stored mfcc_r: {same:,} of {len(done):,} rows identical, "
          f"max |diff| {diff.max():.3e}")
    print(f"fewest frames per bin: {smallest.tolist()}")
    if same != len(done):
        print("the flap bin is not the stored baseline; nothing written")
        return 1
    if limit:
        return 0

    static = full.reshape(len(sites), 1, N_BINS, 39)[..., :N_STATIC].reshape(len(sites), 1, -1)
    out = EMBEDDINGS / f"mfcc-excerpt-{inv_hash[:12]}"
    out.mkdir(parents=True, exist_ok=True)
    np.save(out / "mfccexcerpt_full.npy", full)
    np.save(out / "mfccexcerpt_static.npy", static)
    (out / "site_ids.txt").write_text("".join(s["site_id"] + "\n" for s in sites))
    (out / "extract-manifest.json").write_text(json.dumps({
        "code_commit": commit, "inventory_sha256": inv_hash, "context_ms": CONTEXT_MS,
        "sample_rate": SAMPLE_RATE, "bins": N_BINS, "bin_samples": BIN,
        "mfcc": {**MFCC, "delta_width": DELTA_WIDTH, "librosa": librosa.__version__},
        "numpy": np.__version__, "n_sites": len(sites), "n_encoded": len(done),
        "fewest_frames_per_bin": smallest.tolist(), "flap_bin_rows_identical": same,
    }, indent=2) + "\n")
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
