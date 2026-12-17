#!/usr/bin/env python3
"""Clear stops, cropped as the flaps were: the positive control's features (span-grid §8, 2026-12-17).

HOW TO RUN
    docker compose run --rm dev python scripts/extract_cropped_stops.py [--limit N]

    --limit N: a smoke test on N stops spread evenly over the set. It writes to
    a separate cropped-stops-*-smoke/ directory.

WHAT IT ENCODES
    The transfer probe's 0.40 set of unflapped stops, less the clamped one and
    the stops whose excerpt (stop ± 200 ms) is longer than the flaps' input
    length L (8,542 samples, 533.875 ms). 2,034 of 2,246 fit. Counted before
    anything was scored.

    Everything else is extract_cropped.py's: the pause-matched noise, one seed
    per site, the 2.5 ms ramps, normalization computed on the full excerpt. Two
    inputs per stop, each of exactly L samples:
        crop_s  only the stop's samples kept
        pad_s   the whole excerpt kept (the padding-only control)
    Both are mean-pooled over the stop's frames.

THE CHECK, ON EVERY STOP
    The full excerpt, unpadded, through the same path and pooled over the stop,
    has to equal the stored whole-excerpt features bit for bit, for every
    encoder and MFCC. A mismatch makes the script exit non-zero.

WHAT IT WRITES (Buckeye-derived, so /data only, never the repository)
    /data/embeddings/cropped-stops-<stops TSV sha256[:12]>[-smoke]/
        {rep}_{crop_s,pad_s}.npy   (2433, 13, 768) float32; mfcc (2433, 1, 39)
        groupnorm.npy              (2433, 4 encoders, 2 inputs, 2) float32
        site_ids.txt, noise-sources.tsv, extract-manifest.json
    Rows follow the stops TSV; rows not encoded are NaN.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import extract_cropped as ec  # noqa: E402
from extract_site_features import CONTEXT_MS, CORPUS, EMBEDDINGS, SAMPLE_RATE, mfcc_frames  # noqa: E402
from extract_span_features import FRAME_DTYPE, mean_pool  # noqa: E402
from extract_transfer_context import STOPS_TSV, read_stops  # noqa: E402

L = 8_542                                   # the flaps' input length
INPUTS = ("crop_s", "pad_s")
STORED = {"wavjepa": "transfer-stops", "wav2vec2": "transfer-stops", "mfcc": "transfer-stops",
          "hubert": "conv-stops", "wavlm": "conv-stops"}
REGISTERED = {"used": 2_246, "fit": 2_034, "fit_t": 1_056, "fit_d": 978}


def plan(stop, rec_ms=1e12):
    """The stop's excerpt. Only the clamped stop needs the recording's real length."""
    from capstone.encoders.extraction import plan_excerpt

    return plan_excerpt(float(stop["start"]) * 1000, float(stop["end"]) * 1000, rec_ms,
                        context_ms=CONTEXT_MS)


def fitting_stops(stops):
    """Row indices of the 0.40 set's unclamped stops whose excerpt fits in L."""
    from capstone.encoders.extraction import excerpt_samples

    used = [i for i, s in enumerate(stops) if s["in_040"] == "1" and s["excerpt_clamped"] != "1"]
    fit = []
    for i in used:
        a, b = excerpt_samples(plan(stops[i]), SAMPLE_RATE)
        if b - a <= L:
            fit.append(i)
    got = {"used": len(used), "fit": len(fit),
           "fit_t": sum(stops[i]["label"] == "t" for i in fit),
           "fit_d": sum(stops[i]["label"] == "d" for i in fit)}
    if got != REGISTERED:
        raise SystemExit(f"stops that fit L: {got}, registered {REGISTERED}")
    return fit


def main() -> int:
    import numpy as np
    import soundfile as sf
    import torch

    from capstone.cropped import RAMP_SAMPLES, SEED_BASE, compose, site_seed, synth_noise
    from capstone.encoders.extraction import excerpt_samples
    from capstone.predictions import code_commit

    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int)
    args = ap.parse_args()
    t0 = time.time()
    commit = code_commit()

    stops, inv_hash, _ = read_stops()
    n = len(stops)
    tsv_hash = hashlib.sha256(STOPS_TSV.read_bytes()).hexdigest()
    fit = fitting_stops(stops)
    if args.limit:
        fit = [fit[k] for k in np.unique(np.linspace(0, len(fit) - 1, args.limit).astype(int))]
    print(f"{len(fit):,} stops; L = {L} samples", flush=True)

    by_name = {p.stem: p for p in CORPUS.rglob("*.phones")}
    fits, noise_rows = ec.noise_sources(stops, fit, by_name)
    enc = ec.Encoders()

    out = EMBEDDINGS / (f"cropped-stops-{tsv_hash[:12]}" + ("-smoke" if args.limit else ""))
    out.mkdir(parents=True, exist_ok=True)
    arrays = {}
    for rep in ec.REPS:
        shape = (n, 1, 39) if rep == "mfcc" else (n, 13, 768)
        for k in INPUTS:
            a = np.lib.format.open_memmap(out / f"{rep}_{k}.npy", mode="w+",
                                          dtype=np.float32, shape=shape)
            a[:] = np.nan
            arrays[rep, k] = a
    stored = {rep: np.load(EMBEDDINGS / f"{STORED[rep]}-{tsv_hash[:12]}" / f"{rep}_s.npy",
                           mmap_mode="r") for rep in ec.REPS}
    mismatch = {rep: [0, 0.0] for rep in ec.REPS}
    gn = np.full((n, len(ec.ENCODERS), len(INPUTS), 2), np.nan, dtype=np.float32)

    def pooled(rep, frames, idx, i):
        if len(idx) == 0:
            raise SystemExit(f"row {i}: no {rep} frame in the stop")
        return mean_pool(frames, idx)

    by_track: dict[str, list[int]] = {}
    for i in fit:
        by_track.setdefault(stops[i]["track"], []).append(i)
    done = 0
    for track, members in sorted(by_track.items()):
        wav, sr = sf.read(CORPUS / stops[members[0]]["speaker"] / f"{track}.wav", dtype="float32")
        if sr != SAMPLE_RATE or wav.ndim != 1:
            raise SystemExit(f"{track}.wav: {sr} Hz, shape {wav.shape}")
        for i in members:
            s = stops[i]
            ex = plan(s, len(wav) / SAMPLE_RATE * 1000)
            a, b = excerpt_samples(ex, SAMPLE_RATE)
            if ex.clamped or b - a > L or b > len(wav):
                raise SystemExit(f"row {i}: the excerpt is clamped or does not fit")
            x = wav[a:b]
            n_ex = b - a
            span = (float(s["start"]) * 1000, float(s["end"]) * 1000)
            keep = tuple(int(round((t - ex.offset_ms) / 1000 * SAMPLE_RATE)) for t in span)
            noise = synth_noise(fits[track], L, site_seed(s["site_id"]))
            inputs = {"crop_s": compose(x, [keep], noise), "pad_s": compose(x, [(0, n_ex)], noise)}

            full = mfcc_frames(x).T[None]
            idx = ec.mfcc_idx(full.shape[-2], ex, *span)
            ec._check(mismatch, "mfcc", pooled("mfcc", full, idx, i), stored["mfcc"][i])
            for k, v in inputs.items():
                arrays["mfcc", k][i] = pooled("mfcc", mfcc_frames(v).T[None], idx, i)

            for e_i, rep in enumerate(ec.ENCODERS):
                norm = enc.ext[rep].input_norm(torch.from_numpy(x))
                full, ref = enc.encode(rep, torch.from_numpy(x), norm)
                n_ex_fr = enc.n_excerpt_frames(rep, n_ex)
                idx = enc.span_idx(rep, full.shape[-2], n_ex_fr, ex, *span)
                ec._check(mismatch, rep, pooled(rep, full, idx, i), stored[rep][i])
                for j, (k, v) in enumerate(inputs.items()):
                    frames, stats = enc.encode(rep, torch.from_numpy(v), norm)
                    gn[i, e_i, j] = ec.gn_measure(stats, ref)
                    idx = enc.span_idx(rep, frames.shape[-2], n_ex_fr, ex, *span)
                    arrays[rep, k][i] = pooled(rep, frames, idx, i)
            done += 1
        print(f"  {track}: {done:,} stops, {time.time() - t0:,.0f} s", flush=True)

    rows = np.array(sorted(fit))
    for a in arrays.values():
        a.flush()
        if not np.isfinite(a[rows]).all():
            raise SystemExit("a non-finite value in an encoded row")
    np.save(out / "groupnorm.npy", gn)
    (out / "site_ids.txt").write_text("".join(s["site_id"] + "\n" for s in stops))
    with (out / "noise-sources.tsv").open("w", newline="") as fh:
        w = csv.writer(fh, delimiter="\t", lineterminator="\n")
        w.writerow(["track", "source", "tracks_used", "pause_seconds", "n_intervals"])
        w.writerows(noise_rows)
    manifest = {
        "code_commit": commit, "checkpoint_revisions": enc.revisions,
        "stops_tsv_sha256": tsv_hash, "inventory_sha256": inv_hash,
        "context_ms": CONTEXT_MS, "sample_rate": SAMPLE_RATE, "L_samples": L,
        "ramp_samples": RAMP_SAMPLES, "seed_base": SEED_BASE,
        "fallback_tracks": [r[0] for r in noise_rows if r[1] != "track"],
        "frame_dtype": FRAME_DTYPE, "pooling": "mean", "inputs": list(INPUTS),
        "limit": args.limit, "n_encoded": done,
        "s_vs_stored": {rep: {"rows_differing": m[0], "max_abs_diff": m[1]}
                        for rep, m in mismatch.items()},
        "seconds": round(time.time() - t0),
    }
    (out / "extract-manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"encoded {done:,} stops in {manifest['seconds']:,} s -> {out}")
    for rep, m in mismatch.items():
        print(f"  full excerpt vs stored {rep}_s: {m[0]} of {done:,} rows differ, "
              f"max |diff| {m[1]:.3e}")
    return 1 if any(m[0] for m in mismatch.values()) else 0


if __name__ == "__main__":
    sys.exit(main())
