#!/usr/bin/env python3
"""Communities over the four encoders' features, and the layer sweep.

EXPLORATORY, NOT REGISTERED. No predictions were written before these runs,
no probe is trained, retrained or tuned, and none of the span grid's
registration or results is touched. This extends kg/representation_communities.py
(the 10-30 run) with HuBERT base and WavLM base and adds a layer sweep
(Challenge 6, the community-sweep brief of 2026-12-02).

HOW TO RUN (from the repo root, in WSL; the tracked tree must be clean)
    .venv-app/bin/python kg/community_sweep.py run1
    .venv-app/bin/python kg/community_sweep.py sweep ENCODER     # one per encoder, in parallel
    .venv-app/bin/python kg/community_sweep.py merge
    Then kg/plot_community_sweep.py draws the figures. Needs what the 10-30
    script needs, plus HuBERT's and WavLM's span features under
    /data/embeddings/conv-spans-b378c303ca90/ (normalized input, as in the
    span grid's main results and as the stored wav2vec2-base features are).

RUN 1: THE FOUR ENCODERS AT THEIR BEST ɾ LAYER
    WavJEPA 3, wav2vec2-base 9, HuBERT 11, WavLM 12 and MFCC, best on ɾ in
    results/span-grid/conv-encoders-summary-20261124.txt. Every 10-30 setting
    is unchanged (representation_communities: K, K_SENSITIVITY, SEED,
    STABILITY_SEEDS, BOOT, TARGETS) and the word-bootstrap draws are generated
    the same way, so the WavJEPA, wav2vec2 and MFCC entries must equal the
    10-30 summary.json exactly; the run fails if they don't. Writes
    kg/communities/representation/summary-four-encoders.json and leaves the
    10-30 summary.json (read by kg/facts.py) alone.

RUN 2: THE LAYER SWEEP
    All 13 layers of each encoder on ɾ, k = 15 only: the seeded partition and
    stability seeds 1-20, each compared with every target by AMI; community
    count, modularity, ARI against the seeded partition. No k-sensitivity and
    no per-community intervals (run 1 has both). The four best layers repeat
    run 1, and merge checks they match it.

THE WORD-RESAMPLED AMI INTERVAL (both runs)
    For /t/-/d/ and speaker: over the fixed seeded partition, words (type_key)
    are drawn with replacement, all of a word's tokens kept, and the AMI is
    recomputed on the resampled tokens; AMI_BOOT draws, seed AMI_BOOT_SEED,
    the same draws for every representation and layer; 2.5-97.5 percentiles.
    It says how far an AMI of 0.007 moves when the words change. It is not a
    test and nothing is called by it. The Louvain seed is not resampled: that
    spread is the stability range.

THE BUCKEYE RULE
    Per-site rows stay in memory. The JSONs hold aggregates only: counts,
    AMI, ARI, modularity, intervals. No words, lemmas, site IDs, speaker codes
    or timestamps.
"""

from __future__ import annotations

import json
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import representation_communities as rc  # noqa: E402  (sets up the other paths)

import networkx as nx  # noqa: E402
from sklearn.metrics import adjusted_mutual_info_score, adjusted_rand_score  # noqa: E402

import build_communities as bc  # noqa: E402
import run_probes as rp  # noqa: E402

REPO = rc.REPO
OUT_DIR = REPO / "kg" / "communities" / "representation"
RUN1_OUT = OUT_DIR / "summary-four-encoders.json"
SWEEP_OUT = OUT_DIR / "layer-sweep.json"
PART = "layer-sweep-{}.part.json"          # merge removes these

FEATURES = {"wavjepa": rp.SPANS_DIR, "wav2vec2": rp.SPANS_DIR, "mfcc": rp.SPANS_DIR,
            "hubert": rp.CONV_SPANS_DIR, "wavlm": rp.CONV_SPANS_DIR}
BEST = {"wavjepa": 3, "wav2vec2": 9, "hubert": 11, "wavlm": 12, "mfcc": 0}
ENCODERS = ("wavjepa", "wav2vec2", "hubert", "wavlm")
N_LAYERS = 13
AMI_BOOT = 1_000
AMI_BOOT_SEED = 20261202     # the day this was run; not a registered seed
AMI_BOOT_TARGETS = ("label", "speaker")
EXPLORATORY = "not registered; no predictions written before the run; no probe trained, retrained or tuned"


def fail(msg: str) -> None:
    sys.exit(f"community_sweep: {msg}")


def code_commit() -> str:
    """HEAD, refused if a tracked file differs from it (outputs are untracked)."""
    if subprocess.run(["git", "diff", "--quiet", "HEAD", "--"], cwd=REPO).returncode:
        fail("tracked files differ from HEAD: commit the script before the run")
    return subprocess.run(["git", "rev-parse", "HEAD"], cwd=REPO, capture_output=True,
                          text=True, check=True).stdout.strip()


# ---------------------------------------------------------------------------

def setup():
    d = rp.SpanData()
    if (rp.CONV_SPANS_DIR / "site_ids.txt").read_text().split() != list(d.inv.site_id):
        fail(f"{rp.CONV_SPANS_DIR}/site_ids.txt is not in inventory order")
    sites = rc.grid_sites(d)
    if len(sites) != 10_334:
        fail(f"{len(sites):,} grid sites, not 10,334")
    targets = {t: sites[t].to_numpy() for t in rc.TARGETS if t != "site_phone"}
    targets["site_phone"] = rc.site_phone_partition(sites)
    return d, sites, targets


def features(rep: str, layer: int, sites) -> np.ndarray:
    """As rc.features, from this representation's directory and any layer."""
    X = np.load(rp.features_path(rep, rc.SPAN, FEATURES[rep]), mmap_mode="r")
    X = np.asarray(X[sites.idx.to_numpy(), layer], dtype=np.float64)
    if np.isnan(X).any():
        fail(f"{rep}_{rc.SPAN} layer {layer} has NaN rows among the grid's sites")
    sd = X.std(axis=0)
    return (X - X.mean(axis=0)) / np.where(sd > 0, sd, 1.0)


def word_resamples(word: np.ndarray) -> list[np.ndarray]:
    """AMI_BOOT token index sets, each from words drawn with replacement."""
    _, w = np.unique(word, return_inverse=True)
    order = np.argsort(w, kind="stable")
    tokens_of = np.split(order, np.cumsum(np.bincount(w))[:-1])
    rng = np.random.default_rng(AMI_BOOT_SEED)
    W = len(tokens_of)
    return [np.concatenate([tokens_of[j] for j in rng.integers(0, W, W)])
            for _ in range(AMI_BOOT)]


def ami_interval(membership: np.ndarray, targets: dict, resamples) -> dict:
    out = {}
    for t in AMI_BOOT_TARGETS:
        a = [adjusted_mutual_info_score(targets[t][i], membership[i]) for i in resamples]
        out[t] = [round(float(np.percentile(a, 2.5)), 4), round(float(np.percentile(a, 97.5)), 4)]
    return out


def stability(G: nx.Graph, seeded: np.ndarray, targets: dict) -> dict:
    """As in the 10-30 run: the spread over STABILITY_SEEDS."""
    stab = [rc.run(G, s) for s in rc.STABILITY_SEEDS]
    aris = [adjusted_rand_score(seeded, m) for m, *_ in stab]
    return {"seeds": f"{rc.STABILITY_SEEDS.start}-{rc.STABILITY_SEEDS.stop - 1}",
            "n_communities": sorted(Counter(c for *_, c in stab).items()),
            "modularity_min": round(min(q for _, q, _ in stab), 4),
            "modularity_max": round(max(q for _, q, _ in stab), 4),
            "ari_vs_seeded_min": round(min(aris), 3),
            "ari_vs_seeded_median": round(float(np.median(aris)), 3),
            "ami_range": {t: [min(a), max(a)] for t, a in zip(rc.TARGETS, zip(*(
                [round(float(adjusted_mutual_info_score(targets[t], m)), 4)
                 for t in rc.TARGETS] for m, *_ in stab)))}}


def sites_block(targets: dict) -> dict:
    is_d = targets["label"] == "d"
    words = Counter(targets["word"])
    n = len(is_d)
    return {"n": n, "n_d": int(is_d.sum()), "base_share_d": round(float(is_d.mean()), 4),
            "speakers": len(set(targets["speaker"])), "words": len(words),
            "lemmas": len(set(targets["lemma"])),
            "top5_word_share": round(sum(c for _, c in words.most_common(5)) / n, 4)}


def setup_block(layers) -> dict:
    return {"features": {r: str(FEATURES[r]) for r in FEATURES}, "input": "normalized",
            "span": rc.SPAN, "layers": layers,
            "standardize": "z-score per dimension over the grid's sites",
            "metric": "cosine", "k": rc.K,
            "graph": "undirected union of kNN edges, unweighted",
            "algorithm": "louvain (networkx " + nx.__version__ + ")",
            "resolution": bc.RESOLUTION, "seed": rc.SEED,
            "comparison": "adjusted mutual information (sklearn, arithmetic)",
            "ami_word_resampled": {"targets": list(AMI_BOOT_TARGETS), "unit": "type_key",
                                   "resamples": AMI_BOOT, "seed": AMI_BOOT_SEED,
                                   "partition": "the seeded one, fixed",
                                   "use": "scale only; nothing is called by it"}}


# ---------------------------------------------------------------------------
# Run 1
# ---------------------------------------------------------------------------

def run1() -> None:
    commit = code_commit()
    t0 = time.time()
    _, sites, targets = setup()
    is_d = targets["label"] == "d"
    base = float(is_d.mean())
    resamples = word_resamples(targets["word"])

    # The 10-30 word bootstrap, drawn exactly as rc.main draws it.
    rng = np.random.default_rng(rc.SEED)
    W = len(set(targets["word"]))
    draws = np.zeros((rc.BOOT, W))
    for b in range(rc.BOOT):
        draws[b] = np.bincount(rng.integers(0, W, W), minlength=W)

    reps, memberships, extra = {}, {}, {}
    for rep, layer in BEST.items():
        t1 = time.time()
        X = features(rep, layer, sites)
        widest = rc.neighbours(X, max(rc.K, *rc.K_SENSITIVITY))
        nbrs = {k: widest[:, :k] for k in (rc.K, *rc.K_SENSITIVITY)}
        G = rc.knn_graph(nbrs[rc.K])
        seeded, Q, nc = rc.run(G, rc.SEED)
        memberships[rep] = seeded
        sens = {}
        for k in rc.K_SENSITIVITY:
            m, q, c = rc.run(rc.knn_graph(nbrs[k]), rc.SEED)
            sens[str(k)] = {"n_communities": c, "modularity": round(q, 4),
                            "ari_vs_k15": round(float(adjusted_rand_score(seeded, m)), 3),
                            "ami": rc.compare(m, targets)}
        cs = rc.token_structure(seeded, targets["word"], is_d, draws)
        reps[rep] = {
            "layer": layer, "dims": X.shape[1],
            "graph": {"edges": G.number_of_edges(),
                      "max_degree": max(dg for _, dg in G.degree()),
                      "median_degree": float(np.median([dg for _, dg in G.degree()]))},
            "run": {"seed": rc.SEED, "n_communities": nc, "modularity": round(Q, 4)},
            "stability": stability(G, seeded, targets),
            "k_sensitivity": sens,
            "comparison": rc.compare(seeded, targets),
            "intervals": rc.interval_summary(cs, base),
            "communities": cs}
        extra[rep] = ami_interval(seeded, targets, resamples)
        r = reps[rep]
        print(f"{rep} L{layer}: {nc} communities, Q {Q:.4f}; ARI median "
              f"{r['stability']['ari_vs_seeded_median']}; AMI "
              + ", ".join(f"{t} {r['comparison'][t]}" for t in rc.TARGETS)
              + f"; word-resampled {extra[rep]}  [{time.time() - t1:.0f} s]", flush=True)

    old = json.loads(rc.OUT.read_text())["representations"]
    for rep in old:
        if json.loads(json.dumps(reps[rep])) != old[rep]:
            diff = [k for k in old[rep] if json.loads(json.dumps(reps[rep][k])) != old[rep][k]]
            fail(f"{rep} does not reproduce the 10-30 summary.json (differs in {diff})")
    print("the three 10-30 representations reproduce exactly")

    # Added after the check, so the 10-30 entries are compared as they were.
    for rep in reps:
        reps[rep]["ami_word_resampled_95"] = extra[rep]
    sp = rc.token_structure(targets["site_phone"], targets["word"], is_d, draws)
    summary = {
        "exploratory": EXPLORATORY,
        "code_commit": commit,
        "sites": sites_block(targets),
        "setup": {**setup_block(BEST), "k_sensitivity": list(rc.K_SENSITIVITY),
                  "comparison": "adjusted mutual information (sklearn, arithmetic); "
                                "Cramer's V plain and bias-corrected (Bergsma 2013) for /t/-/d/",
                  "word_bootstrap": {"unit": "type_key", "resamples": rc.BOOT, "seed": rc.SEED}},
        "reproduces_10_30": sorted(old),
        "representations": reps,
        "site_phone_reference": {"comparison": rc.compare(targets["site_phone"], targets),
                                 "intervals": rc.interval_summary(sp, base), "communities": sp},
        "label_ami_of_the_labels_themselves": {
            t: round(float(adjusted_mutual_info_score(targets["label"], targets[t])), 4)
            for t in ("vowel", "following", "pair", "speaker", "word", "lemma")},
        "ari_between_representations": {
            f"{a}-{b}": round(float(adjusted_rand_score(memberships[a], memberships[b])), 3)
            for i, a in enumerate(BEST) for b in list(BEST)[i + 1:]},
        "seconds": round(time.time() - t0),
    }
    RUN1_OUT.write_text(json.dumps(summary, indent=1) + "\n", encoding="utf-8", newline="\n")
    print(f"wrote {RUN1_OUT.relative_to(REPO)} in {time.time() - t0:.0f} s")


# ---------------------------------------------------------------------------
# Run 2
# ---------------------------------------------------------------------------

def sweep(encoder: str, layers) -> None:
    if encoder not in ENCODERS:
        fail(f"encoder must be one of {ENCODERS}")
    commit = code_commit()
    _, sites, targets = setup()
    resamples = word_resamples(targets["word"])
    out = OUT_DIR / PART.format(encoder)
    rows = {}
    for layer in layers:
        t1 = time.time()
        G = rc.knn_graph(rc.neighbours(features(encoder, layer, sites), rc.K))
        seeded, Q, nc = rc.run(G, rc.SEED)
        rows[str(layer)] = {
            "run": {"seed": rc.SEED, "n_communities": nc, "modularity": round(Q, 4)},
            "comparison": {t: round(float(adjusted_mutual_info_score(targets[t], seeded)), 4)
                           for t in rc.TARGETS},
            "stability": stability(G, seeded, targets),
            "ami_word_resampled_95": ami_interval(seeded, targets, resamples),
            "seconds": round(time.time() - t1)}
        r = rows[str(layer)]
        print(f"{encoder} L{layer}: {nc} communities; label {r['comparison']['label']} "
              f"speaker {r['comparison']['speaker']}; ARI median "
              f"{r['stability']['ari_vs_seeded_median']}  [{r['seconds']} s]", flush=True)
        # Written after every layer, so a stopped run keeps what it finished.
        out.write_text(json.dumps({"exploratory": EXPLORATORY, "code_commit": commit,
                                   "encoder": encoder, "layers": rows}, indent=1) + "\n",
                       encoding="utf-8", newline="\n")


def merge() -> None:
    run1_s = json.loads(RUN1_OUT.read_text())
    parts = {e: json.loads((OUT_DIR / PART.format(e)).read_text()) for e in ENCODERS}
    commits = {p["code_commit"] for p in parts.values()}
    if len(commits) != 1:
        fail(f"the parts come from different commits: {commits}")
    for e, p in parts.items():
        if sorted(map(int, p["layers"])) != list(range(N_LAYERS)):
            fail(f"{e}: layers {sorted(p['layers'])}, not 0-{N_LAYERS - 1}")
        best, r1 = p["layers"][str(BEST[e])], run1_s["representations"][e]
        for key in ("run", "comparison", "ami_word_resampled_95"):
            want = r1[key] if key != "comparison" else {t: r1[key][t] for t in rc.TARGETS}
            if best[key] != want:
                fail(f"{e} L{BEST[e]}: '{key}' differs from run 1")
        if best["stability"] != r1["stability"]:
            fail(f"{e} L{BEST[e]}: stability differs from run 1")
    mf = run1_s["representations"]["mfcc"]
    merged = {
        "exploratory": EXPLORATORY,
        "code_commit": commits.pop(),
        "sites": run1_s["sites"],
        "setup": {**setup_block({e: list(range(N_LAYERS)) for e in ENCODERS} | {"mfcc": [0]}),
                  "per_layer": "seeded partition and stability seeds 1-20; k = 15 only; "
                               "no k-sensitivity, no per-community intervals",
                  "best_layers_match_run_1": BEST},
        "encoders": {e: p["layers"] for e, p in parts.items()},
        "mfcc": {"run": mf["run"], "comparison": {t: mf["comparison"][t] for t in rc.TARGETS},
                 "stability": mf["stability"], "ami_word_resampled_95": mf["ami_word_resampled_95"]},
    }
    SWEEP_OUT.write_text(json.dumps(merged, indent=1) + "\n", encoding="utf-8", newline="\n")
    for e in ENCODERS:
        (OUT_DIR / PART.format(e)).unlink()
    print(f"wrote {SWEEP_OUT.relative_to(REPO)}; removed the parts")


def main() -> None:
    args = sys.argv[1:]
    if args[:1] == ["run1"]:
        run1()
    elif args[:1] == ["sweep"] and len(args) >= 2:
        layers = [int(x) for x in args[2].split(",")] if len(args) > 2 else range(N_LAYERS)
        sweep(args[1], layers)
    elif args == ["merge"]:
        merge()
    else:
        fail("usage: community_sweep.py run1 | sweep ENCODER [LAYERS] | merge")


if __name__ == "__main__":
    main()
