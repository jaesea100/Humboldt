#!/usr/bin/env python3
"""
train_relevance_gate.py — Phase 2 of PLAN_ml_relevance_gate_2026-07-06.md.

Trains + cross-validates a lightweight classifier over abstract embeddings to predict the ingest
LLM's YES/NO relevance verdict, as a replacement for the keyword substring include-gate (which the
2026-07-06 pilot showed barely discriminates mechanism-rich abstracts, and is ANTI-discriminative
for materials_science). Reads the labels logged by Phase 0 (`data/relevance_verdicts.sqlite`).

Runs fully locally: SPECTER2 (`embed_specter2_model.py`) and bge-large (`BAAI/bge-large-en-v1.5`)
are both cached; torch+MPS available. No network, no DeepSeek, no DB writes.

The decision gate (plan §Phase 2): the classifier's keep-rate discrimination (TPR − FPR on held-out
folds) must beat the keyword gate's by a real margin on every weak domain, AND be POSITIVE on
materials_science. This script reports that comparison directly.

Usage:
  venv/bin/python train_relevance_gate.py                       # all domains x both embeddings
  venv/bin/python train_relevance_gate.py --domain economics --embedding specter2
"""
import os
# Disable HF tokenizers fork-parallelism BEFORE importing torch/transformers — leaving it on
# deadlocks when a second SentenceTransformer/tokenizer is created in the same process (the hang
# that stalled the first backtest run at 8MB RSS for 55 min).
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
import sys
import time
import sqlite3
import argparse
import hashlib

import numpy as np

# Lazily-cached embedding models (loaded once, reused across all domain cells).
_BGE = None
_SPECTER2 = None
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score

LOG_PATH = os.getenv("PUZZLE_RELEVANCE_LOG_PATH",
                     os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                  "data", "relevance_verdicts.sqlite"))
CACHE_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "relevance_gate_cache")
PROGRESS_LOG = os.path.join(CACHE_DIR, "_progress.log")
WEAK_DOMAINS = ["economics", "materials_science", "mechanical_engineering"]


def _log(msg):
    """Timestamped, flushed heartbeat to stderr + a progress file so a live run is observable and a
    hang is distinguishable from an OOM-kill (the progress file simply stops growing on a kill)."""
    line = f"{time.strftime('%H:%M:%S')} {msg}"
    print(line, file=sys.stderr, flush=True)
    try:
        os.makedirs(CACHE_DIR, exist_ok=True)
        with open(PROGRESS_LOG, "a") as f:
            f.write(line + "\n")
    except Exception:
        pass

# Keyword-gate discrimination baseline the classifier must beat (MEASUREMENT_RESULTS_mechanism_
# keyword_gate_2026-07-06.md; keep%(mechanism-rich) − keep%(non-rich), as a fraction).
KEYWORD_BASELINE = {
    "economics": 0.113,
    "materials_science": -0.030,
    "mechanical_engineering": 0.102,
    "pooled": None,
}


def load_labels(domain):
    """Return (texts, y, paper_ids) for a domain ('pooled' = all weak domains). Dedup by paper_id,
    drop errored/default-pass rows (they carry no real verdict)."""
    con = sqlite3.connect(LOG_PATH)
    if domain == "pooled":
        rows = con.execute(
            "select paper_id, title, abstract, passed from relevance_verdicts "
            "where errored=0 and domain in (?,?,?)", WEAK_DOMAINS).fetchall()
    else:
        rows = con.execute(
            "select paper_id, title, abstract, passed from relevance_verdicts "
            "where errored=0 and domain=?", (domain,)).fetchall()
    con.close()
    seen, texts, y, pids = set(), [], [], []
    for pid, title, abstract, passed in rows:
        if pid in seen:
            continue
        seen.add(pid)
        texts.append(f"{title or ''}\n\n{abstract or ''}".strip())
        y.append(int(passed))
        pids.append(pid)
    return texts, np.array(y), pids


def embed(texts, which):
    """Embed texts with the chosen model, batched, cached to data/relevance_gate_cache/."""
    os.makedirs(CACHE_DIR, exist_ok=True)
    key = hashlib.sha1(("||".join(texts)).encode()).hexdigest()[:16]
    cache = os.path.join(CACHE_DIR, f"{which}_{key}.npy")
    if os.path.exists(cache):
        return np.load(cache)

    t0 = time.time()
    if which == "specter2":
        import embed_specter2_model as sp
        vecs = []
        for i in range(0, len(texts), 32):
            vecs.extend(sp.embed(texts[i:i + 32]))
            print(f"    specter2 {min(i + 32, len(texts))}/{len(texts)}", end="\r", file=sys.stderr)
        X = np.array(vecs, dtype=np.float32)
    elif which == "bge-large":
        global _BGE
        if _BGE is None:
            from sentence_transformers import SentenceTransformer
            # Force CPU: MPS deadlocks on this workload here (encode hangs at ~0% CPU). bge-large on
            # CPU is slower but reliable, and this is an offline one-shot backtest, not a hot path.
            _log(f"loading bge-large (cpu) …")
            _BGE = SentenceTransformer("BAAI/bge-large-en-v1.5", device="cpu")
            _log("bge-large loaded")
        # Manual small batches + per-batch heartbeat so progress is observable and a hang is
        # distinguishable from an OOM-kill (both previously looked identical from outside).
        bs, vecs = 16, []
        for i in range(0, len(texts), bs):
            vecs.extend(_BGE.encode(texts[i:i + bs], batch_size=bs,
                                    show_progress_bar=False, normalize_embeddings=True))
            done = min(i + bs, len(texts))
            rate = done / max(time.time() - t0, 1e-6)
            _log(f"    bge {done}/{len(texts)} ({rate:.0f} txt/s, {time.time() - t0:.0f}s)")
        X = np.array(vecs, dtype=np.float32)
    else:
        raise ValueError(f"unknown embedding {which}")
    print(f"    embedded {len(texts)} with {which} in {time.time() - t0:.1f}s        ", file=sys.stderr)
    np.save(cache, X)
    return X


def evaluate(domain, which, threshold=0.5, n_splits=5):
    texts, y, _ = load_labels(domain)
    n_pos, n_neg = int(y.sum()), int((y == 0).sum())
    _log(f"[{domain}/{which}] n={len(y)} pos={n_pos} neg={n_neg} — starting")
    if n_pos < n_splits or n_neg < n_splits:
        _log(f"[{domain}/{which}] skipped (too few of one class)")
        return {"domain": domain, "embedding": which, "n": len(y), "pos": n_pos, "neg": n_neg,
                "error": "too few of one class for CV"}

    cached = os.path.exists(os.path.join(CACHE_DIR, f"{which}_{hashlib.sha1(('||'.join(texts)).encode()).hexdigest()[:16]}.npy"))
    _log(f"[{domain}/{which}] embedding {len(texts)} texts" + (" (cached)" if cached else ""))
    X = embed(texts, which)
    _log(f"[{domain}/{which}] embedded, training {n_splits}-fold logistic regression")
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=0)
    oof = np.zeros(len(y), dtype=np.float64)
    for tr, te in skf.split(X, y):
        clf = LogisticRegression(class_weight="balanced", max_iter=2000, C=1.0)
        clf.fit(X[tr], y[tr])
        oof[te] = clf.predict_proba(X[te])[:, 1]

    keep = oof >= threshold                      # classifier "keeps" (predicts relevant)
    tpr = float(keep[y == 1].mean())             # keep-rate on true YES
    fpr = float(keep[y == 0].mean())             # keep-rate on true NO
    _log(f"[{domain}/{which}] DONE auc={roc_auc_score(y, oof):.3f} discr={tpr - fpr:+.3f}")
    return {
        "domain": domain, "embedding": which, "n": len(y), "pos": n_pos, "neg": n_neg,
        "auc": float(roc_auc_score(y, oof)),
        "tpr": tpr, "fpr": fpr,
        "discrimination": tpr - fpr,             # keep%(YES) − keep%(NO), apples-to-apples w/ keyword gate
        "rejection_rate": float((~keep).mean()), # fraction the gate would drop pre-LLM
        "error": None,
    }


def oof_scores(domain, which, n_splits=5):
    """Return (y, out-of-fold P(YES)) — cheap now that embeddings are cached."""
    texts, y, _ = load_labels(domain)
    X = embed(texts, which)
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=0)
    oof = np.zeros(len(y), dtype=np.float64)
    for tr, te in skf.split(X, y):
        clf = LogisticRegression(class_weight="balanced", max_iter=2000, C=1.0)
        clf.fit(X[tr], y[tr])
        oof[te] = clf.predict_proba(X[te])[:, 1]
    return y, oof


def threshold_curve(domain, which):
    """Per-domain precision/recall/rejection tradeoff across thresholds, from the OOF scores —
    so the Phase 3 threshold is picked from the curve, not a round number. Also reports the
    threshold that keeps ~95% of true-YES (recall≈0.95) and the one maximizing discrimination."""
    y, oof = oof_scores(domain, which)
    npos, nneg = int(y.sum()), int((y == 0).sum())
    print(f"\n── threshold curve: {domain} / {which}  (YES={npos} NO={nneg}) ──")
    print(f"  {'thr':>5}{'recall(TPR)':>12}{'precision':>11}{'FPR':>7}{'reject%':>9}{'discr':>8}")
    best_j, best = -1, None
    rec95 = None
    for thr in [0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]:
        keep = oof >= thr
        tp = int((keep & (y == 1)).sum()); fp = int((keep & (y == 0)).sum())
        recall = tp / npos if npos else 0.0
        precision = tp / (tp + fp) if (tp + fp) else 0.0
        fpr = fp / nneg if nneg else 0.0
        reject = float((~keep).mean())
        j = recall - fpr
        print(f"  {thr:>5.2f}{recall:>12.2f}{precision:>11.2f}{fpr:>7.2f}{reject:>9.2f}{j:>+8.3f}")
        if j > best_j:
            best_j, best = j, thr
    # finer scan for the recall≈0.95 operating point
    for thr in np.round(np.arange(0.05, 0.96, 0.01), 2):
        keep = oof >= thr
        recall = int((keep & (y == 1)).sum()) / npos if npos else 0.0
        if recall <= 0.95 and rec95 is None:
            fp = int((keep & (y == 0)).sum())
            rec95 = (float(thr), recall, float((~keep).mean()))
            break
    print(f"  → max-discrimination threshold ≈ {best} (J={best_j:+.3f})")
    if rec95:
        print(f"  → keep ~95% of true-YES at thr≈{rec95[0]:.2f} (recall {rec95[1]:.2f}, "
              f"rejects {rec95[2]:.0%} of candidates pre-LLM)")


def recall_target_threshold(y, oof, target_recall=0.95):
    """Lowest-rejection threshold that still keeps >= target_recall of true-YES (pre-LLM gate: recall
    is the priority, since the LLM re-confirms whatever passes and a false-negative is a lost paper)."""
    npos = int(y.sum())
    best = 0.0
    for thr in np.round(np.arange(0.01, 1.00, 0.01), 2):
        recall = int(((oof >= thr) & (y == 1)).sum()) / npos if npos else 0.0
        if recall >= target_recall:
            best = float(thr)
    return best


def save_models(out_dir, which, target_recall=0.95):
    """Fit a final classifier per domain on ALL its labels and persist it + its calibrated threshold,
    so Phase 3 can load a deployable gate. Threshold is the recall-target operating point from OOF."""
    import json
    import joblib
    os.makedirs(out_dir, exist_ok=True)
    manifest = {}
    for domain in WEAK_DOMAINS:
        texts, y, _ = load_labels(domain)
        X = embed(texts, which)
        y_oof, oof = oof_scores(domain, which)          # for threshold + reported CV metrics
        thr = recall_target_threshold(y_oof, oof, target_recall)
        clf = LogisticRegression(class_weight="balanced", max_iter=2000, C=1.0).fit(X, y)
        path = os.path.join(out_dir, f"{domain}_{which}.joblib")
        joblib.dump(clf, path)
        keep = oof >= thr
        manifest[domain] = {
            "model_file": os.path.basename(path), "embedding": which, "dim": int(X.shape[1]),
            "n": len(y), "pos": int(y.sum()), "neg": int((y == 0).sum()),
            "threshold": thr, "target_recall": target_recall,
            "cv_recall_at_threshold": round(float((keep & (y_oof == 1)).sum() / max(int(y_oof.sum()), 1)), 3),
            "cv_reject_rate_at_threshold": round(float((~keep).mean()), 3),
            "cv_auc": round(float(roc_auc_score(y_oof, oof)), 3),
            "trained_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        }
        _log(f"saved {domain}: thr={thr} recall={manifest[domain]['cv_recall_at_threshold']} "
             f"reject={manifest[domain]['cv_reject_rate_at_threshold']} auc={manifest[domain]['cv_auc']}")
    with open(os.path.join(out_dir, "manifest.json"), "w") as f:
        json.dump(manifest, f, indent=2)
    print(f"\nSaved {len(manifest)} models + manifest.json to {out_dir}/")
    return manifest


def render(results):
    print("\n" + "=" * 92)
    print("PHASE 2 — ML relevance-gate backtest (5-fold CV, LogisticRegression, class-balanced)")
    print("=" * 92)
    print(f"  {'domain':<24}{'embed':<10}{'n':>6}{'pos':>6}{'neg':>6}{'AUC':>7}"
          f"{'TPR':>7}{'FPR':>7}{'discr':>8}{'reject':>8}   vs keyword")
    for r in results:
        if r.get("error"):
            print(f"  {r['domain']:<24}{r['embedding']:<10}{r['n']:>6}{r['pos']:>6}{r['neg']:>6}"
                  f"   ── {r['error']}")
            continue
        base = KEYWORD_BASELINE.get(r["domain"])
        if base is None:
            verdict = "—"
        else:
            beats = r["discrimination"] > base and (r["domain"] != "materials_science" or r["discrimination"] > 0)
            verdict = f"{base:+.3f} {'✅BEATS' if beats else '❌'}"
        print(f"  {r['domain']:<24}{r['embedding']:<10}{r['n']:>6}{r['pos']:>6}{r['neg']:>6}"
              f"{r['auc']:>7.3f}{r['tpr']:>7.2f}{r['fpr']:>7.2f}{r['discrimination']:>+8.3f}"
              f"{r['rejection_rate']:>8.2f}   {verdict}")
    print("\n  discr = TPR − FPR = keep%(LLM-YES) − keep%(LLM-NO), directly comparable to the keyword")
    print("  gate's discrimination (econ +0.113, mech +0.102, materials −0.030). Gate to pass Phase 3:")
    print("  beat the keyword number on every weak domain AND be strictly positive on materials_science.\n")


def main():
    ap = argparse.ArgumentParser(description="Phase 2 ML relevance-gate trainer/backtest.")
    ap.add_argument("--domain", default="all", help="economics|materials_science|mechanical_engineering|pooled|all")
    ap.add_argument("--embedding", default="both", help="specter2|bge-large|both")
    ap.add_argument("--threshold", type=float, default=0.5)
    ap.add_argument("--curve", action="store_true",
                    help="print per-domain precision/recall/rejection threshold curve and exit")
    ap.add_argument("--save", metavar="DIR",
                    help="fit final per-domain models on all labels, save them + calibrated "
                         "thresholds to DIR, and exit")
    ap.add_argument("--target-recall", type=float, default=0.95,
                    help="recall target used to pick the saved per-domain threshold (default 0.95)")
    args = ap.parse_args()

    domains = WEAK_DOMAINS + ["pooled"] if args.domain == "all" else [args.domain]
    embeds = ["specter2", "bge-large"] if args.embedding == "both" else [args.embedding]

    if args.curve:
        for d in (WEAK_DOMAINS if args.domain == "all" else [args.domain]):
            for e in embeds:
                threshold_curve(d, e)
        return

    if args.save:
        which = embeds[0] if len(embeds) == 1 else "bge-large"
        save_models(args.save, which, target_recall=args.target_recall)
        return

    results = []
    for d in domains:
        for e in embeds:
            print(f"[{d} / {e}] …", file=sys.stderr)
            try:
                results.append(evaluate(d, e, threshold=args.threshold))
            except Exception as ex:
                # A missing optional dep (e.g. `adapters` for specter2) shouldn't kill the other arm.
                results.append({"domain": d, "embedding": e, "n": 0, "pos": 0, "neg": 0,
                                "error": f"{type(ex).__name__}: {ex}"})
    render(results)


if __name__ == "__main__":
    main()
