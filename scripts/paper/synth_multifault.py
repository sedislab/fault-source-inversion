"""Task 2: multi-fault recovery as a function of k (k = 1, 2, 3).

The real Isaac Lab corpora are single-fault only (k_distribution {1: N}), so this synthetic benchmark is the only
place a k>=2 claim can be measured. Protocol: one training mixture containing healthy + k in {1,2,3}, then three
DISJOINT test sets, one per k. Every method is fit once per seed and then scored on all three test sets, so the
k-curve is a property of the test episodes and not of three different fits.

Headline metrics per k: support_f1 (top-|support| vs true support) and hard_top1 (top-1 restricted to episodes
where the loudest candidate is not a source). zz_* reference rows included at every k.
"""
from __future__ import annotations
import os, sys
from pathlib import Path
REPO = str(Path(__file__).resolve().parents[2])  # repository root (code)
ROOT = os.environ.get("FSI_ROOT", REPO)  # data/results root, see docs/CONFIGURATION.md
import argparse
import time
from pathlib import Path
import numpy as np
import pandas as pd
import torch

import synth_common as C
from fsi.metrics import evaluate_localization

OUT = Path(f"{ROOT}/results/paper/synthetic")
KS = (1, 2, 3)


def mixture(sysm, rng, n_healthy, per_k):
    eps = [sysm.sample(rng, 0, keep_series=True) for _ in range(n_healthy)]
    for k in KS:
        eps += [sysm.sample(rng, k, keep_series=True) for _ in range(per_k)]
    rng.shuffle(eps)
    return eps


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--emb", nargs="+", default=list(C.EMB))
    ap.add_argument("--seeds", type=int, nargs="+", default=list(C.SEEDS))
    ap.add_argument("--n-test", type=int, default=200)
    ap.add_argument("--per-k-train", type=int, default=330)
    ap.add_argument("--tag", default="")
    args = ap.parse_args()
    C.set_threads(8)
    OUT.mkdir(parents=True, exist_ok=True)

    rows = []
    for name in args.emb:
        g, sysm, op = C.build_system(name)
        nfail = len(g.fail_nodes)
        rng_tr = np.random.default_rng(101)
        tr = mixture(sysm, rng_tr, 200, args.per_k_train)
        rng_te = np.random.default_rng(202)
        tests = {k: [sysm.sample(rng_te, k, keep_series=True) for _ in range(args.n_test)] for k in KS}
        # A k-fault episode is only meaningful if the graph has >= k failable nodes; all four do (min 6).
        print(f"\n=== {name} n={g.n} cand={nfail} train={len(tr)} test/k={args.n_test} ===", flush=True)
        for spec in C.localizer_factories():
            per_seed = {k: [] for k in KS}
            lat = {k: [] for k in KS}
            lname, err = None, ""
            for sd in args.seeds:
                loc = spec() if callable(spec) else spec
                lname = lname or loc.name
                if hasattr(loc, "seed"):
                    loc.seed = sd
                torch.manual_seed(sd)
                np.random.seed(sd)
                try:
                    loc.fit(tr, g, op)
                    for k in KS:
                        t1 = time.time()
                        preds = loc.predict_many(tests[k], g, op)
                        lat[k].append(1000 * (time.time() - t1) / len(tests[k]))
                        bad = sum(1 for p in preds if not np.isfinite(p.scores).all())
                        if bad:
                            raise ValueError(f"non-finite scores on {bad}/{len(preds)}")
                        per_seed[k].append(evaluate_localization(preds, tests[k], g, op))
                except Exception as e:
                    err = f"{type(e).__name__}: {e}"[:140]
                    break
            for k in KS:
                runs = per_seed[k]
                row = {"embodiment": name, "localizer": lname, "k": k, "n_episodes": args.n_test,
                       "n_candidates": nfail, "chance_top1": round(1.0 / nfail, 4),
                       "n_seeds": len(runs), "error": err}
                if runs:
                    for m in ("support_f1", "hard_top1", "top1", "hit@3", "mrr", "w1g", "n_hard"):
                        vals = [r[m] for r in runs]
                        row[m] = float(np.mean(vals))
                        if m in ("support_f1", "hard_top1", "top1"):
                            row[f"{m}_sd"] = float(np.std(vals, ddof=1)) if len(vals) > 1 else float("nan")
                    row["n_hard"] = float(np.mean([r["n_hard"] for r in runs]))
                    row["pred_ms"] = round(float(np.mean(lat[k])), 3)
                rows.append(row)
            if err:
                print(f"  !! {lname:16s} FAILED {err}", flush=True)
            else:
                msg = "  ".join(f"k={k} F1={np.mean([r['support_f1'] for r in per_seed[k]]):.3f} "
                                f"hard={np.mean([r['hard_top1'] for r in per_seed[k]]):.3f}" for k in KS)
                print(f"  {lname:16s} {msg}", flush=True)
        pd.DataFrame(rows).to_csv(OUT / f"multifault{args.tag}.csv", index=False)
    print("saved", OUT / f"multifault{args.tag}.csv")


if __name__ == "__main__":
    main()
