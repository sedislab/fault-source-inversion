"""Task 1 + 4: full localizer comparison per embodiment on synthetic propagation, headline metric hard_top1,
plus per-episode inference latency. Multi-seed (>=3) for every learned method.

Writes tidy rows to results/paper/synthetic/comparison_<emb>.csv (merged later into comparison.csv).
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

import synth_common as C
from fsi.eval import run_comparison
from fsi.eval.stats import characterize

OUT = Path(f"{ROOT}/results/paper/synthetic")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--emb", nargs="+", default=list(C.EMB))
    ap.add_argument("--seeds", type=int, nargs="+", default=list(C.SEEDS))
    ap.add_argument("--n-single", type=int, default=250)
    ap.add_argument("--n-double", type=int, default=120)
    ap.add_argument("--tag", default="")
    args = ap.parse_args()
    C.set_threads(8)
    OUT.mkdir(parents=True, exist_ok=True)

    for name in args.emb:
        t0 = time.time()
        g, sysm, op = C.build_system(name)
        rng = np.random.default_rng(11)
        tr = C.make_train(sysm)
        te = C.make_test(sysm, rng, args.n_single, args.n_double)
        st = characterize(tr, g, op)
        print(f"\n=== {name} n={g.n} fail={len(g.fail_nodes)} coherence={op.coherence():.3f} "
              f"gap={st['cause_victim_gap']:.3f} ===", flush=True)
        df = run_comparison(C.localizer_factories(), tr, te, g, op, seeds=tuple(args.seeds))
        df.insert(0, "embodiment", name)
        df["n_nodes"] = g.n
        df["n_candidates"] = len(g.fail_nodes)
        df["cause_victim_gap"] = round(float(st["cause_victim_gap"]), 4)
        df["operator_coherence"] = round(float(op.coherence()), 4)
        df["n_train"] = len(tr)
        df["n_test"] = len(te)
        df.to_csv(OUT / f"comparison_{name}{args.tag}.csv", index=False)
        print(f"  [{name}] {time.time() - t0:.0f}s -> comparison_{name}{args.tag}.csv", flush=True)


if __name__ == "__main__":
    main()
