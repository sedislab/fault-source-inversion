"""Full localizer comparison on the real embodiment topologies with synthetic propagation. This is the exact
harness the Isaac Lab data will flow through; here it validates the whole framework and gives a preliminary
results table. Writes per-embodiment tables + a combined summary + FSI conformal coverage to results/synthetic/."""
import os, sys
from pathlib import Path
REPO = str(Path(__file__).resolve().parents[1])  # repository root (code)
ROOT = os.environ.get("FSI_ROOT", REPO)  # data/results root, see docs/CONFIGURATION.md
import sys
from pathlib import Path
import numpy as np
import torch
torch.set_num_threads(8)
sys.path.insert(0, REPO)
from fsi.graph import EMBODIMENTS
from fsi.synth import SyntheticSystem
from fsi.baselines import (LargestResidual, DirectSolve, GDN, TranAD, GraphSL, RCD, AERCA,
                           ConstantScore, AntiEnergy, RandomScore)
from fsi.models import FSILocalizer, ConformalSupport
from fsi.eval import run_comparison, save_table
from fsi.eval.runner import fitted
from fsi.eval.stats import characterize, report_md
from fsi.metrics import evaluate_detection
import pandas as pd

OUT = Path(f"{ROOT}/results/synthetic")

def localizers():
    return [LargestResidual(), DirectSolve(lam=0.03), GDN(), TranAD(), RCD(), AERCA(), GraphSL(),
            FSILocalizer(epochs=70), ConstantScore(), AntiEnergy(), RandomScore()]

def dataset(sys, rng, n_single=250, n_double=120):
    tr = sys.dataset(200, 700, 280, seed=1, keep_series=True)
    te = [sys.sample(rng, 1, keep_series=True) for _ in range(n_single)]
    te += [sys.sample(rng, 2, keep_series=True) for _ in range(n_double)]
    heal = [sys.sample(rng, 0, keep_series=True) for _ in range(120)]
    return tr, te, heal

def main():
    summary = []
    for name, gf in EMBODIMENTS.items():
        g = gf(); sys_ = SyntheticSystem(g, seed=7)
        op = sys_.sweep_operator(reps=24)
        rng = np.random.default_rng(11)
        tr, te, heal = dataset(sys_, rng)
        print(f"\n=== {name} (n={g.n}, fail={len(g.fail_nodes)}, coherence={op.coherence():.2f}) ===")
        st = characterize(tr, g, op)
        (OUT / f"{name}_stats.md").parent.mkdir(parents=True, exist_ok=True)
        (OUT / f"{name}_stats.md").write_text(report_md(st, f"{name} dataset characterization"))
        print(f"  cause-victim gap={st['cause_victim_gap']:.2f} prop_hops={st['mean_propagation_hops']:.2f}")
        locs = localizers()
        df = run_comparison(locs, tr, te, g, op)
        det = evaluate_detection(te + heal, heal[:60], target_far=0.05)
        df["det_f1"] = det["f1"]; df["det_auprc"] = det["auprc"]
        save_table(df, OUT / name, title=f"Localization on {name} (synthetic propagation)")
        for _, row in df.iterrows():
            summary.append({"embodiment": name, **{k: row.get(k) for k in
                          ("localizer", "top1", "hard_top1", "w1g", "hit@3", "support_f1", "pred_ms")}})
        conf = ConformalSupport(fitted(locs, "fsi"), mode="crc", alpha=0.1,
                                group_by=lambda e: e.faults[0].fault_type if e.faults else "none").calibrate(
                                [x for x in tr if not x.is_healthy][:400], g, op)
        cov = conf.evaluate(te, g, op)
        print(f"  FSI conformal(crc, a=0.1): coverage={cov['coverage']:.3f} avg_set={cov['avg_set_size']:.2f}")
    pd.DataFrame(summary).to_csv(OUT / "summary.csv", index=False)
    piv = pd.DataFrame(summary).pivot_table(index="localizer", columns="embodiment", values="hard_top1")
    (OUT / "hard_top1_by_embodiment.md").write_text("# hard_top1 by embodiment\n\n" + piv.round(3).to_markdown())
    print("\nsaved to", OUT)

if __name__ == "__main__":
    main()
