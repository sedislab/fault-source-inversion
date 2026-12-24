"""Merge the three synthetic-benchmark runs into the tidy deliverables in results/paper/synthetic/."""
from __future__ import annotations
import os, sys
from pathlib import Path
REPO = str(Path(__file__).resolve().parents[2])  # repository root (code)
ROOT = os.environ.get("FSI_ROOT", REPO)  # data/results root, see docs/CONFIGURATION.md
from pathlib import Path
import numpy as np
import pandas as pd

OUT = Path(f"{ROOT}/results/paper/synthetic")
EMB = ("franka", "anymal", "crazyflie", "vehicle")


def comparison():
    parts = []
    for e in EMB:
        p = OUT / f"comparison_{e}.csv"
        if p.exists():
            parts.append(pd.read_csv(p))
    if not parts:
        return None
    df = pd.concat(parts, ignore_index=True)
    df = df.rename(columns={"hit@3": "hit_at_3"})
    cols = ["embodiment", "localizer", "n_nodes", "n_candidates", "chance", "cause_victim_gap",
            "operator_coherence", "n_train", "n_test", "n_fault", "n_hard", "n_seeds",
            "hard_top1", "hard_top1_sd", "top1", "top1_sd", "hit_at_3", "mrr", "w1g", "support_f1",
            "fit_s", "pred_ms", "error"]
    df = df[[c for c in cols if c in df.columns]]
    floor = (df[df.localizer.str.startswith("zz_")].groupby("embodiment")["hard_top1"].max()
             .rename("zz_floor_hard_top1"))
    df = df.merge(floor, on="embodiment", how="left")
    df["hard_top1_over_floor"] = (df["hard_top1"] - df["zz_floor_hard_top1"]).round(4)
    df.to_csv(OUT / "comparison.csv", index=False)

    lat = df[["embodiment", "localizer", "n_nodes", "n_test", "n_seeds", "pred_ms", "fit_s"]].copy()
    lat = lat.rename(columns={"pred_ms": "pred_ms_per_episode", "fit_s": "fit_seconds"})
    lat["hz_equivalent"] = (1000.0 / lat["pred_ms_per_episode"]).round(1)
    lat.to_csv(OUT / "latency.csv", index=False)
    return df


def transfer():
    p = OUT / "transfer_raw.csv"
    if not p.exists():
        return None
    raw = pd.read_csv(p)
    raw = raw.rename(columns={"hit@3": "hit_at_3"})
    keys = ["embodiment", "condition", "localizer", "n_candidates", "chance_top1", "n_fault",
            "train_embodiments"]
    g = raw.groupby(keys, dropna=False)
    agg = g.agg(n_seeds=("seed", "nunique"),
                hard_top1=("hard_top1", "mean"), hard_top1_sd=("hard_top1", lambda x: x.std(ddof=1)),
                top1=("top1", "mean"), top1_sd=("top1", lambda x: x.std(ddof=1)),
                hit_at_3=("hit_at_3", "mean"), w1g=("w1g", "mean"),
                support_f1=("support_f1", "mean"), n_hard=("n_hard", "mean"),
                pred_ms=("pred_ms", "mean")).reset_index()
    floor = (agg[agg.localizer.str.startswith("zz_")].groupby("embodiment")["hard_top1"].max()
             .rename("zz_floor_hard_top1"))
    tgt = (agg[agg.condition == "target_only"].set_index("embodiment")["hard_top1"]
           .rename("target_only_hard_top1"))
    agg = agg.merge(floor, on="embodiment", how="left").merge(tgt, on="embodiment", how="left")
    agg["hard_top1_over_floor"] = (agg["hard_top1"] - agg["zz_floor_hard_top1"]).round(4)
    agg["retention_vs_target_only"] = (agg["hard_top1"] / agg["target_only_hard_top1"]).round(4)
    agg.to_csv(OUT / "transfer.csv", index=False)
    return agg


def multifault():
    p = OUT / "multifault.csv"
    if not p.exists():
        return None
    df = pd.read_csv(OUT / "multifault_raw.csv" if (OUT / "multifault_raw.csv").exists() else p)
    df = df.rename(columns={"hit@3": "hit_at_3"})
    df = df[[c for c in df.columns if not c.startswith("zz_floor_") and not c.endswith("_over_floor")]]  # safe to rerun
    for m in ("hard_top1", "support_f1"):
        fl = (df[df.localizer.str.startswith("zz_")].groupby(["embodiment", "k"])[m].max()
              .rename(f"zz_floor_{m}"))
        df = df.merge(fl, on=["embodiment", "k"], how="left")
        df[f"{m}_over_floor"] = (df[m] - df[f"zz_floor_{m}"]).round(4)
    df.to_csv(OUT / "multifault.csv", index=False)
    return df


if __name__ == "__main__":
    c = comparison(); t = transfer(); m = multifault()
    for nm, d in (("comparison", c), ("transfer", t), ("multifault", m)):
        print(f"== {nm} ==", "MISSING" if d is None else f"{len(d)} rows")
    if c is not None:
        piv = c.pivot_table(index="localizer", columns="embodiment", values="hard_top1")
        print(piv.round(3).to_string())
