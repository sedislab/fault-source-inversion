"""One table across every evaluated corpus, reported the only way the numbers support: margin over the floor.

`hard_top1` alone is not comparable across corpora -- the floor moves, because it is a property of the candidate
set and the source distribution, not a constant. A method at 0.30 on a corpus whose `zz_constant` sits at 0.17 has
found less than a method at 0.30 where the floor is 0.06. Every row here therefore carries the floor it was
measured against and the margin over it.

    PYTHONPATH=. python scripts/paper/results_summary.py [--results <dir>] [--out <path.md>]
"""
import os, sys
from pathlib import Path
REPO = str(Path(__file__).resolve().parents[2])  # repository root (code)
ROOT = os.environ.get("FSI_ROOT", REPO)  # data/results root, see docs/CONFIGURATION.md
import argparse, glob, os
from pathlib import Path
import numpy as np
import pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument("--results", default=f"{ROOT}/results")
ap.add_argument("--out", default=f"{ROOT}/results/paper/SUMMARY.md")
ap.add_argument("--split", default="in_distribution", choices=["in_distribution", "DETECTED"])
args = ap.parse_args()

FLOOR = "zz_constant"


def load(path):
    d = pd.read_csv(path)
    if "hard_top1" not in d.columns or FLOOR not in set(d.get("localizer", [])):
        return None
    d["corpus"] = Path(path).parent.name
    return d


rows = [r for r in (load(p) for p in sorted(glob.glob(f"{args.results}/*/*_{args.split}.csv"))) if r is not None]
if not rows:
    raise SystemExit(f"no {args.split} tables with a {FLOOR} row under {args.results}")
df = pd.concat(rows, ignore_index=True)

out, per_corpus = [], []
for corpus, g in df.groupby("corpus"):
    floor = float(g.loc[g.localizer == FLOOR, "hard_top1"].iloc[0])
    chance = float(g["chance"].iloc[0])
    g = g.copy()
    g["over_floor"] = g["hard_top1"] - floor
    g = g.sort_values("hard_top1", ascending=False)
    best_other = g[~g.localizer.isin(["fsi", FLOOR, "zz_random", "zz_anti_energy", "largest_residual"])].iloc[0]
    fsi = g[g.localizer == "fsi"]
    fsi = fsi.iloc[0] if len(fsi) else None
    per_corpus.append(dict(
        corpus=corpus, candidates=int(round(1 / chance)), chance=round(chance, 3), floor=round(floor, 3),
        n_hard=int(g["n_hard"].iloc[0]), n_fault=int(g["n_fault"].iloc[0]),
        fsi_hard=None if fsi is None else round(float(fsi.hard_top1), 3),
        fsi_sd=None if fsi is None else round(float(fsi.hard_top1_sd), 3),
        fsi_over_floor=None if fsi is None else round(float(fsi.over_floor), 3),
        fsi_top1=None if fsi is None else round(float(fsi.top1), 3),
        best_other=f"{best_other.localizer} {best_other.hard_top1:.3f}",
        margin_over_best_other=None if fsi is None else round(float(fsi.hard_top1 - best_other.hard_top1), 3)))
    out.append(f"\n### {corpus} ({args.split}) — {int(round(1/chance))} candidates, chance {chance:.3f}, "
               f"floor {floor:.3f}\n")
    show = ["localizer", "top1", "top1_sd", "hard_top1", "hard_top1_sd", "over_floor", "w1g"]
    fam = sorted(c for c in g.columns if c.startswith("hard_top1_") and c != "hard_top1_sd")
    out.append(g[[c for c in show + fam if c in g.columns]].round(3).to_markdown(index=False))

summary = pd.DataFrame(per_corpus)
head = ["# FSI results summary", "",
        "`over_floor` = `hard_top1` minus `zz_constant` on the same episodes. It is the only column that supports",
        "a claim of superiority: a margin smaller than `hard_top1_sd` is not a result, and the floor differs",
        "between corpora so raw scores are not comparable across rows.", "",
        summary.to_markdown(index=False), ""]
Path(args.out).parent.mkdir(parents=True, exist_ok=True)
Path(args.out).write_text("\n".join(head + out))
print("\n".join(head))
print(f"\nwrote {args.out}")
