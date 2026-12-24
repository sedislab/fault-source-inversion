"""Shared setup for the paper's synthetic studies (synth_comparison, synth_multifault, synth_transfer).

`scripts/run_synthetic_benchmark.py` is the shorter single-seed run. The headline metric in both is `hard_top1`;
every table carries the degenerate zz_* reference rows so a margin can be read as a margin-over-floor.
"""
from __future__ import annotations
import os, sys
from pathlib import Path
REPO = str(Path(__file__).resolve().parents[2])  # repository root (code)
ROOT = os.environ.get("FSI_ROOT", REPO)  # data/results root, see docs/CONFIGURATION.md
import sys
import numpy as np
import torch

sys.path.insert(0, REPO)

from fsi.graph import EMBODIMENTS
from fsi.synth import SyntheticSystem
from fsi.baselines import (LargestResidual, DirectSolve, GDN, TranAD, GraphSL, RCD, AERCA,
                           ConstantScore, AntiEnergy, RandomScore)
from fsi.models import FSILocalizer, RBCLocalizer

EMB = ("franka", "anymal", "crazyflie", "vehicle")
SEEDS = (0, 1, 2)
SYS_SEED = 7
OP_REPS = 24


def localizer_factories():
    """Zero-arg factories (run_comparison re-instantiates per seed so no fit state leaks between seeds)."""
    return [
        LargestResidual,
        lambda: DirectSolve(lam=0.03),
        GDN,
        TranAD,
        RCD,
        AERCA,
        GraphSL,
        RBCLocalizer,
        lambda: FSILocalizer(epochs=70),
        ConstantScore,
        AntiEnergy,
        RandomScore,
    ]


def build_system(name: str):
    g = EMBODIMENTS[name]()
    sysm = SyntheticSystem(g, seed=SYS_SEED)
    op = sysm.sweep_operator(reps=OP_REPS)
    return g, sysm, op


def make_train(sysm, n_healthy=200, n_single=700, n_double=280, seed=1):
    return sysm.dataset(n_healthy, n_single, n_double, seed=seed, keep_series=True)


def make_test(sysm, rng, n_single=250, n_double=120):
    te = [sysm.sample(rng, 1, keep_series=True) for _ in range(n_single)]
    te += [sysm.sample(rng, 2, keep_series=True) for _ in range(n_double)]
    return te


def set_threads(t=8):
    torch.set_num_threads(t)
