"""Task 3: cross-embodiment transfer of the amortized inverse h_psi.

Architectural precondition, checked at runtime rather than assumed: `AmortizedInverse` has NO parameter whose
shape depends on the node count. Its per-layer weights act on feature dimensions only (DenseGCN: Linear(in_dim,
out_dim) contracted against a dense normalized adjacency via einsum over node indices); eta/tau/mag_skip are
scalars; the operator G, the adjacency A_hat and the node features enter as INPUTS. Node-feature dim is 7 for
all four graphs and the synthetic residual field has 3 channels everywhere, so one h_psi can be evaluated on a
graph of a different size. The script asserts this by forward-passing a franka-trained model on crazyflie
(23 -> 7 nodes) before running anything.

Conditions, per held-out embodiment E, >=3 seeds:
  transfer      : h_psi trained on the OTHER three embodiments only, evaluated on E (never saw E)
  target_only   : h_psi trained on E alone (matched epochs) -- the (a) control
  pooled        : one h_psi trained on all four, evaluated on E ("one model serves many robots")
  zz_constant / zz_anti_energy / zz_random : the (b) floor
  largest_residual, direct_l1 : victim rule and E's own operator solved iteratively, for orientation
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
import torch.nn.functional as F

import synth_common as C
from fsi.localize.base import Localizer, Prediction
from fsi.models.inverse import AmortizedInverse, norm_adj, fidelity, _tensors
from fsi.metrics import evaluate_localization
from fsi.baselines import ConstantScore, AntiEnergy, RandomScore, LargestResidual, DirectSolve

OUT = Path(f"{ROOT}/results/paper/synthetic")
HIDDEN, LAYERS, EPOCHS, LR, BATCH, MAG_W, DEEP = 64, 10, 70, 2e-3, 128, 50.0, 0.3


class Pack:
    """Everything one embodiment contributes to a (possibly multi-embodiment) training run."""

    def __init__(self, name, graph, operator, episodes, device="cpu"):
        self.name, self.g, self.op = name, graph, operator
        self.A = torch.tensor(norm_adj(graph.adjacency()), device=device)
        self.nf = torch.tensor(graph.node_features(), device=device)
        R, Sm, Sup = _tensors(episodes, graph, device)
        self.R, self.Sm, self.Sup = R, Sm, Sup
        self.Gm, self.RC = fidelity(operator, R, device)
        self.fail = torch.tensor(graph.fail_nodes, device=device)
        self.pw = torch.tensor(max(1.0, graph.n / 3.0), device=device)
        self.N = R.shape[0]


def train_multi(packs, seed=0, epochs=EPOCHS, device="cpu", verbose=False):
    """One h_psi, minibatches drawn from every pack and globally shuffled so no embodiment dominates a step."""
    torch.manual_seed(seed)
    nf_dim = packs[0].nf.shape[1]
    r_dim = packs[0].R.shape[2]
    for p in packs:
        assert p.nf.shape[1] == nf_dim and p.R.shape[2] == r_dim, "feature dims must match across embodiments"
    model = AmortizedInverse(nf_dim, r_dim, HIDDEN, LAYERS).to(device).train()
    opt = torch.optim.Adam(model.parameters(), lr=LR)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)
    for ep in range(epochs):
        tasks = []
        for pi, p in enumerate(packs):
            perm = torch.randperm(p.N, device=device)
            tasks += [(pi, perm[i:i + BATCH]) for i in range(0, p.N, BATCH)]
        order = torch.randperm(len(tasks)).tolist()
        tot, cnt = 0.0, 0
        for t in order:
            pi, idx = tasks[t]
            p = packs[pi]
            sup_logit, s, iters = model(p.R[idx], p.Gm, p.RC[idx], p.A, p.nf)
            tgt = p.Sm[idx][:, p.fail]
            lsup = F.binary_cross_entropy_with_logits(sup_logit[:, p.fail], p.Sup[idx][:, p.fail], pos_weight=p.pw)
            lmag = ((s[:, p.fail] - tgt) ** 2).mean()
            ldeep = sum(((it[:, p.fail] - tgt) ** 2).mean() for it in iters[-3:]) / 3
            loss = lsup + MAG_W * lmag + DEEP * ldeep
            opt.zero_grad(); loss.backward(); opt.step()
            tot += float(loss) * len(idx); cnt += len(idx)
        sched.step()
        if verbose and ep % 20 == 0:
            print(f"    epoch {ep:3d} loss {tot / cnt:.4f}", flush=True)
    return model


class PretrainedFSI(Localizer):
    """FSILocalizer.predict, but over a model that was fit somewhere else (possibly on another robot)."""
    name = "fsi_pretrained"
    needs_operator = True

    def __init__(self, model, label="fsi_pretrained", device="cpu"):
        self.model, self.name, self.device = model, label, device

    def fit(self, episodes, graph, operator=None):
        return self

    @torch.no_grad()
    def predict(self, episode, graph, operator=None) -> Prediction:
        self.model.eval()
        r = episode.r if episode.r.ndim == 2 else episode.r[:, None]
        scale = np.linalg.norm(r[:, 0]) + 1e-6
        rt = torch.tensor((r / scale)[None].astype(np.float32), device=self.device)
        Gm, rc = fidelity(operator, rt, self.device)
        A = torch.tensor(norm_adj(graph.adjacency()), device=self.device)
        nf = torch.tensor(graph.node_features(), device=self.device)
        logit, s, _ = self.model(rt, Gm, rc, A, nf)
        return Prediction(scores=torch.sigmoid(logit)[0].cpu().numpy(),
                          magnitudes=s[0].cpu().numpy() * scale, meta={"kind": "pretrained_inverse"})


def check_size_agnostic(packs):
    """Train-free proof that a model built for one graph runs on another: shapes come from features, not n."""
    a, b = packs[0], packs[-1]
    m = AmortizedInverse(a.nf.shape[1], a.R.shape[2], HIDDEN, LAYERS).eval()
    with torch.no_grad():
        oa, _, _ = m(a.R[:2], a.Gm, a.RC[:2], a.A, a.nf)
        ob, _, _ = m(b.R[:2], b.Gm, b.RC[:2], b.A, b.nf)
    n_par = sum(p.numel() for p in m.parameters())
    print(f"  size-agnostic check: {a.name}(n={a.g.n}) -> out {tuple(oa.shape)}; "
          f"{b.name}(n={b.g.n}) -> out {tuple(ob.shape)}; params={n_par} (identical model)", flush=True)
    assert oa.shape[1] == a.g.n and ob.shape[1] == b.g.n
    return n_par


def score(loc, test, g, op, label, emb, cond, seed, rows, extra=None):
    t0 = time.time()
    preds = loc.predict_many(test, g, op)
    ms = 1000 * (time.time() - t0) / len(test)
    assert all(np.isfinite(p.scores).all() for p in preds), f"non-finite scores from {label}"
    m = evaluate_localization(preds, test, g, op)
    rows.append({"embodiment": emb, "condition": cond, "localizer": label, "seed": seed,
                 "hard_top1": m["hard_top1"], "top1": m["top1"], "hit@3": m["hit@3"], "w1g": m["w1g"],
                 "support_f1": m["support_f1"], "n_hard": m["n_hard"], "n_fault": m["n_fault"],
                 "n_candidates": int(round(1 / m["chance"])), "chance_top1": m["chance"],
                 "pred_ms": round(ms, 3), **(extra or {})})
    print(f"    {emb:10s} {cond:12s} seed{seed} hard_top1={m['hard_top1']:.3f} top1={m['top1']:.3f}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=list(C.SEEDS))
    ap.add_argument("--n-single", type=int, default=250)
    ap.add_argument("--n-double", type=int, default=120)
    ap.add_argument("--epochs", type=int, default=EPOCHS)
    ap.add_argument("--tag", default="")
    args = ap.parse_args()
    C.set_threads(8)
    OUT.mkdir(parents=True, exist_ok=True)

    packs, tests, graphs, ops = {}, {}, {}, {}
    for name in C.EMB:
        g, sysm, op = C.build_system(name)
        tr = C.make_train(sysm)
        rng = np.random.default_rng(11)
        tests[name] = C.make_test(sysm, rng, args.n_single, args.n_double)
        packs[name] = Pack(name, g, op, tr)
        graphs[name], ops[name] = g, op
        print(f"  {name}: n={g.n} cand={len(g.fail_nodes)} train={len(tr)} test={len(tests[name])}", flush=True)
    n_par = check_size_agnostic([packs[n] for n in C.EMB])

    rows = []
    # floors + orientation rows (deterministic apart from zz_random, which is scored once per seed)
    for name in C.EMB:
        for sd in args.seeds:
            for L in (ConstantScore(), AntiEnergy(), RandomScore(seed=sd), LargestResidual(),
                      DirectSolve(lam=0.03)):
                score(L, tests[name], graphs[name], ops[name], L.name, name, "reference", sd, rows,
                      {"train_embodiments": "none", "n_params": ""})

    for sd in args.seeds:
        t0 = time.time()
        pooled = train_multi([packs[n] for n in C.EMB], seed=sd, epochs=args.epochs)
        print(f"  pooled model seed{sd} trained in {time.time() - t0:.0f}s", flush=True)
        for name in C.EMB:
            score(PretrainedFSI(pooled, "fsi_pooled"), tests[name], graphs[name], ops[name], "fsi_pooled",
                  name, "pooled", sd, rows, {"train_embodiments": "+".join(C.EMB), "n_params": n_par})
        for name in C.EMB:
            src = [n for n in C.EMB if n != name]
            t0 = time.time()
            mt = train_multi([packs[n] for n in src], seed=sd, epochs=args.epochs)
            print(f"  transfer model (hold out {name}) seed{sd} trained in {time.time() - t0:.0f}s", flush=True)
            score(PretrainedFSI(mt, "fsi_transfer"), tests[name], graphs[name], ops[name], "fsi_transfer",
                  name, "transfer", sd, rows, {"train_embodiments": "+".join(src), "n_params": n_par})
            mo = train_multi([packs[name]], seed=sd, epochs=args.epochs)
            score(PretrainedFSI(mo, "fsi_target_only"), tests[name], graphs[name], ops[name], "fsi_target_only",
                  name, "target_only", sd, rows, {"train_embodiments": name, "n_params": n_par})
        pd.DataFrame(rows).to_csv(OUT / f"transfer_raw{args.tag}.csv", index=False)
    print("saved", OUT / f"transfer_raw{args.tag}.csv")


if __name__ == "__main__":
    main()
