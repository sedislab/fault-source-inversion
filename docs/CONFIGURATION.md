# Configuration

FSI has no configuration file and no machine-specific paths in its source. Everything that depends on where you run it comes from environment variables, and every one of them has a default that works on a laptop. This page lists them.

The rule of thumb is simple. If you only run the CPU tier (tests and the synthetic benchmark), you need none of this. If you evaluate on the released corpora, you need `FSI_ROOT` at most. If you run on a SLURM cluster or regenerate corpora in Isaac Lab, copy `cluster.env.example` to `cluster.env`, fill in your values, and `source cluster.env` before you start. Git ignores `cluster.env`, so your account names and paths stay on your machine.

## Where files go

`FSI_ROOT` is the one directory that holds everything FSI reads and writes. It defaults to the repository checkout, and every script resolves its default input and output paths under it:

| directory | contents | written by |
| --- | --- | --- |
| `$FSI_ROOT/raw/<corpus>` | raw Isaac Lab rollouts (`*.npz` shards and `manifest.json`) | `scripts/isaac/gen_*.py` |
| `$FSI_ROOT/data/<corpus>` | processed episodes, the operator `operator_G.npz`, `graph.json`, `characterization.md` | `scripts/build_embodiment.py` |
| `$FSI_ROOT/results/<corpus>` | per-corpus localization tables (`<tag>_in_distribution.csv`, `<tag>_DETECTED.csv`, ...) | `scripts/eval_embodiment.py` |
| `$FSI_ROOT/results/paper/` | ablation, detection, severity, identifiability, synthetic and summary outputs | `scripts/paper/*.py` |
| `$FSI_ROOT/results/synthetic/` | the synthetic benchmark tables | `scripts/run_synthetic_benchmark.py` |
| `$FSI_ROOT/figures/` | paper figures | `scripts/paper/fig_*.py` |
| `$FSI_ROOT/logs/slurm/` | generated sbatch scripts and job logs | `fsi.cluster.submit`, `scripts/paper/*.sbatch` |
| `$FSI_ROOT/scratch/` | temporary files, Isaac Lab runtime directories | several |

Raw rollouts and processed data run to tens of gigabytes. If your checkout sits on a small disk, either point `FSI_ROOT` at a larger one or keep the default and symlink the heavy directories (`raw`, `data`, `results`) to wherever you have space. The `.gitignore` excludes all of these directories, including when they are symlinks.

The code itself is always found relative to each script's own location, so `FSI_ROOT` can live anywhere without affecting imports. No `PYTHONPATH` setting is needed to run a script directly.

Run FSI from a checkout.

## Variables

| variable | used by | default | purpose |
| --- | --- | --- | --- |
| `FSI_ROOT` | every script, `fsi.paths` | the checkout | where data, results, logs and figures live |
| `FSI_PYTHON` | `scripts/paper/*.sbatch`, `ablation_submit.sh` | `python3` | the interpreter a batch job runs |
| `SBATCH_ACCOUNT`, `SBATCH_PARTITION` | `sbatch` itself, for `scripts/paper/*.sbatch` and `ablation_submit.sh` | none | the SLURM account and partition to bill; read natively by `sbatch`, so the job files carry no account names |
| `FSI_GPU_ACCOUNTS` | `fsi.cluster.submit` | none | comma-separated GPU accounts; the one with the best fairshare that still has hours is chosen |
| `FSI_CPU_ACCOUNT` | `fsi.cluster.submit` | none | the account for CPU jobs |
| `FSI_GPU_PARTITION`, `FSI_CPU_PARTITION` | `fsi.cluster.submit` | `gpu`, `cpu` | SLURM partitions |
| `FSI_ACCOUNTS_CMD` | `fsi.cluster.account_hours` | `accounts` | your site's tool that prints remaining hours per account; if it is missing, hours are simply not checked |
| `FSI_SCRATCH` | `fsi.cluster.submit` | `$FSI_ROOT/scratch` | where batch jobs put `TMPDIR` and caches |
| `FSI_ISAAC_SIF` | `run_in_container.sh`, `fsi.cluster.submit(container=True)` | required for Isaac Lab | path to your Isaac Lab 2.3.x Apptainer image |
| `FSI_ISAAC_RT` | `run_in_container.sh` | `$FSI_ROOT/scratch/isaac_rt` | writable Kit cache, data, log and home directories |
| `FSI_ISAAC_HOME_TEMPLATE` | `run_in_container.sh` | none | a pre-populated container home copied in on first run |
| `FSI_ISAAC_ENV_SH` | `fsi.cluster.submit` | none | a site script sourced at the start of each job |
| `FSI_APPTAINER_BINDS` | `run_in_container.sh`, `fsi.cluster.submit` | none | extra `-B` bind mounts, comma separated; needed when `FSI_ROOT` or its symlinks point outside the checkout |

`fsi.cluster.submit` refuses to run without an account and says which variable to set, rather than falling back to a guess.

## Keeping your configuration private

Account names, allocation identifiers and cluster paths belong in `cluster.env`, never in a committed file. Before you push, `git status` should not list `cluster.env`, and `git grep` for your cluster username should return nothing.
