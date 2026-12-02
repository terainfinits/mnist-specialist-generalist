# mnist-specialist-generalist

Semi-supervised multi-task learning: small **specialists** (one binary model per class) are trained
on labeled data and produce **soft labels**. A larger **generalist** learns all 10 classes from those
soft labels on unlabeled multi-object canvases (Multi-Fashion-MNIST: 2–4 overlapping garments on
a 56×56 canvas). Both stages use **Pareto multi-objective optimisation**:

- **exploration**: PCGrad, MGDA (Frank-Wolfe), FAMO
- **expansion**: MINRES on Hessian-vector products (matrix-free second-order step + MGDA corrector)
  and midpoint-alpha variants
- **generalist refinement** (head-only, backbone-only, constrained trade-off) and front quality
  (hypervolume, ΔHV, IGD+), plus classification metrics on valid and test

## Repository layout

```
src/specgen/          the reusable package (all logic lives here)
  config.py           Config dataclass + PRESETS (one per experiment)
  data.py             Multi-Fashion-MNIST canvases, crops, specialist/generalist splits
  models.py           Specialist / Generalist (cnn | resnet18 | resnet50 backbones)
  losses.py, mtl.py   2- / 10-objective BCE; PCGrad, MGDA, FAMO, train step
  pareto/             explore.py, expand.py (MINRES, midpoints, pair rules), refine.py, evaluator.py (HV/IGD+)
  metrics.py          classification metrics (binary + multi-label)
  pipeline.py         stages: train_specialists → explore/expand/refine/evaluate_generalist
  mtl_ci.py           separate path: binary specialists → MTLNet, 95% CI + expand (experiment 09)
  tracking.py         run folders, config.json + git commit, CSV/JSON reports, optional W&B
experiments/          one notebook per experiment (thin: config + pipeline calls + plots)
scripts/              command-line entry points, the same code path as the notebooks
tests/                unit tests + tiny end-to-end smoke runs
archive/              original notebooks, unchanged (see archive/README.md)
results/, data/       created at run time (not in git)
```

## Experiments

| Notebook / preset | Original | What it tests |
|---|---|---|
| `01_fashion_cnn_full-pipeline` | 84 (+85, 86) | **Reference**: full pipeline, 5 expansion methods, generalist refinement, HV/IGD+ |
| `02_fashion_cnn_pair-famo-mgda-front` | 87 | Expansion pair = adjacent FAMO–MGDA on the front (effective alpha) |
| `03_fashion_resnet18-resnet50` | 88 | ResNet-18 specialists, ResNet-50 generalist |
| `04_fashion_cnn_midpoint-refinement` | 89 | Midpoint + MGDA/FAMO refinement |
| `05_fashion_cnn_minres-midpoint` | 90 | MINRES vs midpoint only (CNN) |
| `06_fashion_resnet18_minres-midpoint` | 91, 92 | MINRES vs midpoint (ResNet-18) |
| `07_fashion_cnn_single-pareto-class-to-generalist` | 94, 96 | Pareto study on one class (Sandal), plain teachers for the rest → generalist |
| `08_fashion_cnn_single-specialist` | 95, 97 | Pareto study on one specialist only |
| `09_fashion_mtl-ci-expand` | 99 | Binary specialists → MTLNet, CI 95% + expand inference |

All presets run the same reference algorithm (taken from notebook 84) with each original's
settings. The original notebooks are in `archive/nov-original/`.

## Setup

### Lab PC (Windows)

Run these once:

1. Install **uv**. Open *PowerShell* and paste:
   ```powershell
   powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
   ```
   Then close and reopen PowerShell.
2. Install [GitHub Desktop](https://desktop.github.com/), sign in, then
   *File → Clone repository* → `mnist-specialist-generalist`.
3. In PowerShell, go to the cloned folder (GitHub Desktop: *Repository → Open in Command Prompt*, or
   `cd` to it) and run:
   ```powershell
   nvidia-smi        # should list the GPU; if not, the NVIDIA driver is missing
   uv sync           # creates .venv with the exact package versions (CUDA build of PyTorch)
   ```

Every time after that:

```powershell
uv run jupyter lab
```

Open a notebook in `experiments/` and use *Run → Run All Cells*. The first cell prints whether the GPU
is in use. Results appear in `results/<experiment>/<date-time>/`.

> The PyTorch CUDA 12.6 build works with NVIDIA drivers from version 528 onward. For RTX 50-series
> GPUs, change the index URL in `pyproject.toml` to `.../whl/cu130` and run `uv lock`.

### Google Colab

Run these once:

1. Create a GitHub **fine-grained personal access token**: *Settings → Developer settings → Fine-grained
   tokens*. Limit it to this repository, give *Contents: Read-only*, and set an expiry date.
2. In Colab, open the key icon (Secrets) and add `GH_TOKEN` = the token. Turn on notebook access.

Each session:

1. *File → Open notebook → GitHub*, tick *Include private repos*, and pick a notebook from `experiments/`.
2. *Runtime → Change runtime type → GPU*.
3. Run the first cell. It clones the repo, installs the package, and mounts Google Drive. Results are
   saved to `MyDrive/specgen-results/`.

To run as a **script** on Colab (no notebook state; easy to loop over seeds), run the setup cell,
then in another cell:

```python
!cd /content/mnist-specialist-generalist && python scripts/run.py 01_fashion_cnn_full-pipeline --seed 1
!cd /content/mnist-specialist-generalist && python scripts/run.py --help
```

### Linux / WSL / macOS

```bash
uv sync
uv run jupyter lab
```

## Running experiments

In a notebook:

```python
from specgen.config import PRESETS
cfg = PRESETS["01_fashion_cnn_full-pipeline"].override(epochs=2, seed=1)  # typos raise an error
```

From the command line (every `Config` field is a flag):

```bash
uv run python scripts/run.py --help
uv run python scripts/run.py 01_fashion_cnn_full-pipeline --seed 1 --epochs 2
uv run python scripts/run.py 03_fashion_resnet18-resnet50 --smoke      # tiny end-to-end check
uv run python scripts/run_mtl_ci.py --method famo
```

Every run writes `results/<run_name>/<YYYYmmdd-HHMMSS>/`:

- `config.json`: every setting, the git commit and whether there were uncommitted changes
- `reports/`: the CSV and JSON reports (`specialists_pareto_all.csv`, `generalist_metrics.csv`, …)
- `figures/`: all plots as PNG
- `checkpoints/`: teacher models and the selected generalist

`SPECGEN_RESULTS=/some/folder` redirects results (the Colab cell points it at Drive).
`SPECGEN_SMOKE=1` turns every run into a tiny smoke run.

### Weights & Biases (optional)

Logging to Weights & Biases is optional. Run `uv run wandb login` once (on Colab, add `WANDB_API_KEY`
to Secrets), then set `wandb=True` (`--wandb` on the command line). Configs, metrics, report tables
and figures go to the `specgen` project, so runs from Colab and the lab PC show up in one place.

## Development

```bash
uv run pytest                 # unit tests + smoke runs (CPU, a few minutes)
uv run pytest tests/test_units.py   # fast unit tests only
uv run ruff check src scripts tests
uv run pre-commit install     # once per clone: lint Python files on commit
```

Notebook outputs are committed on purpose, so the results show on GitHub.

The challenge page is [CodaBench](https://www.codabench.org/competitions/18282/?secret_key=98709548-de7e-467d-85db-5d561397fa23#/pages-tab).
Data generation follows the idea of [MultiDigitMNIST](https://github.com/shaohua0116/MultiDigitMNIST).
