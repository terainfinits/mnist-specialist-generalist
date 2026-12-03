# mnist-specialist-generalist

make python notebook
using dataset multimnist handwritten digit like in https://github.com/shaohua0116/MultiDigitMNIST with many small digit as multi task learning 
use mnist handwritten digit as specialist with give padding so the size digit almost the same with multimnist for specialist resnet18
use multimnist for learning generalist resnet50
context semisupervised so use soft labeling from specialist and make it the label for generalist like in transfer learning and knowledge distillation
use pareto exploration and pareto  expand to specialist and generalist pcgrad or mgda or famo

https://www.codabench.org/competitions/18282/?secret_key=98709548-de7e-467d-85db-5d561397fa23#/pages-tab

## Setup

Windows (PowerShell):

```powershell
powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
git clone https://github.com/terainfinits/mnist-specialist-generalist.git
cd mnist-specialist-generalist
uv sync
uv run jupyter lab
```

atau jika satu-satu
```powershell
powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
```
```
git clone https://github.com/terainfinits/mnist-specialist-generalist.git
```
```
cd mnist-specialist-generalist
```
```
uv sync
```
```
uv run jupyter lab
```

Ubuntu / WSL:

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
git clone https://github.com/terainfinits/mnist-specialist-generalist.git
cd mnist-specialist-generalist
uv sync
uv run jupyter lab
```

Optional, Weights & Biases logging (then pass `wandb=True` in a notebook config or `--wandb` to a script):

```bash
uv run wandb login
```

Optional, dev tools (tests, lint, pre-commit hook):

```bash
uv run pytest
uv run ruff check src scripts tests
uv run pre-commit install
```

## Old notebooks map

| Old (`archive/nov-original/`) | New (`experiments/`) |
|---|---|
| 84, 85, 86 | `01_fashion_cnn_full-pipeline` |
| 87 | `02_fashion_cnn_pair-famo-mgda-front` |
| 88 | `03_fashion_resnet18-resnet50` |
| 89 | `04_fashion_cnn_midpoint-refinement` |
| 90 | `05_fashion_cnn_minres-midpoint` |
| 91, 92 | `06_fashion_resnet18_minres-midpoint` |
| 94, 96 | `07_fashion_cnn_single-pareto-class-to-generalist` |
| 95, 97, 98 | `08_fashion_cnn_single-specialist` |
| 99 | `09_fashion_mtl-ci-expand` |

Root and `okt-22/` notebooks are in `archive/mnist-early/` and `archive/okt-22/` (not rebuilt as of now).
