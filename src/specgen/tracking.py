"""Run bookkeeping: device, operation counters, run folder, CSV/JSON reports, W&B mirror.

Every pipeline function receives a `RunContext` (conventionally named `rt`) instead of
reading notebook globals (`dev`, `CFG`, `WORK`, `REPORT_DIR`).
"""

from __future__ import annotations

import csv
import dataclasses
import json
import subprocess
import time
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

import torch

WORK_KEYS = (
    "loss_calls",
    "objective_values",
    "gradient_calls",
    "backward_calls",
    "hvp_calls",
    "optimizer_steps",
    "model_steps",
)


def _git_info() -> dict[str, Any]:
    root = Path(__file__).resolve().parents[2]
    try:
        commit = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=root, stderr=subprocess.DEVNULL, text=True
        ).strip()
        dirty = bool(
            subprocess.check_output(
                ["git", "status", "--porcelain", "--", "src", "scripts", "experiments"],
                cwd=root,
                stderr=subprocess.DEVNULL,
                text=True,
            ).strip()
        )
        return dict(git_commit=commit, git_dirty=dirty)
    except (OSError, subprocess.CalledProcessError):
        return dict(git_commit=None, git_dirty=None)


def _in_notebook() -> bool:
    try:
        from IPython import get_ipython

        shell = get_ipython()
        return shell is not None and shell.__class__.__name__ == "ZMQInteractiveShell"
    except ImportError:
        return False


def resolve_device(name: str) -> torch.device:
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(name)


def _jsonable(value):
    if dataclasses.is_dataclass(value):
        return dataclasses.asdict(value)
    if isinstance(value, Path):
        return str(value)
    if hasattr(value, "tolist"):
        return value.tolist()
    return str(value)


@dataclass
class RunContext:
    cfg: Any
    device: torch.device
    run_dir: Path
    show_plots: bool
    work: dict[str, int] = field(default_factory=lambda: dict.fromkeys(WORK_KEYS, 0))
    wandb_run: Any = None

    # ---- counters / timing (former WORK, sync_device, work_delta) --------------------
    def sync(self) -> None:
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)

    def work_delta(self, before: dict[str, int]) -> dict[str, int]:
        return {k: self.work[k] - before[k] for k in self.work}

    def timed(self, fn, *args, **kwargs):
        """Run fn and return (result, cost dict with seconds + counter deltas)."""
        before = self.work.copy()
        self.sync()
        start = time.perf_counter()
        result = fn(*args, **kwargs)
        self.sync()
        return result, dict(seconds=time.perf_counter() - start, **self.work_delta(before))

    # ---- outputs ---------------------------------------------------------------------
    def path(self, *parts: str) -> Path:
        p = self.run_dir.joinpath(*parts)
        p.parent.mkdir(parents=True, exist_ok=True)
        return p

    def save_rows(self, filename: str, rows: list[dict]) -> Path | None:
        """CSV with the union of keys (former save_rows); mirrored to W&B as a table."""
        if not rows:
            return None
        target = self.path("reports", filename)
        keys = list(dict.fromkeys(k for row in rows for k in row))
        with target.open("w", newline="", encoding="utf-8-sig") as f:
            writer = csv.DictWriter(f, fieldnames=keys)
            writer.writeheader()
            writer.writerows(rows)
        if self.wandb_run is not None:
            import wandb

            data = [
                [r.get(k) if isinstance(r.get(k), (int, float, str, bool, type(None))) else str(r.get(k)) for k in keys]
                for r in rows
            ]
            self.wandb_run.log({f"tables/{Path(filename).stem}": wandb.Table(columns=keys, data=data)})
        return target

    def save_json(self, filename: str, obj) -> Path:
        target = self.path("reports", filename)
        with target.open("w", encoding="utf-8") as f:
            json.dump(obj, f, indent=2, ensure_ascii=False, allow_nan=True, default=_jsonable)
        return target

    def save_figure(self, fig, name: str) -> None:
        import matplotlib.pyplot as plt

        fig.savefig(self.path("figures", f"{name}.png"), dpi=120, bbox_inches="tight")
        if self.wandb_run is not None:
            import wandb

            self.wandb_run.log({f"figures/{name}": wandb.Image(fig)})
        if self.show_plots:
            plt.show()
        else:
            plt.close(fig)

    def log(self, metrics: dict[str, Any]) -> None:
        if self.wandb_run is not None:
            self.wandb_run.log(metrics)

    def finish(self) -> None:
        if self.wandb_run is not None:
            self.wandb_run.finish()
            self.wandb_run = None


def start_run(cfg) -> RunContext:
    """Resolve the config, create results/<run_name>/<timestamp>/, write config.json."""
    cfg = cfg.resolved()
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    run_dir = Path(cfg.results_root) / cfg.run_name / stamp
    run_dir.mkdir(parents=True, exist_ok=True)
    device = resolve_device(cfg.device)
    show = _in_notebook() if cfg.show_plots is None else cfg.show_plots
    meta = dict(
        config=dataclasses.asdict(cfg), started=stamp, device=str(device), torch=torch.__version__, **_git_info()
    )
    (run_dir / "config.json").write_text(json.dumps(meta, indent=2, default=_jsonable), encoding="utf-8")
    rt = RunContext(cfg=cfg, device=device, run_dir=run_dir, show_plots=show)
    if cfg.wandb:
        import wandb

        rt.wandb_run = wandb.init(
            project=cfg.wandb_project, name=f"{cfg.run_name}/{stamp}", config=meta, dir=str(run_dir)
        )
    print(
        f"Run folder: {run_dir} | device: {device} | commit: {meta['git_commit']}"
        + (" (uncommitted changes)" if meta["git_dirty"] else "")
    )
    return rt
