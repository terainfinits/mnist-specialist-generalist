"""Run one experiment preset from the command line (same code path as the notebooks).

    uv run python scripts/run.py --help                       # list presets
    uv run python scripts/run.py 01_fashion_cnn_full-pipeline --help
    uv run python scripts/run.py 01_fashion_cnn_full-pipeline --seed 1 --epochs 2 --wandb
    uv run python scripts/run.py 03_fashion_resnet18-resnet50 --smoke

On Colab:  !python scripts/run.py 01_fashion_cnn_full-pipeline --seed 1
Every Config field is a flag; results go to results/<run_name>/<timestamp>/.
"""

import tyro

from specgen.config import PRESETS
from specgen.pipeline import run_pipeline


def main() -> None:
    configs = {name: (cfg.run_name, cfg) for name, cfg in PRESETS.items()}
    cfg = tyro.extras.overridable_config_cli(configs, description="Specialist -> generalist Pareto pipeline")
    run_pipeline(cfg)


if __name__ == "__main__":
    main()
