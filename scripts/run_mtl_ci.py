"""Run the nov/99 experiment (binary specialists -> MTLNet -> 95% CI + expand).

uv run python scripts/run_mtl_ci.py --help
uv run python scripts/run_mtl_ci.py --method famo --gen-epochs 10 --wandb
"""

import tyro

from specgen.config import MTLCIConfig
from specgen.mtl_ci import run_mtl_ci


def main() -> None:
    run_mtl_ci(tyro.cli(MTLCIConfig, description="Specialists -> MTLNet with CI-based expand (nov/99)"))


if __name__ == "__main__":
    main()
