"""specgen: semi-supervised specialist -> generalist multi-task learning with Pareto
exploration (PCGrad / MGDA / FAMO) and expansion (MINRES with Hessian-vector products, midpoint).

Reference implementation extracted from archive/nov-original/84_*.
"""

from .config import PRESETS, Config, MTLCIConfig
from .pipeline import run_pipeline
from .tracking import start_run

__all__ = ["Config", "MTLCIConfig", "PRESETS", "run_pipeline", "start_run"]
__version__ = "0.1.0"
