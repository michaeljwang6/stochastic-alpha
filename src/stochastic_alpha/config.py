"""Project-wide configuration: paths, constants, and sensible defaults."""

from __future__ import annotations

import contextlib
from pathlib import Path

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
PACKAGE_ROOT: Path = Path(__file__).resolve().parent
PROJECT_ROOT: Path = PACKAGE_ROOT.parents[1]
DATA_DIR: Path = PROJECT_ROOT / "data"

# Keep import side-effect-free on read-only filesystems.
with contextlib.suppress(OSError):
    DATA_DIR.mkdir(parents=True, exist_ok=True)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
TRADING_DAYS: int = 252
DEFAULT_SEED: int = 212  # a nod to the course

# Default backtest assumptions (basis points of traded notional).
DEFAULT_COST_BPS: float = 1.0
DEFAULT_SLIPPAGE_BPS: float = 0.5

# Default z-score bands for the mean-reversion strategy.
DEFAULT_ENTRY_Z: float = 2.0
DEFAULT_EXIT_Z: float = 0.5
DEFAULT_ZSCORE_WINDOW: int = 60
