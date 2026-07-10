#!/usr/bin/env python
"""Option-pricing demo: Black-Scholes vs. Heston Monte-Carlo (with the vol smile).

Thin wrapper around :func:`stochastic_alpha.cli.heston_demo_main`; after
``pip install -e .`` you can equivalently run ``sa-heston-demo``.

Example
-------
    python scripts/calibrate_heston.py --spot 100 --maturity 1.0
"""

from __future__ import annotations

from stochastic_alpha.cli import heston_demo_main

if __name__ == "__main__":
    raise SystemExit(heston_demo_main())
