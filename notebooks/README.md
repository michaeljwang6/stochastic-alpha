# Notebooks

Narrative research notebooks that walk through the theory and reproduce the key
results. They are generated from [`build.py`](build.py) so they never drift from
the library API and stay clean in diffs.

```bash
python notebooks/build.py     # (re)generate the .ipynb files
jupyter lab                   # then open them
```

| Notebook | Topic |
| --- | --- |
| `00_overview.ipynb` | Map of the project |
| `01_brownian_and_ito.ipynb` | Brownian motion, GBM, Itô's lemma |
| `02_ou_mean_reversion.ipynb` | OU simulation + MLE parameter recovery |
| `03_cointegration_and_pairs_backtest.ipynb` | Flagship stat-arb, end to end |
| `04_black_scholes_and_heston.ipynb` | Martingale pricing + the vol smile |

Notebook 03 needs network access on first run to download free price data
(cached to `data/` afterwards).
