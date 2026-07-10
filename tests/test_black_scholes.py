"""Tests for Black-Scholes pricing: parity, known values, and IV inversion."""

from __future__ import annotations

import numpy as np
import pytest

pytest.importorskip("scipy")

from stochastic_alpha.pricing.black_scholes import bs_price, implied_vol  # noqa: E402


def test_put_call_parity():
    S, K, T, r, sigma, q = 100.0, 95.0, 0.75, 0.03, 0.25, 0.01
    call = bs_price(S, K, T, r, sigma, q, "call")
    put = bs_price(S, K, T, r, sigma, q, "put")
    lhs = call - put
    rhs = S * np.exp(-q * T) - K * np.exp(-r * T)
    assert np.isclose(lhs, rhs, atol=1e-8)


def test_known_atm_value():
    # Standard textbook benchmark.
    price = bs_price(100.0, 100.0, 1.0, 0.05, 0.20, 0.0, "call")
    assert np.isclose(price, 10.4506, atol=1e-3)


def test_implied_vol_roundtrip():
    S, K, T, r, sigma = 100.0, 105.0, 0.5, 0.02, 0.30
    price = bs_price(S, K, T, r, sigma, option="call")
    iv = implied_vol(price, S, K, T, r, option="call")
    assert np.isclose(iv, sigma, atol=1e-4)
