"""Tests for the OU process: simulation statistics and MLE recovery."""

from __future__ import annotations

import numpy as np

from stochastic_alpha.processes.ornstein_uhlenbeck import fit_ou_mle, simulate_ou


def test_simulate_ou_shape_and_start():
    paths = simulate_ou(
        0.0, kappa=1.0, theta=0.0, sigma=0.2, n_steps=100, n_paths=5, seed=1
    )
    assert paths.shape == (5, 101)
    assert np.allclose(paths[:, 0], 0.0)


def test_stationary_variance_matches_theory():
    # Long horizon, start at the mean: sample variance -> sigma^2 / (2 kappa).
    kappa, theta, sigma = 1.5, 0.0, 0.3
    paths = simulate_ou(
        theta,
        kappa=kappa,
        theta=theta,
        sigma=sigma,
        n_steps=20_000,
        T=200.0,
        n_paths=1,
        seed=7,
    )
    tail = paths[0, 5000:]  # drop burn-in
    theoretical_var = sigma**2 / (2 * kappa)
    assert np.isclose(tail.var(), theoretical_var, rtol=0.15)


def test_mle_recovers_parameters():
    kappa, theta, sigma = 2.0, 1.0, 0.5
    dt = 1.0 / 252
    path = simulate_ou(
        theta,
        kappa=kappa,
        theta=theta,
        sigma=sigma,
        n_steps=50_000,
        T=50_000 * dt,
        n_paths=1,
        seed=42,
    )[0]
    fit = fit_ou_mle(path, dt=dt)
    assert np.isclose(fit.kappa, kappa, rtol=0.2)
    assert np.isclose(fit.theta, theta, rtol=0.1)
    assert np.isclose(fit.sigma, sigma, rtol=0.1)
    # Half-life sanity: ln(2)/kappa.
    assert np.isclose(fit.half_life, np.log(2) / kappa, rtol=0.25)
