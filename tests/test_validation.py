from pathlib import Path
import numpy as np
import pytest

from rates_engine import (
    YieldCurve,
    HullWhite,
    NormalSABR,
    TrinomialTree,
)
DATA_PATH = Path(__file__).resolve().parent.parent / "data" / "yield_curve.csv"

@pytest.fixture(scope="module")
def curve():
    return YieldCurve.from_csv(DATA_PATH)

@pytest.fixture(scope="module")
def hw_model(curve):
    return HullWhite(curve, a=0.10, sigma=0.01)

def test_bootstrap_reprices_par_bonds(curve):
    """Bootstrapped discount factors must reprice every par bond to 1.0."""
    for i in range(len(curve.tenure_grid)):
        coupon = curve.par_grid[i] / 2.0
        pv = np.sum(curve.disc[: i + 1] * coupon) + curve.disc[i]
        assert abs(pv - 1.0) < 1e-12

def test_mc_recovers_zero_curve(curve, hw_model):
    """Monte Carlo short-rate simulation must recover the bootstrapped zero curve."""
    t_max = min(float(curve.hw_tenure[-1]), 10.0)
    n_semi = int(round(t_max * 2))
    sim_grid = np.linspace(0.0, t_max, int(t_max * 52) + 1)

    rates = hw_model.simulate_hw(sim_grid, sims=5000, seed=42)
    dt_vec = np.diff(sim_grid)
    cum_int = np.cumsum(0.5 * (rates[:, :-1] + rates[:, 1:]) * dt_vec, axis=1)

    mc_disc = np.mean(np.exp(-cum_int[:, 25::26]), axis=0)[:n_semi]
    tenors = curve.tenure_grid[:n_semi]
    mc_zero = (mc_disc ** (-1.0 / (2.0 * tenors)) - 1.0) * 2.0
    max_err = float(np.max(np.abs(mc_zero - curve.zero_curve[:n_semi])))

    assert max_err < 2.0e-3  # < 20 bps across 10Y with 5,000 paths

def test_tree_matches_jamshidian_european_swaption(hw_model):
    """Trinomial tree European swaption must match Jamshidian analytical price."""
    tree = TrinomialTree(hw_model, T_max=6.0, n_steps=24)
    jam_px = hw_model.jamshidian_decomposition(1.0, 5.0, 0.03, freq=2, is_payer=True)
    tree_px = tree.swaption_price_tree(1.0, 5.0, 0.03, freq=2, is_payer=True)

    assert abs(jam_px - tree_px) < 5e-4

def test_bermudan_callable_bond_parity(hw_model):
    """Straight bond - Callable bond must equal Receiver Bermudan swaption value."""
    tree = TrinomialTree(hw_model, T_max=6.0, n_steps=12)
    call_dates = np.arange(2.0, 6.0, 0.5)

    straight = tree.price_callable_bond_tree(6.0, 0.05, [], call_price=1.0, freq=2)
    callable_b = tree.price_callable_bond_tree(6.0, 0.05, call_dates, call_price=1.0, freq=2)
    bermudan = tree.price_bermudan_swaption_tree(6.0, call_dates, 0.05, freq=2, is_payer=False)

    assert abs((straight - callable_b) - bermudan) < 1e-10

def test_sabr_calibration_and_arbitrage_free_density(curve):
    """Calibrated Normal SABR must fit the smile with non-negative Breeden-Litzenberger density."""
    F, _, _ = curve.fwd_swap_rate(1.0, 5.0, freq=2)
    offsets_bps = np.array([-200, -150, -100, -50, -25, 0, 25, 50, 100, 150, 200])
    strikes = F + offsets_bps * 1e-4
    mkt_vols = np.array([107.2, 98.4, 90.3, 83.2, 80.2, 77.8, 76.1, 75.0, 74.7, 77.2, 82.1]) * 1e-4

    sabr = NormalSABR.calibrate(F, strikes, T=1.0, target_vols=mkt_vols)
    fitted = sabr.sabr_vol(F, strikes, T=1.0)
    max_vol_err_bps = float(np.max(np.abs(fitted - mkt_vols)) * 1e4)
    assert max_vol_err_bps < 1.0  # < 1 bp fit error

    k_dense = np.linspace(F - 0.03, F + 0.03, 301)
    k_mid, density = sabr.implied_density(F, T=1.0, k_grid=k_dense)
    assert float(np.min(density)) >= -1e-6
    total_prob = float(np.trapezoid(density, k_mid))
    assert abs(total_prob - 1.0) < 0.02
