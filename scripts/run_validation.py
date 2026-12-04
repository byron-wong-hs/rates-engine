from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import brentq

from rates_engine import (
    YieldCurve,
    HullWhite,
    NormalSABR,
    TrinomialTree,
    bachelier_price,
)
ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = ROOT / "data" / "yield_curve.csv"
IMG_DIR = ROOT / "docs" / "images"

def main():
    IMG_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Load Yield Curve & Initialize Hull-White 1F + Trinomial Tree
    curve = YieldCurve.from_csv(DATA_PATH)
    hw = HullWhite(curve, a=0.10, sigma=0.01)
    tree = TrinomialTree(hw, T_max=6.0, n_steps=24)

    # 2. European Swaption: Jamshidian vs Trinomial Tree
    jam_px = hw.jamshidian_decomposition(1.0, 5.0, 0.03, freq=2, is_payer=True)
    tree_px = tree.swaption_price_tree(1.0, 5.0, 0.03, freq=2, is_payer=True)

    # 3. Callable Bond OAS & Bermudan Parity
    call_dates = np.arange(2.0, 6.0, 0.5)
    straight = tree.price_callable_bond_tree(6.0, 0.05, [], call_price=1.0, freq=2)
    callable_b = tree.price_callable_bond_tree(6.0, 0.05, call_dates, call_price=1.0, freq=2)
    bermudan = tree.price_bermudan_swaption_tree(6.0, call_dates, 0.05, freq=2, is_payer=False)
    oas = tree.solve_oas(0.985, 6.0, 0.05, call_dates, call_price=1.0, freq=2)

    # 4. Normal SABR Calibration & Breeden-Litzenberger Density
    F_1y5y, _, annuity = curve.fwd_swap_rate(1.0, 5.0, freq=2)
    offsets_bps = np.array([-200, -150, -100, -50, -25, 0, 25, 50, 100, 150, 200])
    mkt_strikes = F_1y5y + offsets_bps * 1e-4
    mkt_vols = np.array([107.2, 98.4, 90.3, 83.2, 80.2, 77.8, 76.1, 75.0, 74.7, 77.2, 82.1]) * 1e-4

    sabr = NormalSABR.calibrate(F_1y5y, mkt_strikes, T=1.0, target_vols=mkt_vols)
    k_dense = np.linspace(F_1y5y - 0.03, F_1y5y + 0.03, 301)
    vol_dense = sabr.sabr_vol(F_1y5y, k_dense, T=1.0)
    k_mid, density = sabr.implied_density(F_1y5y, T=1.0, k_grid=k_dense)

    # 5. ATM-Calibrated Hull-White vs SABR Comparison
    atm_target_px = bachelier_price(F_1y5y, F_1y5y, 1.0, mkt_vols[5], An=annuity, is_payer=True)
    sigma_hw_atm = brentq(
        lambda sig: HullWhite(curve, a=0.10, sigma=sig).jamshidian_decomposition(1.0, 5.0, F_1y5y, 2, True) - atm_target_px,
        1e-4, 0.20,
    )

    # Print Validation Summary
    print("=== Rates Quant Engine Validation Summary ===")
    print(f"1y5y Forward Swap Rate | {F_1y5y:.4%}")
    print(f"1y5y Swaption (K=3%)   | Jamshidian: {jam_px:.6f} | Tree: {tree_px:.6f} | Diff: {abs(jam_px - tree_px)*1e4:.2f} bps")
    print(f"6y Callable Parity     | Straight-Callable: {straight - callable_b:.6f} | Bermudan: {bermudan:.6f} | Diff: {abs((straight - callable_b) - bermudan):.2e}")
    print(f"6y Callable Bond OAS   | Market Px 0.985 -> OAS: {oas*1e4:.2f} bps")
    print(f"Normal SABR Calibrated | alpha={sabr.alpha*1e4:.2f} bps, rho={sabr.rho:.4f}, nu={sabr.nu:.4f}")
    print(f"Breeden-Litzenberger   | Min Density: {np.min(density):.6f} | Total Prob: {np.trapezoid(density, k_mid):.4f}")
    print(f"ATM-Calibrated HW Vol  | sigma={sigma_hw_atm*1e4:.2f} bps")

    # Plot 1: Bootstrapped Yield Curves
    plt.figure(figsize=(9, 5))
    plt.plot(curve.tenure_grid, curve.par_grid * 100, label="Par Curve")
    plt.plot(curve.tenure_grid, curve.zero_curve * 100, label="Zero Curve")
    plt.plot(curve.tenure_grid, curve.forward_curve * 100, label="6M Forward Curve", alpha=0.8)
    plt.title("Bootstrapped Term Structure (Cubic Spline)")
    plt.xlabel("Maturity (Years)")
    plt.ylabel("Yield (%)")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(IMG_DIR / "yield_curve.png", dpi=150)
    plt.close()

    # Plot 2: SABR Volatility Smile & Breeden-Litzenberger Density
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 4.8))

    ax1.plot(k_dense * 100, vol_dense * 1e4, label="SABR Fitted Smile", lw=2)
    ax1.scatter(mkt_strikes * 100, mkt_vols * 1e4, color="#c0392b", zorder=5, label="Market Quotes")
    ax1.axvline(F_1y5y * 100, color="black", ls=":", lw=1.2, label=f"F = {F_1y5y*100:.2f}%")
    ax1.set_title("1y5y Normal SABR Volatility Smile")
    ax1.set_xlabel("Strike K (%)")
    ax1.set_ylabel("Normal Implied Vol (bps)")
    ax1.legend()
    ax1.grid(True, alpha=0.3)

    ax2.plot(k_mid * 100, density, lw=2, label="Implied Density f(K)")
    ax2.fill_between(k_mid * 100, density, 0, alpha=0.2)
    ax2.axhline(0.0, color="#c0392b", ls="--", lw=1.2, label="Arbitrage Floor (f(K) >= 0)")
    ax2.axvline(F_1y5y * 100, color="black", ls=":", lw=1.2)
    ax2.set_title("Breeden-Litzenberger Implied Density")
    ax2.set_xlabel("Terminal Swap Rate K (%)")
    ax2.set_ylabel("Probability Density")
    ax2.legend()
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(IMG_DIR / "sabr_validation.png", dpi=150)
    plt.close()
    print(f"Saved plots to {IMG_DIR}")

if __name__ == "__main__":
    main()
