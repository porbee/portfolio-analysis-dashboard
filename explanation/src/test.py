"""
plot_alpha_beta.py
==================
Scatter plot of daily portfolio vs. SPY returns for the market model

    r_portfolio = alpha + beta * r_SPY + epsilon

The figure shows:
    1. the scatter of daily observations,
    2. the fitted line  y = alpha + beta * x   (identical under OLS and HAC),
    3. a 95% confidence band around the line built from the HAC covariance,
    4. a slope triangle that makes beta (rise / run) visible,
    5. an inset zoom near the origin where the tiny daily alpha gap is visible,
    6. the dotted y = x line: what a perfect SPY clone (alpha=0, beta=1) does.

HAC (Newey-West) only changes the standard errors, not the fitted
coefficients, so the line is exactly the OLS line; only the shaded band
uses the robust covariance matrix.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import statsmodels.api as sm

TRADING_DAYS_PER_YEAR = 252
HAC_LAGS = 6  # same Newey-West lag as in the earlier results table


def fit_market_model(df: pd.DataFrame):
    """Regress portfolio returns on SPY with Newey-West (HAC) errors."""
    X = sm.add_constant(df[["SPY"]])
    return sm.OLS(df["portfolio_return"], X).fit(
        cov_type="HAC", cov_kwds={"maxlags": HAC_LAGS}
    )


def plot_alpha_beta(df: pd.DataFrame, res, zoom: float = 0.0008) -> plt.Figure:
    alpha = res.params["const"]
    beta = res.params["SPY"]
    cov = res.cov_params()  # Newey-West covariance of (alpha, beta)

    def fit_se(xx):
        """SE of the fitted line at xx, from the HAC covariance matrix."""
        return np.sqrt(
            cov.loc["const", "const"]
            + 2.0 * xx * cov.loc["const", "SPY"]
            + (xx ** 2) * cov.loc["SPY", "SPY"]
        )

    x = df["SPY"].to_numpy()
    y = df["portfolio_return"].to_numpy()
    fig, ax = plt.subplots(figsize=(9.5, 7))

    # -- 1) scatter + zero crosshair so the origin is easy to locate --------
    ax.scatter(x, y, s=14, alpha=0.5, color="steelblue", edgecolors="none", label="Daily observations")
    ax.axhline(0, color="lightgrey", lw=0.8, zorder=0)
    ax.axvline(0, color="lightgrey", lw=0.8, zorder=0)

    # -- 2) fitted line, extended slightly past the data ---------------------
    pad = 0.001
    xs = np.linspace(x.min() - pad, x.max() + pad, 200)
    ys = alpha + beta * xs
    ax.plot(xs, ys, color="crimson", lw=2, zorder=3,
            label=rf"$\hat y = {alpha:.5f} + {beta:.2f}\,x$")
    '''
    # -- 3) 95% CI band around the line, from the HAC covariance -------------
    ci = 1.96 * fit_se(xs)
    ax.fill_between(xs, ys - ci, ys + ci, color="crimson", alpha=0.15,
                    label="95% CI of the fitted line (HAC)")
    '''
    '''
    # -- 4) reference: a perfect SPY clone (alpha = 0, beta = 1) -------------
    ax.plot(xs, xs, ls=":", lw=1.5, color="grey", label=r"SPY clone: $y = x$")
    
    # -- 5) slope triangle: beta as rise / run --------------------------------
    run = 0.01                                # a 1% move in SPY
    x_tri = x.max() + 0.0015                  # placed on the line's extension
    y_base = alpha + beta * x_tri
    ax.plot([x_tri, x_tri + run], [y_base, y_base], color="black", lw=1.2)
    ax.plot([x_tri + run, x_tri + run],
            [y_base, y_base + beta * run], color="black", lw=1.2)
    ax.text(x_tri + run / 2, y_base, "run: 1% SPY move",
            ha="center", va="top", fontsize=8)
    ax.text(x_tri + run + 0.0006, y_base + beta * run / 2,
            f"rise: β × 1% ≈ {beta:.2f}%", va="center", fontsize=8)
    '''
    # -- 6) mark the intercept -------------------------------------------------
    ax.scatter([0.0], [alpha], color="darkgreen", zorder=5, s=30)
    ax.annotate(
        rf"$\alpha_{{daily}} = {alpha:.5f}$"
        + f"\n(~{(((1 + alpha) ** (TRADING_DAYS_PER_YEAR)) - 1):.3%} per year)",
        xy=(0.0, alpha), xytext=(-0.012, 0.015), fontsize=9, color="darkgreen",
        arrowprops=dict(arrowstyle="->", color="darkgreen"),
        bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="none", alpha=0.7),
    )

    # -- 7) inset zoom on the origin: where the alpha gap actually lives -------
    axins = ax.inset_axes([0.55, 0.06, 0.40, 0.36])
    zx = np.linspace(-zoom, zoom, 100)
    zy = alpha + beta * zx
    '''
    zci = 1.96 * fit_se(zx)
    axins.fill_between(zx, zy - zci, zy + zci, color="crimson", alpha=0.25)
    axins.plot(zx, zx, ls=":", color="grey", lw=1.2)      # SPY clone
    '''
    #axins.scatter([0.0], [alpha], color="darkgreen", zorder=5, s=30)
    axins.scatter(x, y, s=14, alpha=0.8, color="steelblue", edgecolors="none")
    axins.plot(zx, zy, color="crimson", lw=1.6)
    axins.axhline(0, color="grey", lw=0.8)
    axins.axvline(0, color="grey", lw=0.8)
    axins.annotate("", xy=(alpha/2, alpha/2), xytext=(0.0, alpha/2), arrowprops=dict(arrowstyle="]->", color="darkgreen", lw=1.6))
    axins.text(0.0001, alpha / 2, r"$\alpha$", color="darkgreen", va="center", fontsize=11)
    axins.set_xlim(-zoom, zoom)
    axins.set_ylim(-zoom, zoom)
    axins.set_title("Zoom on $x = 0$: the alpha gap", fontsize=9)
    axins.tick_params(labelsize=7)
    ax.indicate_inset_zoom(axins, edgecolor="grey")

    # -- cosmetics --------------------------------------------------------------
    #ax.set_xlim(x.min() - pad, x_tri + run + 0.004)  # room for the rise label
    ax.set_xlabel("Benchmark daily return")
    ax.set_ylabel("Portfolio daily return")
    ax.set_title(r"Market model: $R_p = \alpha + \beta \, R_{b} + \epsilon$")
    ax.legend(loc="upper left", fontsize=9, framealpha=0.9)
    fig.tight_layout()
    return fig


def main() -> None:
    df = pd.read_csv("sample_portfolio_returns.csv", parse_dates=["date"])
    res = fit_market_model(df)

    alpha = res.params["const"]
    lo, hi = res.conf_int().loc["const"]
    print(f"alpha (daily)       : {alpha:.6f}")
    print(f"alpha (annualized)  : {alpha * TRADING_DAYS_PER_YEAR:.4%}")
    print(f"beta                : {res.params['SPY']:.4f}")
    print(f"alpha HAC t-stat    : {res.tvalues['const']:.3f}")
    print(f"alpha 95% CI (daily): [{lo:.6f}, {hi:.6f}]")

    fig = plot_alpha_beta(df, res)
    fig.savefig("alpha_beta_scatter.png")
    plt.show()


if __name__ == "__main__":
    main()