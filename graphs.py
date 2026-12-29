import numpy as np
import pandas as pd
import plotly.graph_objects as go

from calculations import growth_index, drawdown_path, calculate_all

def layout(title: str) -> dict:
    return dict(template="plotly_dark", height=340, hovermode="x unified", 
                margin=dict(l=50, r=20, t=44, b=40),
                font=dict(family="Inter, 'Segoe UI'"),
                title=dict(text=title, font=dict(size=15, color="#e2e8f0"), x=0.01, xanchor="left"),
                legend=dict(orientation="h", yanchor="bottom", xanchor="right", y=1.0, x=1.0))

def plot_equity_growth(results: dict) -> str:
    portfolio = growth_index(results["returns"]["portfolio_return"])
    benchmark = growth_index(results["returns"]["SPY"])
    
    fig = go.Figure()
    fig.add_trace(go.Scatter(x = results["returns"]["date"], y = portfolio, name = "Portfolio Value", 
                             line=dict(color="rgba(74, 222, 128, 1.0)", width=2.2), fill="tozeroy", 
                             fillcolor="rgba(74, 222, 128, 0.1)"))
    fig.add_trace(go.Scatter(x = results["returns"]["date"], y = benchmark, name = "Benchmark Value", line_width=1.8))
    fig.update_layout(layout("Growth of 1$"))
    fig.update_yaxes(tickprefix="$")
    return fig.to_html(full_html = False, include_plotlyjs = False, config = {"displayModeBar": False, "responsive": True}, div_id = "chart-eq_growth")

def plot_drawdown_path(results: dict) -> str:
    ddp: pd.Series[np.float64] = drawdown_path(growth_index(results["returns"]["portfolio_return"]), drawdown_series=True) * 100
    
    fig = go.Figure()
    fig.add_trace(go.Scatter(x = results["returns"]["date"], y = ddp, name = "Drawdown", line=dict(color="rgba(248, 113, 113, 1.0)", width=1.4),
                             fill="tozeroy", fillcolor="rgba(248, 113, 113, 0.1)"))
    fig.update_layout(layout("Drawdown Magnitude"))
    fig.update_yaxes(ticksuffix="%")
    return fig.to_html(full_html = False, include_plotlyjs = False, config = {"displayModeBar": False, "responsive": True}, div_id = "chart-ddp")

def plot_rolling_sharpe(results: dict) -> str:
    rsh: pd.Series[np.float64] = results["rolling_sharpe"]
    
    fig = go.Figure()
    fig.add_trace(go.Scatter(x = results["returns"]["date"], y = rsh, name = "Sharpe", line=dict(color="rgba(251, 191, 36, 1.0)", width=1.8),
                            fill="tozeroy", fillcolor="rgba(251, 191, 36, 0.1)"))
    fig.add_hline(y=1.0, line=dict(color="rgba(148, 163, 184, 0.4)", width=1, dash="dash"))
    fig.update_layout(layout("Rolling Sharpe"))
    return fig.to_html(full_html = False, include_plotlyjs = False, config = {"displayModeBar": False, "responsive": True}, div_id = "chart-rolling_sh")

def plot_fama_french_loadings(results: dict) -> str:
    ffl = results["regressions"]["ff5"]["base"]
    loadings = {l: [ffl[l]['loading'], ffl[l]['p_value'], ffl[l]['t_stat']] for l in ffl if l.startswith("Beta ")}
    
    factor_names = [l for l in loadings]
    betas = [loadings[l][0] for l in loadings]
    opacity = [1.0 if loadings[l][1] < 0.05 else 0.35 for l in loadings]
    
    fig = go.Figure()
    fig.add_trace(go.Bar(x = factor_names, y = betas, name = "Sharpe", 
                         marker=dict(color=["#60a5fa", "#4ade80", "#fbbf24", "#c084fc", "#f472b6"], opacity=opacity),
                         text=[f"{v:+.2f}" for v in betas], textposition="outside",
                         hovertext=[f"t={loadings[l][2]:.2f}, p={loadings[l][1]:.3f}" for l in loadings]))
    fig.add_hline(y = 0.0, line = dict(color="rgba(148, 163, 184, 0.4)", width=1))
    fig.update_layout(layout("Fama-French 5-Factor Values (β)"))
    return fig.to_html(full_html = False, include_plotlyjs = False, config = {"displayModeBar": False, "responsive": True}, div_id = "chart-ffl")

def plot_rolling_ff_loadings(results: dict, window: int = 63) -> str:
    factor_colors = {"Beta Market": "#60a5fa", "Beta SMB (Size)": "#4ade80", "Beta HML (Value)": "#fbbf24", "Beta RMW (Profitability)": "#c084fc", "Beta CMA (Investment)": "#f472b6"}
    rolling_ff = results["rolling_betas"]
    
    fig = go.Figure()
    for col in rolling_ff.columns[2:]:
        fig.add_trace(go.Scatter(
            x = rolling_ff["Date"], y = rolling_ff[col], name = col,
            line = dict(color = factor_colors[col], width=1.8),
            stackgroup = None))
    fig.add_hline(y = 0.0, line = dict(color="rgba(148, 163, 184, 0.4)", width=1))
    fig.update_layout(layout(f"Rolling Fama-French Factor Betas ({window}-day window)"))
    return fig.to_html(full_html = False, include_plotlyjs = False, config = {"displayModeBar": False, "responsive": True}, div_id = "chart-rolling_ffl")

def display_all_charts(results: dict, window: int = 63):
    return {
        "equity_growth": plot_equity_growth(results),
        "drawdown_path": plot_drawdown_path(results),
        "rolling_sharpe": plot_rolling_sharpe(results),
        "ff5_loadings": plot_fama_french_loadings(results),
        "rolling_ff_loadings": plot_rolling_ff_loadings(results, window)
    }