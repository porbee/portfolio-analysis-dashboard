import numpy as np
import math as math
import pandas as pd
import plotly.graph_objects as go

'''
LAYOUT = dict(template="plotly_dark", height=500, width=1200, hovermode="x unified", 
              margin=dict(l=50, r=20, t=44, b=40),
              font=dict(family="Inter, 'Segoe UI'"),
              title=dict(text="Growth of 1$", font=dict(size=15, color="#e2e8f0"), x=0.01, xanchor="left"),
              legend=dict(orientation="h", yanchor="bottom", xanchor="right", y=1.0, x=1.0))
'''

from summary import growth_index, drawdown_path, rolling_sharpe, run_ff_regression, rolling_ff5_betas

def layout(title: str) -> dict:
    return dict(template="plotly_dark", height=500, width=1200, hovermode="x unified", 
                margin=dict(l=50, r=20, t=44, b=40),
                font=dict(family="Inter, 'Segoe UI'"),
                title=dict(text=title, font=dict(size=15, color="#e2e8f0"), x=0.01, xanchor="left"),
                legend=dict(orientation="h", yanchor="bottom", xanchor="right", y=1.0, x=1.0))

def plot_equity_growth(df: pd.DataFrame):
    portfolio = growth_index(df["portfolio_return"])
    benchmark = growth_index(df["SPY"])
    
    fig = go.Figure()
    fig.add_trace(go.Scatter(x = df["date"], y = portfolio, name = "Portfolio Value", 
                             line=dict(color="rgba(74, 222, 128, 1.0)", width=2.2), fill="tozeroy", 
                             fillcolor="rgba(74, 222, 128, 0.1)"))
    fig.add_trace(go.Scatter(x = df["date"], y = benchmark, name = "Benchmark Value", line_width=1.8))
    fig.update_layout(layout("Growth of 1$"))
    fig.update_yaxes(tickprefix="$")
    fig.show()

def plot_drawdown_path(df: pd.DataFrame):
    ddp: pd.Series[np.float64] = drawdown_path(growth_index(df["portfolio_return"]), drawdown_series=True) * 100
    
    fig = go.Figure()
    fig.add_trace(go.Scatter(x = df["date"], y = ddp, name = "Drawdown", line=dict(color="rgba(248, 113, 113, 1.0)", width=1.4),
                             fill="tozeroy", fillcolor="rgba(248, 113, 113, 0.1)"))
    fig.update_layout(layout("Drawdown Magnitude"))
    fig.update_yaxes(ticksuffix="%")
    fig.show()

def plot_rolling_sharpe(df: pd.DataFrame):
    rsh: pd.Series[np.float64] = rolling_sharpe(df["portfolio_return"]).dropna()
    
    fig = go.Figure()
    fig.add_trace(go.Scatter(x = df["date"], y = rsh, name = "Sharpe", line=dict(color="rgba(251, 191, 36, 1.0)", width=1.8),
                            fill="tozeroy", fillcolor="rgba(251, 191, 36, 0.1)"))
    fig.add_hline(y=1.0, line=dict(color="rgba(148, 163, 184, 0.4)", width=1, dash="dash"))
    fig.update_layout(layout("Rolling Sharpe"))
    fig.show()

def plot_fama_french_loadings(df: pd.DataFrame):
    ffl = run_ff_regression(df["portfolio_return"], df["date"])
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
    fig.show()

def plot_rolling_ff_loadings(df: pd.DataFrame, window: int = 63):
    factor_colors = {"Beta Market": "#60a5fa", "Beta SMB (Size)": "#4ade80", "Beta HML (Value)": "#fbbf24", "Beta RMW (Profitability)": "#c084fc", "Beta CMA (Investment)": "#f472b6"}
    rolling_ff = rolling_ff5_betas(df["portfolio_return"], df["date"], window = window)
    
    fig = go.Figure()
    for col in rolling_ff.columns[2:]:
        fig.add_trace(go.Scatter(
            x = rolling_ff["Date"], y = rolling_ff[col], name = col,
            line = dict(color = factor_colors[col], width=1.8),
            stackgroup = None))
    fig.add_hline(y = 0.0, line = dict(color="rgba(148, 163, 184, 0.4)", width=1))
    fig.update_layout(layout(f"Rolling Fama-French Factor Betas ({window}-day window)"))
    fig.show()

if __name__ == "__main__":
    import os
    
    here = os.path.dirname(os.path.abspath(__file__))
    csv_path = os.path.join(here, "sample_portfolio_returns.csv")
    returns = pd.read_csv(csv_path)
    
    plot_rolling_ff_loadings(returns)