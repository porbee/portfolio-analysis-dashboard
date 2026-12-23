"""
    TODO:
    
    graphic results (rolling 63d): rolling 
    fama french betas, fama french 5-factor loadings, fama french 5-factor regression, fama french 
    3-factor and capm
"""

import numpy as np
import math as math
import pandas as pd
import plotly.graph_objects as go

TRADING_DAYS_1Y = 252

'''
LAYOUT = dict(template="plotly_dark", height=500, width=1200, hovermode="x unified", 
              margin=dict(l=50, r=20, t=44, b=40),
              font=dict(family="Inter, 'Segoe UI'"),
              title=dict(text="Growth of 1$", font=dict(size=15, color="#e2e8f0"), x=0.01, xanchor="left"),
              legend=dict(orientation="h", yanchor="bottom", xanchor="right", y=1.0, x=1.0))
'''

from summary import growth_index, drawdown_path, rolling_sharpe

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
    fig.add_hline(y=1.0, line=dict(color="rgba(148,163,184,0.5)", width=1, dash="dash"))
    fig.update_layout(layout("Rolling Sharpe"))
    fig.show()

if __name__ == "__main__":
    import os
    
    here = os.path.dirname(os.path.abspath(__file__))
    csv_path = os.path.join(here, "sample_portfolio_returns.csv")
    returns = pd.read_csv(csv_path)
    
    plot_rolling_sharpe(returns)