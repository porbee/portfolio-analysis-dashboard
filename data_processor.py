""" 
    TODO:
    numeric results: annualized alpha, beta, sharpe, sortino, cagr, volatility, max drawdown, r^2 (capm)
    
    graphic results (rolling 63d): equity curve ($ growth), drawdown from peak, rolling sharpe, rolling 
    fama french betas, fama french 5-factor loadings, fama french 5-factor regression, fama french 
    3-factor and capm, spy benchmark (cagr, sharpe, vol, mdd)
"""

import numpy as np
import pandas as pd
import statsmodels.api as sm

# GENERAL DATA

TRADING_DAYS_1Y = 252

# NUMERIC RESULTS

def basic_ols(portfolio_returns: pd.Series, benchmark_returns: pd.Series) -> tuple[float, float]:
    cov = ((benchmark_returns - benchmark_returns.mean()) * (portfolio_returns - portfolio_returns.mean())).sum()
    var = ((benchmark_returns - benchmark_returns.mean()) ** 2).sum()
    beta = cov / var
    
    daily_alpha = portfolio_returns.mean() - beta * benchmark_returns.mean()
    annualized_alpha = ((1 + daily_alpha) ** benchmark_returns.size) - 1
    total_years = benchmark_returns.size / TRADING_DAYS_1Y
    
    return annualized_alpha / total_years, beta

def ols(portfolio_returns: pd.Series, benchmark_returns: pd.Series) -> dict:
    df = pd.concat([portfolio_returns, benchmark_returns], axis=1, join='inner')
    
    std_df = df[['y', 'x']].dropna()
    x_std = sm.add_constant(std_df['x'])
    y_std = std_df['y']
    
    model_std = sm.OLS(y_std, x_std).fit(cov_type='HAC', cov_kwds={'maxlags': 5})

if __name__ == "__main__":
    import os
    
    here = os.path.dirname(os.path.abspath(__file__))
    csv_path = os.path.join(here, "sample_portfolio_returns.csv")
    returns = pd.read_csv(csv_path)
    
    portfolio_alpha, portfolio_beta = basic_ols(returns["portfolio_return"], returns["SPY"])
    print(portfolio_alpha, portfolio_beta)