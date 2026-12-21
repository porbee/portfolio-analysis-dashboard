""" 
    TODO:
    numeric results: cagr, volatility, max drawdown
    
    graphic results (rolling 63d): equity curve ($ growth), drawdown from peak, rolling sharpe, rolling 
    fama french betas, fama french 5-factor loadings, fama french 5-factor regression, fama french 
    3-factor and capm, spy benchmark (cagr, sharpe, vol, mdd)
"""

import numpy as np
import math as math
import pandas as pd
import statsmodels.api as sm

# GENERAL DATA

TRADING_DAYS_1Y = 252

# NUMERIC RESULTS

def sharpe_ratio(portfolio_returns_daily: pd.Series, risk_free_daily: float = 0.0) -> float:
    excess = portfolio_returns_daily - risk_free_daily
    excess_std_daily = excess.std()
    
    if excess_std_daily == 0.0 or np.isnan(excess_std_daily):
        return np.nan
    
    return excess.mean() / excess_std_daily

def sortino_ratio(portfolio_returns_daily: pd.Series, risk_free_daily: float = 0.0) -> float:
    excess = portfolio_returns_daily - risk_free_daily
    sigma_down = math.sqrt(sum(np.minimum(portfolio_returns_daily - risk_free_daily, 0) ** 2) / excess.size)
    
    if sigma_down == 0.0 or np.isnan(sigma_down):
        return np.nan
    
    return excess.mean() / sigma_down

def hac_regression(portfolio_returns: pd.Series, benchmark_returns: pd.Series)  -> dict[str, np.float64]:
    X = sm.add_constant(benchmark_returns)
    y = portfolio_returns
    
    lags: int = math.floor(4 * ((benchmark_returns.size / 100) ** (2/9)))
    model = sm.OLS(y, X).fit(cov_type='HAC', cov_kwds={'maxlags': lags})
    
    results = {
        'alpha_daily': model.params['const'],
        'alpha_annual': ((1 + model.params['const']) ** (TRADING_DAYS_1Y)) - 1,
        'beta': model.params['SPY'],
        'alpha_tstat': model.tvalues['const'],
        'alpha_pval': model.pvalues['const'],
        'r2': model.rsquared,
        'adjusted_r2': model.rsquared_adj
    }
    
    return results

if __name__ == "__main__":
    import os
    
    here = os.path.dirname(os.path.abspath(__file__))
    csv_path = os.path.join(here, "sample_portfolio_returns.csv")
    returns = pd.read_csv(csv_path)
    
    regression = hac_regression(returns["portfolio_return"], returns["SPY"])
    
    dashboard = {
        'alpha_annual': regression['alpha_annual'],
        'beta': regression['beta'],
        'r2': regression['r2'],
        'sharpe_annual': sharpe_ratio(returns["portfolio_return"]) * math.sqrt(TRADING_DAYS_1Y),
        'sortino_annual': sortino_ratio(returns["portfolio_return"]) * math.sqrt(TRADING_DAYS_1Y)
    }
    
    print(dashboard)