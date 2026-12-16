""" 
    TODO:
    numeric results: annualized alpha, beta, sharpe, sortino, cagr, volatility, max drawdown, r^2 (capm)
    
    graphic results (rolling 63d): equity curve ($ growth), drawdown from peak, rolling sharpe, rolling 
    fama french betas, fama french 5-factor loadings, fama french 5-factor regression, fama french 
    3-factor and capm, spy benchmark (cagr, sharpe, vol, mdd)
"""
# GENERAL DATA

TRADING_DAYS_1Y = 252
YEARS_TOTAL = 3


# NUMERIC RESULTS

def alpha() -> float:
    # to do