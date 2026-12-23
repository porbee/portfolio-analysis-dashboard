import numpy as np
import pandas as pd
import statsmodels.api as sm

# GENERAL DATA

TRADING_DAYS_1Y = 252

# NUMERIC RESULTS

def growth_index(returns: pd.Series[np.float64], start_value: float = 1.0) -> pd.Series[np.float64]:
    return start_value * (1.0 + returns).cumprod()

def drawdown_path(wealth: pd.Series[np.float64], drawdown_series: bool = False) -> dict[str, dict[str, float]] | pd.Series[np.float64]:
    max, min, peak = {"val": 1.0, "pos": 0}, {"val": 0.0, "pos": 0}, {"val": 0.0, "pos": 0}
    drawdowns = pd.Series(dtype=np.float64)
    
    for i in range(wealth.size):
        max = {"val": wealth.iloc[i], "pos": i} if wealth.iloc[i] > max["val"] else max
        curr = np.minimum(-max["val"] / wealth.iloc[i] + 1, 0.0)
        drawdowns = pd.concat([drawdowns, pd.Series([curr])])
        
        if curr < min["val"]:
            min = {"val": curr, "pos": i}
            peak = max
    
    return {"max": max, "min": min, "peak": peak} if not drawdown_series else drawdowns
    
def mdd(returns: pd.Series[np.float64]) -> float:
    wealth = growth_index(returns)
    relevant_places = drawdown_path(wealth)
    max, min, peak = relevant_places["max"], relevant_places["min"], relevant_places["peak"]
    
    after_trough = wealth.iloc[min["pos"] + 1:]
    recovery_i = int(after_trough[peak["val"] < after_trough].index[0]) if max["val"] != peak["val"] else None
    
    return {
        "mdd": min["val"],
        "peak_to_mdd_days": min["pos"] - peak["pos"],
        "underwater_days": (
            (recovery_i - peak["pos"]) if recovery_i is not None
            else (wealth.size - peak["pos"])
        ),
        "recovered": recovery_i is not None,
    }

def cagr(portfolio_returns: pd.Series[np.float64], final_value: float | None = None, start_value: float = 1.0) -> float:
    if final_value == None:
        final_value = growth_index(portfolio_returns).iloc[-1]
    
    if start_value <= 0 or final_value <= 0 or portfolio_returns.size <= 0:
        return np.nan
    
    return (final_value / start_value) ** (1 / (portfolio_returns.size / TRADING_DAYS_1Y)) - 1

def sharpe_ratio(portfolio_returns_daily: pd.Series[np.float64], risk_free_daily: float = 0.0) -> float:
    excess = portfolio_returns_daily - risk_free_daily
    excess_std_daily = excess.std()
    
    if excess_std_daily == 0.0 or np.isnan(excess_std_daily):
        return np.nan
    
    return excess.mean() / excess_std_daily

def rolling_sharpe(portfolio_returns_daily: pd.Series[np.float64], window: int = 63, risk_free_daily: float = 0.0) -> pd.Series[np.float64]:
    excess = portfolio_returns_daily - risk_free_daily
    
    res = (excess.rolling(window).mean() / excess.rolling(window).std()) * np.sqrt(TRADING_DAYS_1Y)
    print(res)
    return (excess.rolling(window).mean() / excess.rolling(window).std()) * np.sqrt(TRADING_DAYS_1Y)

def sortino_ratio(portfolio_returns_daily: pd.Series[np.float64], risk_free_daily: float = 0.0) -> float:
    excess = portfolio_returns_daily - risk_free_daily
    sigma_down = np.sqrt(sum(np.minimum(portfolio_returns_daily - risk_free_daily, 0) ** 2) / excess.size)
    
    if sigma_down == 0.0 or np.isnan(sigma_down):
        return np.nan
    
    return excess.mean() / sigma_down

def hac_regression(portfolio_returns: pd.Series[np.float64], benchmark_returns: pd.Series[np.float64])  -> dict[str, np.float64]:
    X = sm.add_constant(benchmark_returns)
    y = portfolio_returns
    
    lags: int = int(np.floor([4 * ((benchmark_returns.size / 100) ** (2/9))])[0])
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

def calculate_all(returns: pd.DataFrame, window: int):
    regression = hac_regression(returns["portfolio_return"], returns["SPY"])
    
    dashboard = {
        'alpha_annual': regression['alpha_annual'],
        'beta': regression['beta'],
        'r2': regression['r2'],
        'sharpe_annual': sharpe_ratio(returns["portfolio_return"]) * np.sqrt(TRADING_DAYS_1Y),
        'sortino_annual': sortino_ratio(returns["portfolio_return"]) * np.sqrt(TRADING_DAYS_1Y),
        'volatility': returns["portfolio_return"].std() * np.sqrt(TRADING_DAYS_1Y),
        'cagr': cagr(returns["portfolio_return"]),
        'mdd': mdd(returns["portfolio_return"]),
        'rolling_sharpe': rolling_sharpe(returns["portfolio_return"], window).dropna(),
        'benchmark_data': {'cagr': cagr(returns["SPY"]),
                            'sharpe': sharpe_ratio(returns["SPY"]) * np.sqrt(TRADING_DAYS_1Y),
                            'volatility': returns["SPY"].std() * np.sqrt(TRADING_DAYS_1Y),
                            'mdd': mdd(returns["SPY"])}
    }
    
    return dashboard

if __name__ == "__main__":
    import os
    
    here = os.path.dirname(os.path.abspath(__file__))
    csv_path = os.path.join(here, "sample_portfolio_returns.csv")
    returns = pd.read_csv(csv_path)
    