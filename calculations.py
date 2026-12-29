import io
import numpy as np
import pandas as pd
import statsmodels.api as sm

TRADING_DAYS_1Y = 252

def load_csv(src) -> pd.DataFrame:
    if isinstance(src, bytes):
        src = io.BytesIO(src)
    elif isinstance(src, str) and ("\n" in src or "," in src):
        src = io.StringIO(src)
    
    df = pd.read_csv(src)
    
    if df.empty:
        raise ValueError("The uploaded CSV is empty.")
    return df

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

def sortino_ratio(portfolio_returns_daily: pd.Series[np.float64], risk_free_daily: float = 0.0) -> float:
    excess = portfolio_returns_daily - risk_free_daily
    sigma_down = np.sqrt(sum(np.minimum(portfolio_returns_daily - risk_free_daily, 0) ** 2) / excess.size)
    
    if sigma_down == 0.0 or np.isnan(sigma_down):
        return np.nan
    
    return excess.mean() / sigma_down

def hac_regression(portfolio_returns: pd.Series[np.float64], benchmark_returns: pd.Series[np.float64])  -> dict[str, np.float64]:
    # ols regression
    X = sm.add_constant(benchmark_returns)
    y = portfolio_returns
    
    lags = int(np.floor([4 * ((benchmark_returns.size / 100) ** (2/9))])[0])
    model = sm.OLS(y, X).fit(cov_type='HAC', cov_kwds={'maxlags': lags})
    
    # formatting and outputting
    results = {}
    params = model.params
    tvals = model.tvalues
    pvals = model.pvalues
    bse = model.bse
    
    for key, pretty in zip(['const', 'SPY'], ['Alpha', 'Beta']):
        beta = params[key]
        
        results[pretty] = {
            'loading': beta,
            'annualized_alpha' if key == 'const' else 'loading': ((1 + beta) ** TRADING_DAYS_1Y) - 1 if key == 'const' else beta,
            'std_err': bse[key],
            't_stat': tvals[key],
            'p_value': pvals[key]
        }
    
    results['summary'] = {
        'r_squared': model.rsquared,
        'adj_r_squared': model.rsquared_adj,
        'nobs': int(model.nobs),
        'f_statistic': model.fvalue,
        'f_p_value': model.f_pvalue
    }
    
    return results

def get_fama_french_factors(date: pd.Series[str], five_factor: bool = True) -> pd.DataFrame:
    start = date.iloc[0]
    end = date.iloc[date.size - 1]
    
    try:
        import pandas_datareader.data as web

        name = ("F-F_Research_Data_5_Factors_2x3_daily" if five_factor
                else "F-F_Research_Data_Factors_daily")
        ff = web.DataReader(name, "famafrench", start, end)[0]
        
        factor_cols = ff.columns.tolist()
        ff[factor_cols] = ff[factor_cols] / 100.0
        
        idx = pd.Series([str(elem) for elem in ff.index.tolist()])
        ff = ff.set_index(idx.rename("Date"))
        
        return ff
    
    except Exception:
        if ff == None:
            raise TypeError("Could not fetch data from the official Fama-French Library")

def run_ff_regression(portfolio_returns: pd.Series[np.float64], date: pd.Series[str], risk_free_daily: pd.Series[np.float64] | None = None, five_factor: bool = True) -> dict[str, dict[str, np.float64]]:
    # ordering data and aligning ff to portfolio data
    ff = get_fama_french_factors(date, five_factor)
    
    port_df = portfolio_returns.to_frame(name='Portfolio')
    
    risk_free_daily = pd.Series([0.0] * date.size) if risk_free_daily is None else risk_free_daily
    port_df = port_df.join(risk_free_daily.rename('RF'), how='left')
    port_df['Excess'] = port_df['Portfolio'] - port_df['RF']
    port_df = port_df.set_index(date.rename("Date"))
    
    data = port_df[['Excess']].join(ff[ff.columns.tolist()[:-1]], on='Date').dropna()
    
    if len(data['Excess']) < 60:
        raise ValueError(f"Insufficient overlapping data ({len(data)} days). Need > 60.")
    
    # ols regression
    y = data['Excess']
    X = data[ff.columns.tolist()[:-1]]
    X = sm.add_constant(X)
    
    lags = int(np.floor([4 * ((data["Excess"].size / 100) ** (2/9))])[0])
    model = sm.OLS(y, X).fit(cov_type='HAC', cov_kwds={'maxlags': lags})
    
    # formatting and outputting
    results = {}
    params = model.params
    tvals = model.tvalues
    pvals = model.pvalues
    bse = model.bse

    factor_names = ['const', 'Mkt-RF', 'SMB', 'HML', 'RMW', 'CMA']
    pretty_names = ['Alpha (Intercept)', 'Beta Market', 'Beta SMB (Size)', 
                    'Beta HML (Value)', 'Beta RMW (Profitability)', 'Beta CMA (Investment)']
    
    for key, pretty in zip(factor_names, pretty_names) if five_factor else zip(factor_names[:-2], pretty_names[:-2]):
        beta = params[key]
        
        results[pretty] = {
            'loading': beta,
            'annualized_alpha' if key == 'const' else 'loading': ((1 + beta) ** TRADING_DAYS_1Y) - 1 if key == 'const' else beta,
            'std_err': bse[key],
            't_stat': tvals[key],
            'p_value': pvals[key]
        }
    
    results['summary'] = {
        'r_squared': model.rsquared,
        'adj_r_squared': model.rsquared_adj,
        'nobs': int(model.nobs),
        'f_statistic': model.fvalue,
        'f_p_value': model.f_pvalue
    }
    
    return results

def rolling_sharpe(portfolio_returns_daily: pd.Series[np.float64], window: int = 63, risk_free_daily: float = 0.0) -> pd.Series[np.float64]:
    excess = portfolio_returns_daily - risk_free_daily
    return (excess.rolling(window).mean() / excess.rolling(window).std()) * np.sqrt(TRADING_DAYS_1Y)

def rolling_ff5_betas(portfolio_returns: pd.Series[np.float64], date: pd.Series[str], risk_free_daily: pd.Series[np.float64] | None = None, window: int = 63) -> pd.DataFrame:
    ff = get_fama_french_factors(date, True)
    
    port_df = portfolio_returns.to_frame(name='Portfolio')
    
    risk_free_daily = pd.Series([0.0] * date.size) if risk_free_daily is None else risk_free_daily
    port_df = port_df.join(risk_free_daily.rename('RF'), how='left')
    port_df['Excess'] = port_df['Portfolio'] - port_df['RF']
    port_df = port_df.set_index(date.rename("Date"))
    
    data = port_df[['Excess']].join(ff[ff.columns.tolist()[:-1]], on='Date').dropna()
    
    # formatting and regression
    results = pd.DataFrame(columns = ['Date', 'Alpha (Intercept)', 'Beta Market', 'Beta SMB (Size)', 
                                      'Beta HML (Value)', 'Beta RMW (Profitability)', 'Beta CMA (Investment)'])
    
    lags = int(np.floor([4 * ((data["Excess"].size / 100) ** (2/9))])[0])
    date_list = data.index.tolist()
    factors = data[ff.columns.tolist()[:-1]]
    
    for i in range(window, len(data)):
        date = date_list[i]
        y = data['Excess'][i - window : i]
        X = factors[i - window : i]
        X = sm.add_constant(X)
        
        model = sm.OLS(y, X).fit(cov_type='HAC', cov_kwds={'maxlags': lags})
        results.loc[len(results)] = [date] + [f for f in model.params]
    
    return results

def format_regression_to_table(regression: dict, pretty_table: bool = False) -> pd.DataFrame:
    if pretty_table:
        summary = pd.DataFrame()
        summary["Factor"] = [f for f in regression][:-1] # avoid summary
        regression = {f: regression[f] for f in summary["Factor"]}
        
        summary["Beta"] = ["%+.4f" % (regression[f]["loading"]) for f in regression]
        summary["Annualized"] = ["%.2f" % (regression[f]["annualized_alpha"] * 100) + "%" if f is summary["Factor"][0] else "-" for f in regression]
        summary["T-Stat"] = ["%.2f" % (regression[f]["t_stat"]) for f in regression]
        summary["P-Value"] = ["%.3f" % (regression[f]["p_value"]) for f in regression]
        return summary
    else:
        rows = []
        regression = dict(list(regression.items())[:-1])
        for factor in regression:
            rows.append({
                "Factor": factor,
                "Beta": "%+.4f" % (regression[factor]["loading"]),
                "Annualized": "%.2f" % (regression[factor]["annualized_alpha"]) if factor == "Alpha (Intercept)" else "-",
                "T-Stat": "%.2f" % (regression[factor]["t_stat"]),
                "P-Value": "%.3f" % (regression[factor]["p_value"]),
                "Significant": regression[factor]["p_value"] < 0.05
            })
        return rows

def calculate_all(returns: pd.DataFrame, window: int):
    capm_regression = hac_regression(returns["portfolio_return"], returns["SPY"])
    fama_french_5f_reg = run_ff_regression(returns["portfolio_return"], returns["date"], five_factor = True)
    fama_french_3f_reg = run_ff_regression(returns["portfolio_return"], returns["date"], five_factor = False)
    
    return {
        'alpha_annual': capm_regression["Alpha"]["annualized_alpha"],
        'beta': capm_regression["Beta"]["loading"],
        'r_2': capm_regression["summary"]["r_squared"],
        'sharpe_annual': sharpe_ratio(returns["portfolio_return"]) * np.sqrt(TRADING_DAYS_1Y),
        'sortino_annual': sortino_ratio(returns["portfolio_return"]) * np.sqrt(TRADING_DAYS_1Y),
        'volatility': returns["portfolio_return"].std() * np.sqrt(TRADING_DAYS_1Y),
        'cagr': cagr(returns["portfolio_return"]),
        'mdd': mdd(returns["portfolio_return"]),
        'rolling_sharpe': rolling_sharpe(returns["portfolio_return"], window).dropna(),
        'rolling_betas': rolling_ff5_betas(returns["portfolio_return"], returns["date"], window = window),
        'benchmark_data': {'cagr': cagr(returns["SPY"]),
                            'sharpe': sharpe_ratio(returns["SPY"]) * np.sqrt(TRADING_DAYS_1Y),
                            'volatility': returns["SPY"].std() * np.sqrt(TRADING_DAYS_1Y),
                            'mdd': mdd(returns["SPY"])},
        'regressions': {"ff5": {"table": format_regression_to_table(fama_french_5f_reg), "r_2": fama_french_5f_reg["summary"]["r_squared"], "base": fama_french_5f_reg},
                        "ff3": {"table": format_regression_to_table(fama_french_3f_reg), "r_2": fama_french_3f_reg["summary"]["r_squared"], "base": fama_french_3f_reg},
                        "capm": {"table": format_regression_to_table(capm_regression), "r_2": capm_regression["summary"]["r_squared"], "base": capm_regression}},
        'returns': returns
    }

if __name__ == "__main__":
    import os
    
    here = os.path.dirname(os.path.abspath(__file__))
    csv_path = os.path.join(here, "sample_portfolio_returns.csv")
    returns = pd.read_csv(csv_path)