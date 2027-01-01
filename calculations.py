import numpy as np
import pandas as pd
import statsmodels.api as sm

TRADING_DAYS_1Y = 252

def load_csv(src) -> pd.DataFrame:
    import io
    if isinstance(src, bytes):
        src = io.BytesIO(src)
    elif isinstance(src, str) and ("\n" in src or "," in src):
        src = io.StringIO(src)
    
    df = pd.read_csv(src)
    
    if df.empty:
        raise ValueError("The uploaded CSV is empty.")
    
    df["date"] = pd.to_datetime(df["date"])

    cols = df.select_dtypes(include='float64').columns
    df[cols] = df[cols].astype('float32')
    
    return df

def fmt_factor_output(model, model_key: list[str], pretty_key: list[str]):
    results = {}
    params = model.params
    tvals = model.tvalues
    pvals = model.pvalues
    bse = model.bse
    
    for key, pretty in zip(model_key, pretty_key):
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

# NUMERIC RESULTS

def growth_index(returns: pd.Series[np.float32], start_value: float = 1.0) -> pd.Series[np.float32]:
    return start_value * (1.0 + returns).cumprod()

def drawdown_path(wealth: pd.Series[np.float32], drawdown_series: bool = False) -> dict[str, dict[str, float]] | pd.Series[np.float32]:
    wealth = pd.concat([pd.Series([1.0]), wealth], ignore_index=True) # portfolio starts at $1.0
    drawdown_df = wealth.to_frame(name="wealth")
    drawdown_df["max"] = drawdown_df["wealth"].cummax()
    drawdown_df["drawdown"] = (drawdown_df["wealth"] / drawdown_df["max"]) - 1
    max_val = drawdown_df["max"].iloc[drawdown_df["drawdown"].idxmin()]
    drawdown_df = drawdown_df.shift(-1).dropna() # delete the portfolio start ($1.0) dd
    
    return {"recovered": drawdown_df["max"].iloc[-1] > max_val, 
            "min": {"val": drawdown_df["drawdown"].min(), "pos": drawdown_df["drawdown"].idxmin()},
            "peak": {"val": max_val, "pos": drawdown_df[drawdown_df["max"] == max_val].index[0]}} if not drawdown_series else drawdown_df["drawdown"]

def mdd(returns: pd.Series[np.float32]):
    wealth = growth_index(returns)
    relevant_places = drawdown_path(wealth)
    
    after_trough = wealth.iloc[relevant_places["min"]["pos"] + 1:]
    recovery_i = int(after_trough[relevant_places["peak"]["val"] < after_trough].index[0]) if relevant_places["recovered"] else None
    
    return {
        "mdd": relevant_places["min"]["val"],
        "peak_to_mdd_days": relevant_places["min"]["pos"] - relevant_places["peak"]["pos"],
        "underwater_days": (
            (recovery_i - relevant_places["peak"]["pos"]) if recovery_i is not None
            else (wealth.size - relevant_places["peak"]["pos"])
        ),
        "recovered": relevant_places["recovered"],
    }

def cagr(portfolio_returns: pd.Series[np.float32], final_value: float | None = None, start_value: float = 1.0) -> float:
    if final_value == None:
        final_value = growth_index(portfolio_returns).iloc[-1]
    
    if start_value <= 0 or final_value <= 0 or portfolio_returns.size <= 0:
        return np.nan
    
    return (final_value / start_value) ** (1 / (portfolio_returns.size / TRADING_DAYS_1Y)) - 1

def sharpe_ratio(portfolio_returns_daily: pd.Series[np.float32], risk_free_daily: float = 0.0) -> float:
    excess = portfolio_returns_daily - risk_free_daily
    excess_std_daily = excess.std()
    
    if excess_std_daily == 0.0 or np.isnan(excess_std_daily):
        return np.nan
    
    return excess.mean() / excess_std_daily

def sortino_ratio(portfolio_returns_daily: pd.Series[np.float32], risk_free_daily: float = 0.0) -> float:
    excess = portfolio_returns_daily - risk_free_daily
    sigma_down = np.sqrt(sum(np.minimum(portfolio_returns_daily - risk_free_daily, 0) ** 2) / excess.size)
    
    if sigma_down == 0.0 or np.isnan(sigma_down):
        return np.nan
    
    return excess.mean() / sigma_down

def hac_regression(portfolio_returns: pd.Series[np.float32], benchmark_returns: pd.Series[np.float32]):
    # ols regression
    X = sm.add_constant(benchmark_returns)
    y = portfolio_returns
    
    lags = int(np.floor([4 * ((benchmark_returns.size / 100) ** (2/9))])[0])
    model = sm.OLS(y, X).fit(cov_type='HAC', cov_kwds={'maxlags': lags})
    
    return fmt_factor_output(model, ['const', 'SPY'], ['Alpha', 'Beta'])

def get_fama_french_factors(date: pd.Series[pd.Timestamp], five_factor: bool = True) -> pd.DataFrame:
    import pandas_datareader.data as web
    try:
        name = ("F-F_Research_Data_5_Factors_2x3_daily" if five_factor
                else "F-F_Research_Data_Factors_daily")
        ff = web.DataReader(name, "famafrench", date.iloc[0], date.iloc[-1])[0] / 100.0 # percentage to coefficient
        
        ff = ff.to_timestamp() # change date from "pandas._libs.tslibs.period.Period" to pandas._libs.tslibs.timestamps.Timestamp
        
        return ff.iloc[:, :-1] # removing the RF column
    
    except Exception:
        if ff == None:
            raise TypeError("Could not fetch data from the 'official' Kenneth French Library")

def run_ff_regression(ff5_factors: pd.DataFrame, portfolio_returns: pd.Series[np.float32], date: pd.Series[pd.Timestamp], risk_free_daily: pd.Series[np.float32] | None = None, five_factor: bool = True) -> dict[str, dict[str, np.float64]]:
    # ordering data and aligning ff to portfolio data
    ff = get_fama_french_factors(date, False) if not five_factor else ff5_factors
    
    port_df = portfolio_returns.to_frame(name='Portfolio')
    
    port_df["RF"] = pd.Series([0.0] * date.size) if risk_free_daily is None else risk_free_daily
    port_df['Excess'] = port_df['Portfolio'] - port_df['RF'] # calculate excess
    port_df = port_df.set_index(date.rename("Date")) # set date as the index
    
    data = port_df[['Excess']].join(ff, on='Date').dropna() # joins ff factors to port_df
    
    if len(data['Excess']) < 60:
        raise ValueError(f"Insufficient overlapping data ({len(data)} days). Need > 60.")
    
    # ols regression
    y = data['Excess']
    X = data.iloc[:, 1:]
    
    lags = int(np.floor([4 * ((data["Excess"].size / 100) ** (2/9))])[0])
    model = sm.OLS(y, sm.add_constant(X)).fit(cov_type='HAC', cov_kwds={'maxlags': lags})
    
    factor_names = ['const', 'Mkt-RF', 'SMB', 'HML', 'RMW', 'CMA']
    pretty_names = ['Alpha (Intercept)', 'Beta Market', 'Beta SMB (Size)', 
                    'Beta HML (Value)', 'Beta RMW (Profitability)', 'Beta CMA (Investment)']
    
    return fmt_factor_output(model, factor_names, pretty_names) if five_factor else fmt_factor_output(model, factor_names[:-2], pretty_names[:-2])

def rolling_sharpe(portfolio_returns_daily: pd.Series[np.float32], window: int = 63, risk_free_daily: float = 0.0) -> pd.Series[np.float32]:
    excess = portfolio_returns_daily - risk_free_daily
    return (excess.rolling(window).mean() / excess.rolling(window).std()) * np.sqrt(TRADING_DAYS_1Y)

def rolling_ff5_betas(ff5_factors: pd.DataFrame, portfolio_returns: pd.Series[np.float32], date: pd.Series[pd.Timestamp], risk_free_daily: pd.Series[np.float32] | None = None, window: int = 63) -> pd.DataFrame:
    port_df = portfolio_returns.to_frame(name='Portfolio') # series to df
    
    port_df["RF"] = pd.Series([0.0] * date.size) if risk_free_daily is None else risk_free_daily
    port_df['Excess'] = port_df['Portfolio'] - port_df['RF'] # calculate excess
    port_df = port_df.set_index(date.rename("Date")) # set date as the index
    
    data = port_df[['Excess']].join(ff5_factors, on='Date').dropna() # joins ff factors to port_df
    
    # formatting and regression
    results = pd.DataFrame(columns = ['Date', 'Alpha (Intercept)', 'Beta Market', 'Beta SMB (Size)', 
                                      'Beta HML (Value)', 'Beta RMW (Profitability)', 'Beta CMA (Investment)'])
    
    lags = int(np.floor([4 * ((data["Excess"].size / 100) ** (2/9))])[0])
    
    for i in range(window, len(data)):
        y = data['Excess'][i - window : i] # takes the excess and cuts window
        X = data.iloc[:, 1:][i - window : i] # takes the factors from data and cuts window
        
        model = sm.OLS(y, sm.add_constant(X)).fit(cov_type='HAC', cov_kwds={'maxlags': lags})
        results.loc[len(results)] = [data.index.tolist()[i]] + model.params.tolist() # appends line with data + factor results @ end of results
    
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
    ff5_factors_prefetched = get_fama_french_factors(returns["date"], True)
    
    capm_regression = hac_regression(returns["portfolio_return"], returns["SPY"])
    fama_french_5f_reg = run_ff_regression(ff5_factors_prefetched, returns["portfolio_return"], returns["date"], five_factor = True)
    fama_french_3f_reg = run_ff_regression(ff5_factors_prefetched, returns["portfolio_return"], returns["date"], five_factor = False)
    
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
        'rolling_betas': rolling_ff5_betas(ff5_factors_prefetched, returns["portfolio_return"], returns["date"], window = window),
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
    returns = load_csv(csv_path)
    
    calculate_all(returns, 63)