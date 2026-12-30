# Explanatory Paper

In this paper, I attempt to explain as much as possible the logic, maths, structure and process behind the code of this proyect. I first explain the underlying maths I used to solve the problems I proposed myself. Then, I solved this problems by programming the solutions. I also attempt to explain the reason for the results being the way they are, and I explain why I calculate this parameters and their reason for being displayed on the complete breakdown of the portfolio returns, from a quant's perspective. The explanations are intuitive and, hopefully, I made the math understandable.

---

## Alpha and Beta

### Alpha

For the portfolio returns **alpha** and **beta** calculation, I am using the **CAPM / Jensen's Alpha** formula, in this case I used the *single-index model* that is derived from the original CAPM formula. The single-index model offers a structure for understanding the relationship between individual securities and the market. The single index model assumes **linear relationship**, systematic and unsystematic **risk**, **homogeneous** expectations, and a **constant** beta. To get to the single index model formula, lets first look at the Jensen's Alpha formula, that is expressed mathematically in the following way:

$$ \alpha = R_p ​− [R_f ​+ \beta_p​(R_b​ − R_f​)] + \varepsilon $$

Where $R_p$ is the portfolios return, $R_f$ is the risk-free rate, $R_b$ is the benchmark or market return, $\varepsilon$ is the idiosyncratic error and $\beta_p$ is the portfolio's sensitivity to the benchmark. Since the risk free returns *daily* are **negligible**, I decided to simplify the equation by making it so that $R_f = 0$. When writing the previous formula with $R_f$ equated to zero:

$$ \alpha = R_p ​− \beta_p\, ​R_b​ + \varepsilon $$

Matches with the single-index model formula of: $R_p = \alpha + \beta_p\, R_b + \varepsilon$

To estimate and visualize the relationship between the two returns I used a scatter plot where the dependent variable $(y)$ is $R_p$ and the independent variable $(x)$ is $R_b$. The **OLS (Ordinary Least Squares) regression** is the statistical engine I used to separate "**Market Returns**" (Beta) from "**Skill/Unique Returns**" (Alpha). By inputting the *dependent* and *independent* variables in an equation we can express it the following way:

$$ y = \alpha + \beta_p​\, x $$

As it can be derived from the previous equation when compared to the classic linear equation $(y = a + bx)$, $\beta_p​$ is the slope and $\alpha$ is the intercept. Alpha can be seen as the "gap" between the $x$ axis and the linear equation represented. Alpha also can be expressed as the **average** return of the portfolio when the market does **exactly 0%** excess return (flat day), or returns *unexplainable* by the benchmark ($\beta$). This can be better visualized in the following figure:

<div align="center">
  <img src="./src/alpha_beta_scatter.png" alt="Centered image" style="width: 80%; height: auto;" />
</div>

But for the closed form solution for alpha and beta it is needed to first look at the previous formula. To calculate the average alpha, input the average of the data and the estimation of beta. Expressed as:

$$ \hat{\alpha} = \bar{y} ​− \hat{\beta}\, ​\bar{x} $$

This formula is the most intuitive definition of **daily alpha**, which normally is between 0.01% and 0.05%. To annualize this *periodic* (daily) alpha I used the multiplicative formula $(1 + \alpha)^N − 1$, this formula is geometrically correct. In this case I could have used the linear approximation of $\alpha × N$, $N$ being the number of periods the data is composed of, in a year (if monthly data $N = 12$). But why should I approximate it when I can calculate it nearly as fast. That is standard for small alphas (e.g., daily) but deviates for larger period (e.g., monthly) alphas.

---

### Beta

To estimate **beta** I looked at the theory of the OLS model. The OLS minimizes the Sum of Squared Residuals. Taking the **derivative with respect to** $\beta$ and setting to zero gives the analytic solution:

$$ \hat{\beta} = (X^T\, X)^{-1} X^T\, Y $$

Expanding this yields the following:

$$ \hat{\beta} = \frac{Cov(R_p, R_b)}{Var(R_b)} = \frac{\sum(x_i - \bar{x})(y_i - \bar{y})}{\sum(x_i - \bar{x})^2} $$

The implementation in python of the previous formulas and process is:

```python
def basic_ols(portfolio_returns: pd.Series, benchmark_returns: pd.Series) -> tuple[float, float]:
    cov = ((benchmark_returns - benchmark_returns.mean()) * (portfolio_returns - portfolio_returns.mean())).sum()
    var = ((benchmark_returns - benchmark_returns.mean()) ** 2).sum()
    beta = cov / var
    
    daily_alpha = portfolio_returns.mean() - beta * benchmark_returns.mean()
    annualized_alpha = ((1 + daily_alpha) ** TRADING_DAYS_1Y) - 1
    
    return annualized_alpha, beta
```

## OLS Regression Model

In reality, I used the **standard OLS regression model** integrated in `statsmodels.api`. This is for simplicity and ease of use, but I used it *mainly* because it gives me **more** data (t-stats, p-values, std...) I will need later. But the previous python code returns the *exact* same alpha and beta the OLS regression model returns, only with a few decimals of error.

But, there is a problem that needs to be addressed. Daily returns have "*fat tails*" and **volatility clusters** (VIX spikes), and the OLS model assumes constant variance of errors $(\text{Var}(\varepsilon_i​) = \sigma^2)$. When in reality we have calm and volatile markets, different market regimes push $\text{Var}(\varepsilon_i​)$ making it so that $\text{Var}(\varepsilon_i​) \neq \sigma^2$. To explain this, have a look at the **t-Statistic** (signal-to-noise ratio). In the context of Jensen's Alpha regression $(y = \alpha + \beta x + \varepsilon)$, the t-stat for Alpha answers:

> "Is the estimated intercept $(\hat{\alpha})$ statistically different from zero, or could this just be *random noise*?"

The formula for the t-Statistic for alpha is:

$$ t_\alpha = \frac{\hat{\alpha}}{SE(\hat{\alpha})} = \frac{\text{Estimated Alpha}}{\text{Standard Error of Alpha}} $$

For the signal that produces alpha to be significant, the t-Statistic should be *above* 2 $(∣t∣ > 2.0)$, ideally above 3. The problem with the OLS model, as previously stated, is that it assumes **Homoskedasticity**. When  the financial reality is **Heteroskedastic**. The consequence is that the Standard Errors are **biased** in the model. It calculates the standard error as following:

$$ SE_{OLS}(\hat{\alpha}) = \sqrt{\frac{\hat{\sigma}^2}{\sum{(x_i - \bar{x})^2}} \cdot \frac{1}{N} \cdot (\text{leverage terms})} $$

Because OLS squares the residuals to get $\hat{\sigma}^2$, high-volatility days (crises) **dominate** the variance estimate. Thus, inflating $SE(\hat{\alpha})$, and deflating the t-stat. Another error is that the OLS assumes errors are uncorrelated too. In reality, volatility clusters (GARCH effects). When volatility clusters large $\varepsilon$ **follows** large $\varepsilon$. Making it so that the SE is too small, by mistaking anomalies with common returns. In this way OLS Standard Errors are TOO SMALL, leading to the t-stats being TOO LARGE (False Positives). This last error is more significant than the other error of the OLS in the calculation of the t-Statistic.

Summary: Heteroskedasticity + Autocorrelation → OLS Standard Errors are inconsistent (wrong). Usually downward biased (overstating significance) due to positive **autocorrelation** in volatility, but direction depends on the specific covariance structure of $X$ and $\varepsilon^2$.

To solve this problem, the tool needed is different depending on the size of the period between the data. For monthly data, I would use **HC3** (MacKinnon & White, 1985), and for daily / weekly data I would always use **HAC** (Newey & West, 1987).

### Newey-West Standard Errors (HAC)

HAC stands for **"Heteroskedasticity and Autocorrelation Consistent"**. It was developed by Newey & West (1987). It fixes the covariance matrix of the coefficients $(\hat{\beta}​)$ without changing the coefficients themselves. The following is the formula simplified:

$$ \text{Var}_{OLS}(\hat{\beta}) = (X'X)^{-1} (X'\Omega X) (X'X)^{-1} $$

Where $\Omega = \sigma^2I$ (Identity matrix (matrix with 1s) → constant variance, zero correlation). It uses the **Newey-West Estimator** that estimates $\Omega$ directly from the residuals $\hat{\varepsilon}$, allowing for:

1. Heteroskedasticity: Diagonal elements $\varepsilon^2_i$​ differ.
2. Autocorrelation (up to lag L): Off-diagonals $\hat{\varepsilon}_i\, \hat{\varepsilon}_{i-l}$ for $l = 1..L$.

$L$ (Bandwidth/Lags): How many days of autocorrelation to **correct** for.

There is a rule of thumb to choose the $L$ variable by using this formula (Newey-West 1994): $L = \left\lfloor 4 \cdot (\frac{N}{100})^{2/9} \right\rfloor$

This is the implementation in python:

```python
def hac_vs_ols(portfolio_returns: pd.Series, benchmark_returns: pd.Series) -> tuple:
    df = pd.DataFrame({'Excess_Portfolio': portfolio_returns, 'Excess_Benchmark': benchmark_returns})
    
    X = sm.add_constant(df['Excess_Benchmark'])
    y = df['Excess_Portfolio']
    
    ols = sm.OLS(y, X).fit()

    # HAC (Newey-West)
    lags = math.floor(4 * ((benchmark_returns.size / 100) ** (2/9)))
    hac = sm.OLS(y, X).fit(cov_type='HAC', cov_kwds={'maxlags': lags})

    return ols, hac
```

The prior implementation in python outputs the following data:

| Metric          | OLS (Naive) | HAC (Newey-West $L = 6$) |
| :-------------- | :---------: | :----------------------: |
| Alpha (Daily)   | 0.000231    | 0.000231                 |
| Beta            | 1.1102      | 1.1102                   |
| Alpha Std. Err. | 0.000185    | 0.000181                 |
| Alpha t-stat    | 1.249       | 1.277                    |
| Alpha p-value   | 0.2121      | 0.2016                   |

The reason for this result is that the generate_sample_returns function borrowed from the [inspiration proyect's `generate_sample_data.py`](https://github.com/romanmichaelpaolucci/Quant-Guild-Library/blob/main/2026%20Video%20Lectures/130.%20Projects%20to%20Help%20you%20Become%20a%20Quant%20(Beginner)/01%20-%20Quant%20Trader/01%20-%20Intro%20-%20Trading%20Dashboard/generate_sample_data.py) creates data that satisfies every single OLS assumption perfectly, I then used this naively generated data and fed it to the function:

| Generated data assumption           | Code                                                                         |
| :---------------------------------- | :--------------------------------------------------------------------------- |
| Linearity                           | `portfolio = alpha + beta * spy + epsilon`                                   |
| Exogeneity                          | `epsilon` generated independent of `spy`                                     |
| Homoskedasticity                    | `scale = idio_vol_daily` (constant)                                          |
| No Autocorrelation                  | `size = n_days` (<span id="source_01"></span> [i.i.d.](#reference_01) draws) |
| Normality                           | `rng.normal(...)`                                                            |
| No Multicollinearity                | Single factor `spy`                                                          |

For more information about this I suggest reading the 8 minute read article [Newey-West (HAC) Standard Errors: Formula, Lag Choice and Code](https://econometricstutor.com/econometrics/autocorrelation/remedies/newey-west-standard-errors/).

## Sortino and Sharpe ratios

The difference from alpha / beta is that these are absolute measures. Alpha tells you about skill *relative* to benchmark, Sharpe / Sortino about reward per unit of risk *on their own* terms.

The Sharpe ratio is the **excess** return per unit of total volatility, as you can see in the formula:

$$ \text{Annualized Sharpe} = \frac{\text{annualized excess return}}{\text{annualized volatility}} = \frac{(\bar{r}_p - \bar{r}_f) × 252}{\sigma_p × \sqrt{252}} = \frac{\bar{r}_p - \bar{r}_f}{\sigma_p} × \sqrt{252} $$

In the previous formula, $\bar{r}_p$ and $\bar{r}_f$ are the average return of the portfolio and of the risk free asset respectively. $\sigma_p$ is the standard deviation of the portfolios return.

In the case of the Sortino ratio, the base of the formula is the same as the Sharpe ratio's. But the Sortino ratio only considers downside volatility, because it separates the **harmful** (downwards) volatility from the overall volatility. The formula is:

$$ \text{Annualized Sortino} = \frac{\bar{r}_p - \bar{r}_f}{\sigma_D} × \sqrt{252} $$
$$ \sigma_D = \underbrace{\sqrt{\frac{1}{n}\sum_{t = 1}^{n} \left[\text{min}(r_t - \text{MAR}_d, 0)\right]^2}}_{\text{daily}} $$

The $\text{min}(\cdot\cdot\cdot,\, 0)$ inside the downwards standard deviation $(\sigma_D)$ formula makes days at or above the MAR (Minimum Acceptable Return, $\text{MAR} = r_f$) contribute **zero** to the sum. But still count in $\frac{1}{n}$, which stores how often losses (and gains) happen. As stated previously, risk free rate returns are not considered in code and are equated to zero.

For more info on the Sortino ratio, I reccomend reading [Sortino: A ‘Sharper’ Ratio](http://www.redrockcapital.com/Sortino__A__Sharper__Ratio_Red_Rock_Capital.pdf), it is a short paper worth reading.

## Compound Annual Growth Rate (CAGR)

The CAGR formula gives an annualized rate of return, which is useful for comparing the performance of different investments over time. CAGR is the *constant* annual return that would carry $W_0$​ to $W_T$​ over $T$ years:

$$ \text{CAGR} = \left(\frac{W_T}{W_0}\right)^{1 / T} - 1, \qquad T = \frac{n}{252} $$

## Maximum Drawdown (MDD)

There is a problem with the CAGR. It *only* takes into account the final value, without taking into account how much the portfolio's value has gone *down* over that time period. MDD is the first genuinely path-dependent statistic in the dashboard: it measures the **worst** peak-to-trough loss an investor would have actually suffered sitting through the strategy. Two strategies with *identical* mean, vol, Sharpe, Sortino, and CAGR can have **completely different** MDDs. The mathematical representation is:

$$ W_t = \prod_{s = 1}^{t}(1 + r_s), \qquad P_t = \underset{0 \leq s \leq t}{\text{max}}\, W_s \quad (\text{running peak}) $$
$$ D_t = \frac{W_t}{P_t} - 1 \in [-1, 0] \qquad (\text{drawdown at time } t) $$
$$ \text{MDD} = \underset{\text{at } t}{\text{min }} D_t $$

Knowing that, the basic implementation is the following:

```python
def basic_mdd(returns: pd.Series) -> float:
    wealth = growth_index(returns)
    max, min = 1.0, 0.0
    
    for i in range(wealth.size):
        max = wealth.iloc[i] if wealth.iloc[i] > max else max
        if wealth.iloc[i] < max:
            curr = -max / wealth.iloc[i] + 1
            min = curr if curr < min else min
    return min
```

In random-walk theory (work in log space, where wealth is a **Brownian motion** with log-drift $\mu_L$​ and vol $\sigma$), drawdowns get **more violent** the bigger the sample data becomes. As stated in the journal article "[On the Maximum Drawdown of a Brownian Motion](https://www.cs.rpi.edu/~magdon/ps/journal/drawdown_journal.pdf)"; On a *driftless* benchmark $(\mu_L = 0)$, Lévy's reflection theorem says the drawdown process $P_t​ − W_t$​ behaves like a reflected **Brownian motion**, and the expected maximum drawdown over horizon $T$ grows like:

$$ E[\text{MDD}_T] \approx \sqrt{\frac{\pi}{2}}\, \sigma\, \sqrt{T} $$

I specified when the maximum drawdown happened, how big was the drawdown in percentage lost from previous peak, how many days it took to get from peak to maximum drawdown and how many days until the recovery, if there was any recovery.

## Fama-French 5-Factor Regression

There is a fundamental problem with CAPM, it fails to explain why **Value** stocks beat **Growth** stocks, and Small caps beat Large caps over long horizons. To remember, the basic formula that CAPM follows is:

$$ R_p = \alpha ​+ \beta_{Mkt} ​×​ R_{Mkt}​ + \varepsilon $$

Fama-French 3-Factor (1993) is more detailed in *what* is that thing that grows your portfolio. To understand more, look at the formula:

$$ R_p = R_f + \alpha + \beta_{Mkt}\, Mkt + \beta_{SMB}\, SMB + \beta_{HML}\, HML + \varepsilon $$

As you can see, the 3-factor model expands our previous market beta $(\beta_{Mkt})$ into **3 different** factors. Fama-French calls them "Factor Premiums". The $\beta$ is *analogous* to the classical $\beta$ but **not** equal to it. SMB stands for "Small (market cap) Minus Big", it measures the historic returns of *small* caps over *big* caps. And HML for "High (Book / Market) Minus Low", it measures historic returns of *value* (High Book/Market) stocks over *growth* (Low Book/Market) stocks. "Alpha" **shrinks** because you are now getting paid for taking Size and Value risk, not just Market risk.

Fama-French 5-Factor (2015) is even more detailed, Fama and French added two more factors, profitability and investment. The equation it defines is:

$$ R_p = \alpha + \beta_{Mkt}\, Mkt + \beta_{SMB}\, SMB + \beta_{HML}\, HML + \beta_{RMW}\, RMW + \beta_{CMA}\, CMA + \varepsilon $$

The quality / profitability factor (Robust Minus Weak - RMW) is the difference between the returns of firms with *robust* (high) and *weak* (low) **operating** profitability; and the investment factor (Conservative Minus Aggresive - CMA) is the difference between the returns of firms that invest *conservatively* (low asset growth) and firms that invest *aggressively*. Adding these two factors makes the HML (High (Book / Market) Minus Low) factors **redundant** since the series of HML returns are explained by the other factors (most notably CMA which has a 0.7 correlation with HML).

Alpha in both of the models can reflect *genuine mispricing* or simply statistical *noise*. A small alpha that is not statistically distinguishable from zero is commonly treated as consistent with **noise** rather than reliable abnormal performance.

### Regression

I ran a Multiple Linear Regression (OLS) with 5 **independent** variables (plus intercept). The equation that the model uses, in theory, to calculate the solution:

$$ R_{p,\, t} - R_{f,\, t} = \alpha + \beta_{Mkt} (Mkt_t - R_{f,\, t}) + \beta_{SMB}\, SMB_t + \beta_{HML}\, HML_t + \beta_{RMW}\, RMW_t + \beta_{CMA}\, CMA_t + \varepsilon_t $$

For the linear regression plot, the dependent variable $(Y)$ I selected is the portfolio excess return $(R_p​ − R_f​)$. And the independent variables $(X)$ are the Factor Returns. It is important to **not** subtract $R_f$ from SMB, HML, RMW and CMA. As they are already **zero-cost** portfolio returns. All of the following variable definitions are *excess* returns or *long-short* spreads. The risk free rate in "t" (daily) intervals is, as previously done, rounded to 0 for simplicity. I used HAC Standard Errors (Newey-West) for daily data and used the same formula for calculating the maximum lags the model uses.

| Factor        | Factor Ticker (Kenneth French library) | Construction                                    | Meaning                           |
| :------------ | :------------------------------------- | :---------------------------------------------- | :-------------------------------- |
| Market        | `Mkt-RF`                               | Market Index (benchmark) - Risk Free Rate       | Systematic Market Risk (Beta)     |
| Size          | `SMB`                                  | Small Cap - Big Cap                             | "Size Premium"                    |
| Value         | `HML`                                  | High B/M (Value) - Low B/M (Growth)             | "Value Premium"                   |
| Profitability | `RMW`                                  | Robust (High Op. Prof.) - Weak (Low Op. Prof.)  | "Quality / Profitability Premium" |
| Investment    | `CMA`                                  | Conservative (Low Inv.) - Aggresive (High Inv.) | "Investment Premium"              |

The factor data from the [Kenneth French data library](https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/data_library.html#Research) is **needed** in order to do the regression, instead of fetching the `F-F_Research_Data_5_Factors_2x3_daily_CSV.zip` and cleaning the data. I used the `pandas_datareader.data` library to fetch the daily Fama-French 5 Factors. The data frame we get has a 'RF' column (daily risk free), we use **OUR** portfolio RF (0) for excess calc, but we use FF5's Mkt-RF, SMB, HML, RMW, CMA.

In the Fama-French models, the loadings $(\beta)$ are sensitivities, meaning that if Factor "X" goes up 1%, my portfolio goes up $\beta_X$​%. Each factor's positivity or negativity has a meaning, except for the **Market (benchmark) Excess** loading, that will be > 0, meaning that the portfolios value follows the benchmarks's returns. In the case of the SMB $(\beta_{Size}​)$, being > 0 means that the portfolio tilts **small cap**, and if negative the portfolio tilts **large cap**. Then, HML $(\beta_{Value}​)$ > 0 means **value** and < 0 means **growth** tilt. If RMW $(\beta_{Profit}​)$ > 0 means **profitable / quality** and < 0 means **unprofitable / junk** tilt. And finally, CMA $(\beta_{Invest}​)$ > 0 means **conservative** and < 0 means **aggresive** tilt.

As I previously said, HML in the 5-Factor model is redundant. This is because as Fama & French proved mathematically in 2015:

$$ HML \approx 0.5 \cdot RMW + 0.5 \cdot CMA $$

This can be translated as "**Value = Profitable + Conservative**". So in practice:

+ Correlation(HML, RMW) $\approx$ 0.3 - 0.5
+ Correlation(HML, CMA) $\approx$ 0.6 - 0.7
+ VIF (Variance Inflation Factor) for HML often > 5

So, the result is that the standard errors for HML, RMW and CMA inflate. T-stats dropping.

## References

<span id="reference_01"></span>
1. [^](#source_01) Independent and identically distributed random variables

## Further reading

+ Magdon-Ismail, M. and A. Atiya, "Maximum Drawdown", Risk Magazine (October), 2004. ([http://alumnus.caltech.edu/~amir/mdd-risk.pdf](http://alumnus.caltech.edu/~amir/mdd-risk.pdf) [Archived](https://web.archive.org/web/20120227045357/http://alumnus.caltech.edu/~amir/mdd-risk.pdf) 2012-02-27 at the Wayback Machine)
+ Fama, E. F.; French, K. R. (1993). "Common risk factors in the returns on stocks and bonds". Journal of Financial Economics. 33: 3–56. doi:[10.1016/0304-405X(93)90023-5](https://doi.org/10.1016%2F0304-405X%2893%2990023-5).
+ Fama, E. F.; French, K. R. (2015). "A Five-Factor Asset Pricing Model". Journal of Financial Economics. 116: 1–22. doi:[10.1016/j.jfineco.2014.10.010](https://doi.org/10.1016%2Fj.jfineco.2014.10.010).
