# Portfolio-Performance-Factor-Analysis-Dashboard

Upload a CSV of daily portfolio returns and instantly get a full quant tearsheet: CAPM alpha & beta, Fama-French 3- and 5-factor regressions, rolling factor attribution, and a complete performance / risk breakdown against SPY.



For the alpha calculation, I am using the CAPM / Jensen's Alpha formula, in this case using the single-index model that is derived from the original CAPM formula. Jensen's Alpha formula is expressed in the following way:

$$ α = R_p ​− [R_f ​+ β_p​(R_m​ − R_f​)] ± ϵ $$

Where $R_p$ is the portfolios return, $R_f$ is the risk-free rate, $R_m$ is the benchmark return, ϵ is the idiosyncratic error and $β_p$ is the portfolio's sensitivity to the benchmark. The single-index model offers a structure for understanding the relationship between individual securities and the market. The model assumes linear relationship, systematic and unsystematic risk, homogeneous expectations, and a constant beta. So this can be expressed as:

$$ α = R_p ​− β_p​ * R_m​ ± ϵ $$

Matching with the single-index model formula of: $R_p = α + β_p​ * R_m ± ϵ$

To estimate the relationship between the two returns I am going to use a scatter plot where the dependent variable is $R_p$ and the independent variable is $R_b$.