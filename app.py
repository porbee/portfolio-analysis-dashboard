import os
import pandas as pd

from flask import Flask, render_template, request

import calculations, graphs

ALLOWED_WINDOWS = {21, 42, 63, 126, 252}
DEFAULT_WINDOW = 63

HERE = os.path.dirname(os.path.abspath(__file__))
SAMPLE_PATH = os.path.join(HERE, "sample_portfolio_returns.csv")

app = Flask(__name__)

def pct_fmt(value: float, digits: int = 2) -> str:
    return "N/A" if value is None or (isinstance(value, float) and value != value) else f"{value * 100:.{digits}f}%"

def dec_fmt(value: float, digits: int = 2) -> str:
    return "N/A" if value is None or (isinstance(value, float) and value != value) else f"{value:.{digits}f}"

def display_general_data(results: dict):
    return [
        {"label": "Annualized Alpha", "value": pct_fmt(results["alpha_annual"]), "positive": results["alpha_annual"] >= 0},
        {"label": "Beta", "value": dec_fmt(results["beta"]), "positive": None},
        {"label": "Sharpe", "value": dec_fmt(results["sharpe_annual"]), "positive": results["sharpe_annual"] >= 0},
        {"label": "Sortino", "value": dec_fmt(results["sortino_annual"]), "positive": results["sortino_annual"] >= 0},
        {"label": "CAGR", "value": pct_fmt(results["cagr"]), "positive": results["cagr"] >= 0},
        {"label": "Volatility", "value": pct_fmt(results["volatility"]), "positive": None},
        {"label": "Max Drawdown", "value": pct_fmt(results["mdd"]["mdd"]), "positive": False},
        {"label": "R² (CAPM)", "value": dec_fmt(results["r_2"]), "positive": None},
    ]

def display_results(returns: pd.DataFrame, window: int = 63):
    results = calculations.calculate_all(returns, window)
    benchmark_data = {
        "cagr": pct_fmt(results["benchmark_data"]["cagr"]),
        "sharpe": dec_fmt(results["benchmark_data"]["sharpe"]),
        "volatility": pct_fmt(results["benchmark_data"]["volatility"]),
        "mdd": pct_fmt(results["benchmark_data"]["mdd"]["mdd"])
    }
    
    return render_template(
        "dashboard.html",
        nobs = len(returns),
        start_date = returns["date"][0],
        end_date = returns["date"][len(returns) - 1],
        general_data = display_general_data(results),
        graph_html = graphs.display_all_charts(results, window),
        benchmark_data = benchmark_data,
        factor_regressions = results["regressions"],
    )

@app.route('/')
def index():
    return render_template("index.html")

@app.route("/result", methods=["POST"])
def calculate():
    try:
        window = int(request.form.get("window", DEFAULT_WINDOW))
    except (TypeError, ValueError):
        window = DEFAULT_WINDOW
    if window not in ALLOWED_WINDOWS:
        window = DEFAULT_WINDOW
    
    try:
        file = request.files.get("file")
        if file is None or file.filename == "":
            return render_template(
                "index.html", error="Please choose a CSV file or click 'Load sample data'."), 400
        returns = calculations.load_csv(file.read())
        return display_results(returns, window)
    except Exception as exc:
        return render_template("index.html", error=f"Could not analyze that file: {exc}"), 400

if __name__ == "__main__":
    app.run(debug=True, port=5000)