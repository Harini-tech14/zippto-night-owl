"""Four-week night-demand forecast.

Series: daily delivered night orders (00:00-04:00 IST) since launch
(28 Sep 2026), ~56 daily observations.

Method: additive Holt-Winters exponential smoothing (level + damped linear
trend + weekly seasonality, period=7), fitted by minimising SSE over the
smoothing parameters with scipy. Implemented in-file because statsmodels is
binary-incompatible with the environment's numpy — the method is standard
and fully transparent. Prediction intervals use residual sigma with
sqrt(horizon) widening.

Caveat encoded in output: the free-delivery experiment lift was decaying
through week 16, so the forecast assumes current demand persists; if the
promo effect keeps fading, actuals may land below the point forecast.

Outputs:
  reports/forecast_4week.csv   date, forecast, pi bounds
  reports/forecast_summary.json  point forecast totals + method notes
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize

ROOT = Path(__file__).resolve().parent.parent
PROC = ROOT / "data" / "processed"
REP = ROOT / "reports"
REP.mkdir(exist_ok=True)

SEASON = 7  # weekly seasonality on daily data


def hw_sse(params, y, m=SEASON):
    """SSE of additive Holt-Winters with damped trend."""
    alpha, beta, gamma, phi = params
    n = len(y)
    # init: level = mean of first season, trend = 0, seasonal = detrended mean
    level = y[:m].mean()
    trend = 0.0
    seas = np.array([y[i::m].mean() - level for i in range(m)])
    sse = 0.0
    for t in range(n):
        s_idx = t % m
        fitted = level + phi * trend + seas[s_idx] if t >= m else level + seas[s_idx]
        err = y[t] - fitted
        sse += err * err
        prev_level = level
        level = alpha * (y[t] - seas[s_idx]) + (1 - alpha) * (level + phi * trend)
        trend = beta * (level - prev_level) + (1 - beta) * phi * trend
        seas[s_idx] = gamma * (y[t] - level - phi * trend) + (1 - gamma) * seas[s_idx]
    return sse


def _hw_run(y, params):
    """One pass of additive damped Holt-Winters. Returns fitted values and
    final (level, trend, seasonal[7]) state."""
    alpha, beta, gamma, phi = params
    m = SEASON
    n = len(y)
    level = float(y[:m].mean())
    trend = 0.0
    seas = np.array([y[i::m].mean() - level for i in range(m)], dtype=float)
    fitted = np.empty(n)
    for t in range(n):
        j = t % m
        trend_term = phi * trend if t >= m else 0.0
        fitted[t] = level + trend_term + seas[j]
        prev_level = level
        level = alpha * (y[t] - seas[j]) + (1 - alpha) * (level + trend_term)
        trend = beta * (level - prev_level) + (1 - beta) * phi * trend
        seas[j] = gamma * (y[t] - level - phi * trend) + (1 - gamma) * seas[j]
    return fitted, level, trend, seas


def hw_forecast(y, h):
    """Fit additive damped Holt-Winters (weekly seasonality); forecast h steps.

    Returns (params, point_forecast, sigma, fitted_values).
    Damped-trend forecast for horizon k: l + b * phi*(1-phi^k)/(1-phi) + s_k.
    """
    bounds = [(0.01, 0.99)] * 3 + [(0.5, 0.999)]
    best = None
    for x0 in ([0.3, 0.1, 0.3, 0.95], [0.6, 0.05, 0.5, 0.9], [0.2, 0.2, 0.2, 0.98]):
        res = minimize(hw_sse, x0, args=(y,), method="L-BFGS-B", bounds=bounds,
                       options={"maxiter": 2000})
        if best is None or res.fun < best.fun:
            best = res
    params = best.x
    fitted, level, trend, seas = _hw_run(y, params)
    alpha, beta, gamma, phi = params
    sigma = float(np.std(y - fitted, ddof=1))

    n = len(y)
    fc = np.empty(h)
    for k in range(1, h + 1):
        trend_sum = phi * (1 - phi ** k) / (1 - phi) if abs(phi - 1) > 1e-9 else k
        fc[k - 1] = level + trend * trend_sum + seas[(n + k - 1) % SEASON]
    return params, fc, sigma, fitted


def main():
    orders = pd.read_parquet(PROC / "orders_clean.parquet",
                             columns=["status", "is_night", "period",
                                      "order_date"])
    night = orders[(orders["status"] == "DELIVERED") & orders["is_night"]
                   & (orders["period"] == "since_launch")]

    daily = (night.groupby("order_date").size()
             .reindex(pd.date_range("2026-09-28", night["order_date"].max(),
                                    freq="D"), fill_value=0)
             .astype(float))
    daily.index = pd.to_datetime(daily.index)

    # additive damped Holt-Winters, weekly seasonality
    params, fc, sigma, fitted_vals = hw_forecast(daily.values, 28)
    alpha, beta, gamma, phi = params
    # approximate 80/95% PIs from residual sigma (normal approx)
    z80, z95 = 1.2816, 1.96
    # widen PI with horizon (simple random-walk style widening)
    h = np.arange(1, 29)
    half80 = z80 * sigma * np.sqrt(h)
    half95 = z95 * sigma * np.sqrt(h)

    last_date = daily.index.max()
    fc_dates = pd.date_range(last_date + pd.Timedelta(days=1), periods=28, freq="D")
    out = pd.DataFrame({
        "date": fc_dates.date,
        "night_orders_forecast": np.round(fc, 1),
        "pi80_lower": np.round(np.clip(fc - half80, 0, None), 1),
        "pi80_upper": np.round(fc + half80, 1),
        "pi95_lower": np.round(np.clip(fc - half95, 0, None), 1),
        "pi95_upper": np.round(fc + half95, 1),
    })
    out.to_csv(REP / "forecast_4week.csv", index=False)

    # benchmark: mean of last 28 observed days
    bench = daily.tail(28).mean()
    summary = {
        "method": "Additive damped Holt-Winters exponential smoothing "
                  "(level + trend + weekly seasonality period=7), "
                  "SSE-minimised, implemented in-file",
        "history_days": len(daily),
        "history_total_night_orders": int(daily.sum()),
        "last_28d_mean_per_day": round(float(bench), 2),
        "forecast_4w_total": round(float(fc.sum()), 1),
        "forecast_4w_daily_mean": round(float(fc.mean()), 2),
        "vs_last28d_pct": round(100 * (fc.sum() / (bench * 28) - 1), 1),
        "pi95_total_lower": round(float(np.clip(fc - half95, 0, None).sum()), 1),
        "pi95_total_upper": round(float((fc + half95).sum()), 1),
        "caveat": "Assumes current demand persists. Free-delivery lift was "
                  "decaying through week 16; if it keeps fading, actuals may "
                  "land below the point forecast.",
        "smoothing_params": {
            "alpha": round(float(alpha), 4),
            "beta": round(float(beta), 4),
            "gamma": round(float(gamma), 4),
            "phi": round(float(phi), 4),
            "residual_sigma": round(sigma, 3),
        },
    }
    (REP / "forecast_summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))
    print("\nFirst/last forecast rows:")
    print(out.head(3).to_string(index=False))
    print(out.tail(3).to_string(index=False))


if __name__ == "__main__":
    main()
