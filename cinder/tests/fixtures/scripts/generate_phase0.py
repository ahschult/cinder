#!/usr/bin/env python3
"""
Generate Phase 0-2 fixtures for cinder correctness tests.

Reference environment: see requirements.txt alongside this script.
Outputs:
  tests/fixtures/air_passengers.csv
  tests/fixtures/air_passengers_reference.json
  tests/fixtures/sunspots.csv
  tests/fixtures/sunspots_reference.json
  tests/fixtures/light_curve.csv
  tests/fixtures/light_curve_reference.json

Run from the crate root:
  python tests/fixtures/scripts/generate_phase0.py
"""

import json
import os
import numpy as np
import pandas as pd
from statsmodels.datasets import sunspots
from statsmodels.tsa.stattools import acf as sm_acf, pacf as sm_pacf
from statsmodels.tsa.stattools import adfuller, kpss
from statsmodels.stats.diagnostic import acorr_ljungbox

# ── Output directory ─────────────────────────────────────────────────────────

OUT = os.path.join(os.path.dirname(__file__), "..")

# ── Air Passengers ───────────────────────────────────────────────────────────
# Box-Jenkins monthly airline passenger series, Jan 1949 – Dec 1960.

AIR_PASSENGERS = [
    112, 118, 132, 129, 121, 135, 148, 148, 136, 119, 104, 118,
    115, 126, 141, 135, 125, 149, 170, 170, 158, 133, 114, 140,
    145, 150, 178, 163, 172, 178, 199, 199, 184, 162, 146, 166,
    171, 180, 193, 181, 183, 218, 230, 242, 209, 191, 172, 194,
    196, 196, 236, 235, 229, 243, 264, 272, 237, 211, 180, 201,
    204, 188, 235, 227, 234, 264, 302, 293, 259, 229, 203, 229,
    242, 233, 267, 269, 270, 315, 364, 347, 312, 274, 237, 278,
    284, 277, 317, 313, 318, 374, 413, 405, 355, 306, 271, 306,
    315, 301, 356, 348, 355, 422, 465, 467, 404, 347, 305, 336,
    340, 318, 362, 348, 363, 435, 491, 505, 404, 359, 310, 337,
    360, 342, 406, 396, 420, 472, 548, 559, 463, 407, 362, 405,
    417, 391, 419, 461, 472, 535, 622, 606, 508, 461, 390, 432,
]

ap = np.array(AIR_PASSENGERS, dtype=float)

# Save CSV
ap_df = pd.DataFrame({
    "month": pd.date_range("1949-01", periods=144, freq="MS").strftime("%Y-%m"),
    "passengers": AIR_PASSENGERS,
})
ap_df.to_csv(os.path.join(OUT, "air_passengers.csv"), index=False)
print("Written: air_passengers.csv")

# Reference outputs
lags = 24
acf_vals, acf_ci = sm_acf(ap, nlags=lags, alpha=0.05)
pacf_vals, pacf_ci = sm_pacf(ap, nlags=lags, alpha=0.05)
lb = acorr_ljungbox(ap, lags=list(range(1, lags + 1)), return_df=True)
adf_result = adfuller(ap, autolag="AIC")

ap_ref = {
    "series": "air_passengers",
    "n": len(ap),
    "acf": acf_vals[1:].tolist(),           # drop lag-0 (always 1.0)
    "acf_conf_lower": (acf_ci[1:, 0] - acf_vals[1:]).tolist(),
    "acf_conf_upper": (acf_ci[1:, 1] - acf_vals[1:]).tolist(),
    "pacf": pacf_vals[1:].tolist(),
    "ljung_box_q": lb["lb_stat"].tolist(),
    "ljung_box_p": lb["lb_pvalue"].tolist(),
    "adf_statistic": adf_result[0],
    "adf_pvalue": adf_result[1],
    "adf_lags": adf_result[2],
    "adf_critical_values": {
        "1pct": adf_result[4]["1%"],
        "5pct": adf_result[4]["5%"],
        "10pct": adf_result[4]["10%"],
    },
    "tolerance": {
        "acf": 1e-6,
        "pacf": 1e-6,
        "ljung_box_q": 1e-6,
        "ljung_box_p": 1e-4,
        "adf_statistic": 1e-4,
    },
}
with open(os.path.join(OUT, "air_passengers_reference.json"), "w") as f:
    json.dump(ap_ref, f, indent=2)
print("Written: air_passengers_reference.json")

# ── Sunspots ─────────────────────────────────────────────────────────────────
# Annual sunspot counts from statsmodels.datasets.sunspots (Wolfer series).

ss_data = sunspots.load_pandas().data
ss = ss_data["SUNACTIVITY"].values.astype(float)

ss_df = pd.DataFrame({
    "year": ss_data["YEAR"].astype(int).values,
    "sunspots": ss_data["SUNACTIVITY"].values,
})
ss_df.to_csv(os.path.join(OUT, "sunspots.csv"), index=False)
print("Written: sunspots.csv")

acf_ss, acf_ss_ci = sm_acf(ss, nlags=lags, alpha=0.05)
pacf_ss, pacf_ss_ci = sm_pacf(ss, nlags=lags, alpha=0.05)
lb_ss = acorr_ljungbox(ss, lags=[10, 20], return_df=True)
adf_ss = adfuller(ss, autolag="AIC")
adf_ss_cv = adf_ss[4]  # dict: {'1%': ..., '5%': ..., '10%': ...}

try:
    kpss_level = kpss(ss, regression="c", nlags="auto")
    kpss_level_stat = kpss_level[0]
    kpss_level_pvalue = kpss_level[1]
    kpss_level_lags = kpss_level[2]
    kpss_level_cv = kpss_level[3]
except Exception as exc:
    kpss_level_stat = kpss_level_pvalue = kpss_level_lags = kpss_level_cv = None
    print(f"  KPSS Level failed: {exc}")

try:
    kpss_trend = kpss(ss, regression="ct", nlags="auto")
    kpss_trend_stat = kpss_trend[0]
    kpss_trend_pvalue = kpss_trend[1]
    kpss_trend_lags = kpss_trend[2]
    kpss_trend_cv = kpss_trend[3]
except Exception as exc:
    kpss_trend_stat = kpss_trend_pvalue = kpss_trend_lags = kpss_trend_cv = None
    print(f"  KPSS Trend failed: {exc}")

ss_ref = {
    "series": "sunspots",
    "n": len(ss),
    "acf": acf_ss[1:].tolist(),
    "pacf": pacf_ss[1:].tolist(),
    "ljung_box_lags": [10, 20],
    "ljung_box_q": lb_ss["lb_stat"].tolist(),
    "ljung_box_p": lb_ss["lb_pvalue"].tolist(),
    "adf_statistic": adf_ss[0],
    "adf_pvalue": adf_ss[1],
    "adf_lags": adf_ss[2],
    "adf_critical_values": {
        "1pct": adf_ss_cv["1%"],
        "5pct": adf_ss_cv["5%"],
        "10pct": adf_ss_cv["10%"],
    },
    "kpss_level_statistic": kpss_level_stat,
    "kpss_level_pvalue": kpss_level_pvalue,
    "kpss_level_lags": kpss_level_lags,
    "kpss_level_critical_values": kpss_level_cv,
    "kpss_trend_statistic": kpss_trend_stat,
    "kpss_trend_pvalue": kpss_trend_pvalue,
    "kpss_trend_lags": kpss_trend_lags,
    "kpss_trend_critical_values": kpss_trend_cv,
    "tolerance": {
        "acf": 1e-6,
        "ljung_box_q": 1e-6,
        "ljung_box_p": 1e-4,
        "adf_statistic": 1e-4,
        "kpss_statistic": 1e-4,
    },
}
with open(os.path.join(OUT, "sunspots_reference.json"), "w") as f:
    json.dump(ss_ref, f, indent=2)
print("Written: sunspots_reference.json")

# ── Light Curve ──────────────────────────────────────────────────────────────
# Simulated unevenly sampled light curve for Lomb-Scargle validation.

rng = np.random.default_rng(42)
n_lc = 200
t_lc = np.sort(rng.uniform(0, 100, n_lc))
true_period = 7.3
true_freq = 1.0 / true_period
y_lc = (
    2.5 * np.sin(2 * np.pi * true_freq * t_lc)
    + 0.8 * np.cos(2 * np.pi * 2 * true_freq * t_lc)
    + rng.normal(0, 0.3, n_lc)
)

lc_df = pd.DataFrame({"t": t_lc, "y": y_lc})
lc_df.to_csv(os.path.join(OUT, "light_curve.csv"), index=False)
print("Written: light_curve.csv")

# Lomb-Scargle reference via astropy
try:
    from astropy.timeseries import LombScargle
    freqs = np.linspace(0.01, 1.0, 1000)
    ls = LombScargle(t_lc, y_lc)
    power = ls.power(freqs)
    peak_idx = int(np.argmax(power))
    peak_freq = float(freqs[peak_idx])
    lc_ref = {
        "series": "light_curve",
        "n": n_lc,
        "true_period": true_period,
        "true_frequency": true_freq,
        "ls_peak_frequency": peak_freq,
        "ls_peak_period": 1.0 / peak_freq,
        "ls_freqs": freqs.tolist(),
        "ls_power": power.tolist(),
        "tolerance": {"peak_frequency": 0.01},
    }
except ImportError:
    lc_ref = {
        "series": "light_curve",
        "n": n_lc,
        "true_period": true_period,
        "true_frequency": true_freq,
        "note": "astropy not available; re-run with astropy installed to get LS reference",
    }

with open(os.path.join(OUT, "light_curve_reference.json"), "w") as f:
    json.dump(lc_ref, f, indent=2)
print("Written: light_curve_reference.json")

print("\nAll Phase 0 fixtures generated successfully.")
