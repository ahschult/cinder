# Test Fixtures

This directory contains reference datasets and their expected algorithm outputs,
used to validate `cinder` against Python's `statsmodels`, `arch`, and `astropy`.

## Generating fixtures

Fixtures must be generated once using the pinned Python environment:

```bash
# Install uv if not present: curl -LsSf https://astral.sh/uv/install.sh | sh
uv venv tests/fixtures/scripts/.venv --python 3.12
uv pip install --python tests/fixtures/scripts/.venv/bin/python \
  -r tests/fixtures/scripts/requirements.txt
tests/fixtures/scripts/.venv/bin/python tests/fixtures/scripts/generate_phase0.py
```

The pinned versions in `requirements.txt` are authoritative. Do not upgrade
without re-generating all `*_reference.json` files — `statsmodels` has changed
ADF lag-selection defaults and ARIMA backends across releases.

## Files

| File | Series | Used by |
|------|--------|---------|
| `air_passengers.csv` | Monthly airline passengers, Jan 1949 – Dec 1960 | ACF, decomposition, Holt-Winters |
| `air_passengers_reference.json` | ACF/PACF/ADF/Ljung-Box reference | `tests/acf_correctness.rs` |
| `sunspots.csv` | Annual Wolfer sunspot counts | ADF, KPSS |
| `sunspots_reference.json` | ACF/ADF/KPSS reference | `tests/adf_correctness.rs` |
| `light_curve.csv` | Simulated unevenly-sampled light curve | Lomb-Scargle |
| `light_curve_reference.json` | Lomb-Scargle reference | `tests/spectral_correctness.rs` |

## Tolerance policy

| Algorithm class | Tolerance |
|-----------------|-----------|
| Deterministic (ACF, decomposition, Kalman given fixed params) | absolute `1e-6` |
| Documented lower-precision steps (ADF statistic, STL) | absolute `1e-4` |
| Fitting (ARIMA, GARCH) | log-likelihood and forecasts only; not raw coefficients |

See `CONTRIBUTING.md` for the full tolerance policy.
