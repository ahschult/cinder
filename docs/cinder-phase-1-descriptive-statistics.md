# cinder — Phase 1: Descriptive Statistics

The first phase that produces numerical results. These are the most-used entry points — a practitioner checking stationarity or reading ACF/PACF to identify model order hits these before anything else. Everything here is deterministic and validated to `1e-6`/`1e-4`; no optimizer is required.

---

## Overview

| Step | Module | What Gets Built |
|------|--------|-----------------|
| 1.1 | `src/stats/acf.rs` | ACF |
| 1.2 | `src/stats/acf.rs` | PACF (Levinson-Durbin) |
| 1.3 | `src/stats/acf.rs` | Ljung-Box portmanteau test |
| 1.4 | `src/stats/stationarity.rs` | ADF test |
| 1.5 | `src/stats/stationarity.rs` | KPSS test |
| 1.6 | `src/stats/spectral.rs` | Periodogram, Lomb-Scargle, peaks (`spectral` feature, stretch) |

Create `src/stats/mod.rs` declaring the submodules and re-export the public functions and result structs from `lib.rs`.

---

## Step 1.1 — Autocorrelation Function (`src/stats/acf.rs`)

**1.1.1 — Define `AcfResult`.** Fields: `values: Vec<f64>` (lag 0..=lags), `confidence: Vec<f64>` (±band per lag), `lags: usize`, `n: usize`, `warnings: Vec<CinderWarning>`. Derive `Debug, Clone`.

**1.1.2 — Implement `acf`.** `fn acf(xs: &[f64], lags: usize) -> Result<AcfResult, CinderError>`. At entry call `check_finite` and `check_min_len(xs, lags + 2, "acf")`. Demean the series via `internal::moments::demean`. Compute autocorrelation at each lag with the **biased** estimator (divide by `n`, not `n-k`) to match the `statsmodels` default. Lag 0 is exactly `1.0`.

**1.1.3 — Confidence bounds.** Populate `confidence` with the constant white-noise band `±1.96 / sqrt(n)` (the simple bound `statsmodels` plots by default). Document in the doc comment that this is the white-noise approximation, not the Bartlett band.

**1.1.4 — Short-series warning.** If `n < lags + 10`, append `ShortSeries { function: "acf", n }` to `warnings` — the estimates at high lags are unreliable but still returned.

**1.1.5 — Validate.** ACF of `air_passengers` to 24 lags matches the reference JSON within `1e-6`.

**1.1.6 — Edge tests.** Empty slice and `n < lags + 2` return `InsufficientObservations`; an all-constant series returns lag-0 = 1 with the documented behavior for higher lags; a series with `NaN` returns `NonFiniteValue`.

---

## Step 1.2 — Partial Autocorrelation Function

**1.2.1 — Define `PacfResult`.** Fields: `values: Vec<f64>` (lag 0..=lags, lag 0 = 1.0), `confidence: Vec<f64>`, `lags: usize`, `n: usize`, `warnings: Vec<CinderWarning>`.

**1.2.2 — Implement `pacf` via Levinson-Durbin.** `fn pacf(xs: &[f64], lags: usize) -> Result<PacfResult, CinderError>`. Compute the ACF internally, then solve the Yule-Walker system with the Levinson-Durbin recursion — the reflection coefficient at each order is the PACF value at that lag. This is `O(lags²)` and needs no matrix inversion or linalg dependency.

**1.2.3 — Confidence bounds.** Same `±1.96 / sqrt(n)` band.

**1.2.4 — Document the near-unit-root edge.** If the recursion's prediction-error variance approaches zero (near-perfect AR fit), values may exceed `|1|`. Clamp is **not** applied; document that this mirrors `statsmodels` and is a signal of near-singularity, and append `ShortSeries` only on the length condition, not on this.

**1.2.5 — Validate.** PACF of `air_passengers` to 24 lags matches the reference within `1e-6`. Cross-check that PACF lag 1 equals ACF lag 1.

---

## Step 1.3 — Ljung-Box Test

**1.3.1 — Define `LjungBoxResult`.** Fields: `statistic: Vec<f64>` (cumulative Q at each lag 1..=lags), `p_value: Vec<f64>`, `lags: usize`, `warnings: Vec<CinderWarning>`.

**1.3.2 — Implement `ljung_box`.** `fn ljung_box(xs: &[f64], lags: usize) -> Result<LjungBoxResult, CinderError>`. Using the ACF, accumulate `Q(h) = n(n+2) · Σ_{k=1..h} r_k² / (n − k)`. The p-value at each `h` is `internal::special::chi_square_sf(Q(h), h as f64)` (degrees of freedom = `h` for a raw series; document that callers testing model residuals must subtract the number of fitted parameters).

**1.3.3 — Validate.** Q-statistic and p-value at lags 10 and 20 on `sunspots` match the reference within `1e-4`.

---

## Step 1.4 — Augmented Dickey-Fuller Test (`src/stats/stationarity.rs`)

**1.4.1 — Define `AdfResult` and `AdfRegression`.** `AdfRegression` enum: `Constant`, `ConstantTrend`, `None`. `AdfResult` fields: `statistic: f64`, `p_value: f64`, `used_lag: usize`, `critical_values: [(f64, f64); 3]` (1%/5%/10%), `regression: AdfRegression`, `warnings: Vec<CinderWarning>`.

**1.4.2 — Build the ADF design matrix.** For a chosen lag `p`, the regression is `Δy_t = α + βt + γ·y_{t-1} + Σ_{i=1..p} δ_i·Δy_{t-i} + ε_t`, with the `α`/`βt` columns included per `AdfRegression`. Construct `X` (row-major) and `y = Δy_t` using `internal::moments::diff`.

**1.4.3 — OLS via normal equations.** Form `XᵀX` and `Xᵀy` (`internal::linalg::matmul`/`matvec`/`transpose`), factor `XᵀX` with `cholesky_factor`, solve with `cholesky_solve`. Compute residual variance, the standard error of `γ̂`, and the ADF t-statistic `γ̂ / se(γ̂)`.

**1.4.4 — AIC-optimal lag selection.** `fn adf_test(xs: &[f64], lags: Option<usize>, regression: AdfRegression) -> Result<AdfResult, CinderError>`. When `lags` is `None`, fit for `p = 0..=max_lags` (default `max_lags = floor(12·(n/100)^0.25)`, the `statsmodels` default) on a **common sample** so the AICs are comparable, and select the minimum-AIC lag. Record it in `used_lag`.

**1.4.5 — MacKinnon p-value and critical values.** Store the MacKinnon (2010) response-surface coefficients as a `static` table keyed by `AdfRegression`. Interpolate the p-value from the test statistic and fill the three critical values. Commit the table values into the reference JSON so they are validated, not just the statistic.

**1.4.6 — Validate.** ADF statistic on `sunspots` matches `statsmodels` within `1e-4`; the interpolated p-value matches within `1e-3`.

---

## Step 1.5 — KPSS Test

**1.5.1 — Define `KpssRegression` and `KpssResult`.** `KpssRegression` enum: `Level`, `Trend`. `KpssResult` fields: `statistic: f64`, `p_value: f64`, `lag_truncation: usize`, `critical_values: [(f64, f64); 4]` (10%/5%/2.5%/1%), `regression: KpssRegression`, `warnings: Vec<CinderWarning>`.

**1.5.2 — Detrend.** For `Level`, subtract the mean; for `Trend`, regress on `[1, t]` via the OLS path from Step 1.4 and take residuals `e_t`. Form the partial sums `S_t = Σ_{i=1..t} e_i`.

**1.5.3 — Newey-West long-run variance.** Implement the Bartlett-kernel estimator `σ̂² = γ₀ + 2·Σ_{j=1..L} (1 − j/(L+1))·γ_j` of the residuals, with default lag truncation `L = floor(4·(n/100)^0.25)`. Record `L` in `lag_truncation`.

**1.5.4 — Statistic and critical values.** `KPSS = (Σ_t S_t²) / (n²·σ̂²)`. Store the Kwiatkowski et al. (1992) asymptotic critical-value table per regression type; report the p-value as the bracketed bound (KPSS tables are coarse — document that the p-value is reported as `> 0.10` / `< 0.01` outside the tabulated range rather than extrapolated).

**1.5.5 — Validate.** KPSS statistic on `sunspots` (both `Level` and `Trend`) matches `statsmodels` within `1e-4`.

---

## Step 1.6 — Spectral Analysis (`src/stats/spectral.rs`, `spectral` feature — stretch)

Gated behind `#[cfg(feature = "spectral")]`. Deterministic and low-risk; Lomb-Scargle is the differentiator for the astrophysics audience. Defer if Phase 1 is running long.

**1.6.1 — Periodogram.** `fn periodogram(xs: &[f64]) -> Result<PeriodogramResult, CinderError>` via `rustfft`. **Specify and document the convention:** mean-subtract (no taper) and normalize so it matches `scipy.signal.periodogram(..., detrend='constant', window='boxcar')`. `PeriodogramResult` carries `frequency: Vec<f64>` and `power: Vec<f64>`.

**1.6.2 — Lomb-Scargle.** `fn lomb_scargle(t: &[f64], y: &[f64], freqs: &[f64]) -> Result<LombScargleResult, CinderError>` for unevenly sampled data — `t` and `y` need not be evenly spaced. Use the standard normalized form. Validate against `astropy` on `light_curve` within `1e-4`.

**1.6.3 — Peak finding.** `fn find_peaks(power: &[f64], freqs: &[f64], threshold: f64) -> Vec<Peak>` where `Peak { frequency, power }`. A peak is a strict local maximum above `threshold`; return sorted by power descending.

**1.6.4 — Validate.** The recovered dominant period on `light_curve` matches the injected period within tolerance; periodogram total power matches `scipy` within `1e-4`.

---

## Phase 1 Completion Checklist

- `acf`, `pacf`, `ljung_box`, `adf_test`, `kpss_test` implemented and re-exported from `cinder::`.
- All five validated against the pinned reference within their tolerance class.
- ADF and KPSS critical-value tables cross-checked against the reference JSON (not just the statistic).
- Every function: empty / single-element / `NaN` / too-short inputs return the correct `CinderError`.
- Warnings (where applicable) are carried in the result struct, not printed.
- `cargo build --target wasm32-unknown-unknown --no-default-features` still succeeds (spectral excluded).
- If built: `spectral` feature compiles, and Lomb-Scargle matches `astropy` on `light_curve`.
- Clippy, fmt, docs, and the full test suite are green in CI.
