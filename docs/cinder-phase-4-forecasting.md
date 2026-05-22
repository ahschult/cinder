# cinder — Phase 4: Forecasting

Two families: exponential smoothing and ARIMA. The smoothing methods are deterministic given their parameters and stay in the WASM-minimal core. ARIMA is built as a parameterization of the Phase 3 state-space — which gives it missing-data handling and the log-likelihood for free — and is the first place the general optimizer enters, behind the `fit` feature. This is the heaviest phase in v0.1; budget accordingly.

**Tolerance reminder.** Smoothing *given fixed parameters* is deterministic → validate to `1e-4`. ARIMA *fitting* is an optimization → validate on **log-likelihood and point forecasts**, not on raw coefficients, because the likelihood surface is flat near the optimum and correct implementations disagree on coefficients.

---

## Overview

| Step | Module | What Gets Built |
|------|--------|-----------------|
| 4.1 | `src/forecast/mod.rs` | `ForecastPoint`, minimal `Forecaster` trait, seasonal reuse |
| 4.2 | `src/forecast/smoothing.rs` | SES, Holt, Holt-Winters (deterministic) |
| 4.3 | `src/forecast/smoothing.rs` | `optimize_ses` (Brent); Holt/HW fit (`fit` feature) |
| 4.4 | `src/forecast/arima.rs` | ARIMA state-space construction |
| 4.5 | `src/forecast/arima.rs` | `arima_fit` (MLE via Kalman, `fit` feature) |
| 4.6 | `src/forecast/arima.rs` | `forecast`, `auto_arima` (stretch) |
| 4.7 | Validation | Smoothing to `1e-4`; ARIMA on log-likelihood + forecasts |

---

## Step 4.1 — Shared Forecasting Types (`src/forecast/mod.rs`)

**4.1.1 — Define `ForecastPoint`.** `{ point: f64, lower: f64, upper: f64 }` — the point forecast and its 95% prediction interval. Used by every forecaster.

**4.1.2 — Reuse the seasonal enum.** Holt-Winters and classical decomposition share the same additive/multiplicative distinction; reuse `DecompositionModel` from Phase 2 rather than defining a second `SeasonalModel`. Document the reuse so the public API has one concept, not two.

**4.1.3 — Define a minimal `Forecaster` trait.** `trait Forecaster { fn forecast(&self, h: usize) -> Vec<ForecastPoint>; }`. Keep it deliberately minimal — resist adding `fit`, `residuals`, etc. to the trait now. Each fitted model exposes those as inherent methods; the trait exists only so callers can hold heterogeneous forecasters. (Premature trait abstraction was an identified risk; this is the smallest useful version.)

---

## Step 4.2 — Exponential Smoothing, Deterministic Core (`src/forecast/smoothing.rs`)

All three functions are pure and WASM-safe — no optimizer.

**4.2.1 — Define `SmoothedResult`.** `{ fitted: Vec<f64>` (one-step-ahead in-sample fit), `level: f64`, `trend: Option<f64>`, `seasonal: Option<Vec<f64>>` (final states for forecasting), `sse: f64`, `warnings: Vec<CinderWarning> }`. Implement `Forecaster` for it (or return forecasts directly — pick one and document).

**4.2.2 — `ses`.** `fn ses(xs: &[f64], alpha: f64) -> Result<SmoothedResult, CinderError>` — Simple Exponential Smoothing. Validate `0 ≤ alpha ≤ 1` (`InvalidParameter` otherwise). The recursion `ℓ_t = α·x_t + (1−α)·ℓ_{t−1}`; the h-step forecast is the flat final level.

**4.2.3 — `holt`.** `fn holt(xs: &[f64], alpha: f64, beta: f64) -> Result<SmoothedResult, CinderError>` — Holt's linear trend method. Forecast is `ℓ + h·b`. Validate both parameters in `[0,1]`.

**4.2.4 — `holt_winters`.** `fn holt_winters(xs: &[f64], alpha: f64, beta: f64, gamma: f64, period: usize, model: DecompositionModel) -> Result<SmoothedResult, CinderError>`. Initialize the seasonal indices from the first one or two full cycles. Forecast applies the recycled seasonal component additively or multiplicatively. Validate `period ≥ 2`, `n ≥ 2·period`, and all three smoothing parameters in `[0,1]`.

**4.2.5 — WASM note.** These three functions and `optimize_ses` (Step 4.3.1) compile in the WASM-minimal core. Only the multivariate Holt/HW fitting (Step 4.3.2) requires the `fit` feature.

**4.2.6 — Edge tests.** Out-of-range parameters return `InvalidParameter`; `holt_winters` with `n < 2·period` returns `InsufficientObservations`; a multiplicative model on a non-positive series returns `InvalidParameter`.

---

## Step 4.3 — Parameter Optimization

**4.3.1 — `optimize_ses` via Brent.** `fn optimize_ses(xs: &[f64]) -> Result<(f64, SmoothedResult), CinderError>` — fit `alpha` by minimizing in-sample SSE with `internal::optimize::brent_minimize` on `[0,1]`. One parameter, so Brent suffices and there is no optimizer dependency — this stays WASM-safe.

**4.3.2 — Holt / Holt-Winters fitting (`fit` feature).** `#[cfg(feature = "fit")]` `optimize_holt` (2 params) and `optimize_holt_winters` (3 params) minimize SSE over the bounded `[0,1]` cube using `argmin`. Multivariate coordinate descent on coupled smoothing parameters is unreliable, so depend out the optimization rather than hand-roll it. These are not in the WASM-minimal core.

**4.3.3 — Validation class.** Optimized parameters are validated by **SSE and forecasts**, not by exact parameter match — the SSE surface for smoothing is shallow and multiple parameter sets fit nearly identically.

---

## Step 4.4 — ARIMA State-Space Construction (`src/forecast/arima.rs`)

**4.4.1 — Record the differencing decision.** v0.1 **pre-differences** the series `d` times and fits an ARMA(p,q) state-space on the differenced data; forecasts are integrated back to levels. Document the limitation explicitly: point forecasts integrate back exactly, but level-scale prediction intervals are approximate. Exact diffuse initialization (Durbin-Koopman) for correct level-scale intervals is a v0.2 item. This decision shapes the public `forecast` API, so it is locked here, before implementation.

**4.4.2 — Build the companion-form state-space.** `fn arima_state_space(ar: &[f64], ma: &[f64]) -> LinearStateSpace` constructing the Harvey/Hamilton companion form for ARMA(p,q): state dimension `r = max(p, q+1)`, `F` the companion matrix carrying the AR coefficients, `H = [1, 0, …, 0]`, and a rank-one `Q` built from the MA coefficients and the innovation variance. Match the `statsmodels` SARIMAX state-space representation so the log-likelihoods are directly comparable. Reuse `LinearStateSpace::scalar_obs`.

**4.4.3 — Enforce stationarity/invertibility by reparameterization.** Use the Jones (1980) transformation to map an *unconstrained* optimizer vector to stationary AR and invertible MA coefficients. This turns the constrained MLE into an unconstrained one and matches how `statsmodels` keeps iterates in the valid region. Implement the forward (constrained → unconstrained) and inverse transforms with unit tests round-tripping known coefficient sets.

---

## Step 4.5 — ARIMA Fitting (`src/forecast/arima.rs`, `fit` feature)

**4.5.1 — Signature.** `#[cfg(feature = "fit")]` `fn arima_fit(xs: &[f64], p: usize, d: usize, q: usize) -> Result<ArimaFitted, CinderError>`.

**4.5.2 — Difference.** Apply `internal::moments::diff` `d` times; validate enough observations remain (`InsufficientObservations` naming the post-differencing count).

**4.5.3 — Objective function.** Given a candidate (Jones-transformed) parameter vector, back-transform to AR/MA coefficients, build the state-space via `arima_state_space`, run `kalman_filter`, and return the negative log-likelihood. Concentrate the innovation variance `σ²` out of the likelihood analytically so the optimizer searches only the AR/MA parameters.

**4.5.4 — Starting values.** Use Hannan-Rissanen initial estimates (fit a long AR by OLS, regress on its residuals for the MA terms) as the optimizer start; fall back to zeros if HR is ill-conditioned. Good starting values are the difference between matching `statsmodels` and diverging.

**4.5.5 — Optimize.** Minimize the objective with `argmin` (unconstrained, since Jones handles the constraints). On completion, back-transform to report the AR/MA coefficients and recover `σ²`. Emit `ConvergenceSlowed` if the optimizer used more than half its iteration budget.

**4.5.6 — Define `ArimaFitted`.** `{ ar: Vec<f64>, ma: Vec<f64>, d: usize, sigma2: f64, log_likelihood: f64, aic: f64, bic: f64, residuals: Vec<f64>` (the Kalman innovations), `n: usize, warnings: Vec<CinderWarning> }`.

**4.5.7 — WASM note.** `arima_fit` is gated behind `fit` and is not part of the WASM-minimal core. `arima_state_space` (deterministic construction) can remain in the core.

---

## Step 4.6 — Forecasting and `auto_arima`

**4.6.1 — `ArimaFitted::forecast`.** `fn forecast(&self, h: usize) -> Vec<ForecastPoint>`. Forecast the ARMA process on the differenced scale via the state-space, then integrate back `d` times (cumulative summation seeded by the last `d` observed levels) for point forecasts. Prediction intervals are computed from the forecast-error variance on the differenced scale and integrated approximately — flagged per Step 4.4.1.

**4.6.2 — `auto_arima` (stretch).** `#[cfg(feature = "fit")]` `fn auto_arima(xs: &[f64], max_p: usize, max_q: usize) -> Result<ArimaFitted, CinderError>` — fit the grid `(p ∈ 0..=max_p, d ∈ 0..=2, q ∈ 0..=max_q)`, return the minimum-AIC model. Defer if Phase 4 is running long; a manually-specified `arima_fit` is sufficient for v0.1.

**4.6.3 — Implement `Forecaster` for `ArimaFitted`.** So ARIMA and smoothing results can be held behind the common trait.

---

## Step 4.7 — Validation

**4.7.1 — Smoothing (deterministic).** Holt-Winters fitted values on `air_passengers` (fixed `alpha/beta/gamma`, period 12) match `statsmodels` `ExponentialSmoothing` within `1e-4`.

**4.7.2 — ARIMA log-likelihood.** For a fixed `(p,d,q)` on `air_passengers`, the log-likelihood at the `statsmodels`-fitted coefficients matches `statsmodels` within `1e-3` relative. This isolates the *state-space and Kalman likelihood* from the *optimizer* — if this fails, the model construction is wrong, not the fit.

**4.7.3 — ARIMA forecasts.** `arima_fit` followed by `forecast(12)` produces point forecasts matching `statsmodels` within a stated tolerance; AIC/BIC match within `1e-2`. Coefficients are reported as informational only — do not assert on them.

**4.7.4 — Edge tests.** `d` larger than the series length returns `InsufficientObservations`; `p = q = 0, d = 1` reduces to a random walk and forecasts a flat line at the last level; the Jones transform round-trips known coefficients to `1e-10`.

---

## Phase 4 Completion Checklist

- `ses`, `holt`, `holt_winters`, `optimize_ses` implemented and WASM-safe; re-exported from `cinder::`.
- `optimize_holt`/`optimize_holt_winters` and `arima_fit`/`auto_arima` gated behind `fit`; absent from the WASM-minimal build.
- ARIMA built as a `LinearStateSpace` parameterization reusing the Phase 3 filter — no separate filter implementation.
- Jones reparameterization round-trips known coefficients; stationarity/invertibility enforced without constrained optimization.
- Smoothing validated to `1e-4`; ARIMA validated on **log-likelihood and forecasts** (coefficients informational), with the LL-at-fixed-coefficients test isolating construction from fitting.
- Pre-difference decision and its prediction-interval limitation documented on the public `forecast` API.
- `cargo build --target wasm32-unknown-unknown --no-default-features` still succeeds.
- Clippy, fmt, docs, and the full test suite green in CI (including `--features fit`).
