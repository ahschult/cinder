# cinder — Phase 5: Volatility

One model in v0.1: GARCH(1,1) with a constant mean and Gaussian innovations — the `arch` library default. Small in surface, but matching `arch` on log-likelihood hinges entirely on two conventions most implementations get silently wrong: the variance-recursion seed (`h₀` backcast) and the parameter constraints. EGARCH, GJR-GARCH, and DCC are deferred to v0.2.

**Tolerance reminder.** GARCH fitting is an optimization → validate on **log-likelihood and forecast variances**, not on raw `(ω, α, β)`. The likelihood is flat enough near the optimum that correct implementations disagree on coefficients.

---

## Overview

| Step | Module | What Gets Built |
|------|--------|-----------------|
| 5.1 | `src/volatility/garch.rs` | `GarchFitted`, result types |
| 5.2 | `src/volatility/garch.rs` | Conditional-variance recursion + `h₀` backcast |
| 5.3 | `src/volatility/garch.rs` | Gaussian log-likelihood objective |
| 5.4 | `src/volatility/garch.rs` | Constraint reparameterization |
| 5.5 | `src/volatility/garch.rs` | `garch_fit` (MLE via `argmin`, `fit` feature) |
| 5.6 | `src/volatility/garch.rs` | Variance forecasting |
| 5.7 | Validation | `sp500_returns` fixture vs `arch` |

Create `src/volatility/mod.rs` and re-export the public function and types from `lib.rs`.

---

## Step 5.1 — Result Types (`src/volatility/garch.rs`)

**5.1.1 — Define `GarchFitted`.** `{ mu: f64` (constant mean), `omega: f64, alpha: f64, beta: f64, sigma2: Vec<f64>` (the fitted conditional-variance path), `log_likelihood: f64, aic: f64, bic: f64, n: usize, warnings: Vec<CinderWarning> }`. The persistence `alpha + beta` and unconditional variance `omega / (1 − alpha − beta)` are exposed as accessor methods, not stored.

**5.1.2 — Define `VarianceForecast`.** `{ variance: Vec<f64>` (h-step-ahead conditional variances), `horizon: usize }`. Volatility forecasts are about variance, not a point/interval like `ForecastPoint`, so this is a distinct type.

---

## Step 5.2 — Conditional Variance Recursion and `h₀` Backcast

**5.2.1 — Implement the recursion.** Given returns `r`, mean `μ`, and `(ω, α, β)`: residuals `ε_t = r_t − μ`, then `σ²_t = ω + α·ε²_{t−1} + β·σ²_{t−1}` for `t ≥ 1`. This is a `pub(crate)` helper reused by the objective and the forecaster.

**5.2.2 — Implement the `h₀` backcast (the matching-critical step).** The recursion needs a seed for `ε²_0` and `σ²_0`. Match `arch`'s default backcast: an exponentially weighted average of the initial squared residuals, `backcast = Σ_j w_j · ε²_j` with geometric weights (decay ≈ 0.94, truncation `τ = min(75, n)`, weights normalized to sum to 1). Seed both `ε²_0` and `σ²_0` with this value. Document this explicitly with a reference to `arch`'s source — **you cannot match `arch`'s log-likelihood without reproducing this convention**, and a naive sample-variance seed will be close but never exact.

**5.2.3 — Unit test the backcast and recursion.** Confirm the backcast value on a known short series matches a hand computation; confirm the recursion reproduces a known `σ²` path for fixed parameters.

---

## Step 5.3 — Log-Likelihood Objective

**5.3.1 — Implement the Gaussian log-likelihood.** For fixed `(μ, ω, α, β)`, run the recursion and accumulate `ℓ = Σ_t −0.5·[ln(2π) + ln(σ²_t) + ε²_t / σ²_t]`. This `pub(crate)` function is the objective the optimizer maximizes (minimize its negative).

**5.3.2 — Guard against degenerate variance.** If any `σ²_t ≤ 0` arises during evaluation (only possible if a constraint is violated), return a large penalty rather than `NaN`, so the optimizer is repelled from the invalid region instead of crashing.

---

## Step 5.4 — Constraint Reparameterization

**5.4.1 — Map constraints to an unconstrained space.** GARCH requires `ω > 0`, `α ≥ 0`, `β ≥ 0`, and `α + β < 1` (covariance stationarity). Reparameterize so the optimizer is unconstrained: `ω = exp(θ_ω)`; `s = sigmoid(θ_s) ∈ (0,1)` is the persistence `α + β`; `p = sigmoid(θ_p) ∈ (0,1)` splits it, giving `α = s·p`, `β = s·(1−p)`. `μ` is unconstrained. Implement forward and inverse transforms with a round-trip unit test.

**5.4.2 — Note on variance targeting.** Fixing `ω = (1 − α − β)·sample_variance` reduces the problem by one dimension and stabilizes fitting, but `arch`'s default does **not** use it. Default to full MLE to match `arch`; expose variance targeting as a v0.2 option if desired.

---

## Step 5.5 — `garch_fit` (`fit` feature)

**5.5.1 — Signature.** `#[cfg(feature = "fit")]` `fn garch_fit(returns: &[f64]) -> Result<GarchFitted, CinderError>`. Validate `check_finite` and a minimum length (e.g. `n ≥ 100`, with `ShortSeries` warning below a comfortable threshold).

**5.5.2 — Starting values.** `μ₀` = sample mean; persistence start ≈ 0.9 split as `α ≈ 0.05, β ≈ 0.90` (typical for financial returns); `ω₀ = (1 − α₀ − β₀)·sample_variance`. Transform these to the unconstrained space as the optimizer start.

**5.5.3 — Optimize.** Minimize the negative log-likelihood (Step 5.3) over the unconstrained parameters with `argmin`. Back-transform the solution to `(μ, ω, α, β)`, recompute the fitted `σ²` path, and compute AIC/BIC. Emit `ConvergenceSlowed` if the optimizer used more than half its iteration budget.

**5.5.4 — WASM note.** `garch_fit` is gated behind `fit` and is not part of the WASM-minimal core. The recursion and forecast helpers (deterministic given parameters) can remain in the core.

---

## Step 5.6 — Variance Forecasting

**5.6.1 — Implement `forecast`.** `fn forecast(&self, h: usize) -> VarianceForecast`. The 1-step forecast is `σ²_{T+1} = ω + α·ε²_T + β·σ²_T`. For `k ≥ 2`, since `E[ε²] = σ²`, the recursion becomes `σ²_{T+k} = ω + (α + β)·σ²_{T+k−1}`, which decays geometrically toward the unconditional variance `ω/(1 − α − β)`. Return the `h`-length path.

**5.6.2 — Test the forecast limit.** Confirm long-horizon forecasts converge to the unconditional variance and that a near-unit persistence (`α + β → 1`) decays very slowly (spot check).

---

## Step 5.7 — Validation

**5.7.1 — Generate the fixture.** Generate `sp500_returns.csv` (daily log returns) and `sp500_returns_reference.json` from `arch` using the pinned environment: the fitted log-likelihood, fitted `σ²` at several indices, AIC/BIC, and a multi-step variance forecast. Record the exact `arch` version.

**5.7.2 — Log-likelihood at fixed coefficients.** Evaluate cinder's log-likelihood at `arch`'s fitted `(μ, ω, α, β)` and match within `1e-3` relative. This isolates the recursion + backcast from the optimizer — if it fails, the backcast convention (Step 5.2.2) is wrong, not the fit.

**5.7.3 — Fitted log-likelihood and forecasts.** `garch_fit` reaches a log-likelihood matching `arch` within `1e-2`; the multi-step variance forecast matches within tolerance. Coefficients are informational only — do not assert on them.

**5.7.4 — Edge tests.** A series shorter than the minimum returns `InsufficientObservations`; constant returns (zero variance) are handled without `NaN` (degenerate-variance guard fires); a series with `NaN` returns `NonFiniteValue`.

---

## Phase 5 Completion Checklist

- `garch_fit` and the result/forecast types implemented and re-exported from `cinder::`.
- `garch_fit` gated behind `fit`; the recursion and forecast helpers remain in the WASM-minimal core.
- The `h₀` backcast reproduces `arch`'s convention and is unit-tested against a hand computation.
- Constraint reparameterization round-trips known parameters; the degenerate-variance guard prevents `NaN`.
- The fixed-coefficient log-likelihood test (5.7.2) passes, isolating construction from fitting.
- Fitted log-likelihood and variance forecasts validated against `arch`; coefficients informational only.
- `sp500_returns` fixture and reference committed with the pinned `arch` version.
- `cargo build --target wasm32-unknown-unknown --no-default-features` still succeeds.
- Clippy, fmt, docs, and the full test suite green in CI (including `--features fit`).
