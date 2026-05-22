# cinder — Phase 6: Cointegration

One test in v0.1: the two-variable Engle-Granger two-step procedure, harvested from your pairs engine. This is the smallest phase — essentially one function reusing the OLS and ADF machinery already built, plus its own critical-value table. General-rank Johansen, full VAR, and Granger causality are deferred to v0.2 (Johansen in particular is mostly new work, not a harvest, because a pairs engine only ever ran the rank-1 / two-variable case).

This phase is small enough that it could fold into Phase 5; it is kept separate to match the numbering and because it has a distinct critical-value table that must be validated.

**Tolerance reminder.** The Engle-Granger statistic is deterministic (OLS + ADF) → validate to `1e-4`. The p-value comes from a committed table → validate the table itself against the reference.

---

## Overview

| Step | Module | What Gets Built |
|------|--------|-----------------|
| 6.1 | `src/multivariate/cointegration.rs` | `EngleGrangerResult` |
| 6.2 | `src/multivariate/cointegration.rs` | Cointegrating OLS regression |
| 6.3 | `src/multivariate/cointegration.rs` | ADF on residuals (reusing Phase 1) |
| 6.4 | `src/multivariate/cointegration.rs` | Engle-Granger critical-value table |
| 6.5 | `src/multivariate/cointegration.rs` | `engle_granger` |
| 6.6 | Validation | vs `statsmodels.coint` |

Create `src/multivariate/mod.rs` and re-export the public function and types from `lib.rs`.

---

## Step 6.1 — Result Type

**6.1.1 — Define `EngleGrangerResult`.** `{ statistic: f64` (the ADF t-statistic on the residuals), `p_value: f64, critical_values: [(f64, f64); 3]` (1%/5%/10%), `cointegrating_vector: (f64, f64)` (the regression intercept and slope `[α, β]`), `residuals: Vec<f64>, used_lag: usize, warnings: Vec<CinderWarning> }`.

---

## Step 6.2 — Cointegrating Regression

**6.2.1 — Implement the OLS step.** Regress `y1` on `[1, y2]` (constant + level) using the `internal::linalg` normal-equations path from Phase 1's ADF (Step 1.4.3): form `XᵀX`, `Xᵀy`, factor with `cholesky_factor`, solve with `cholesky_solve`. The fitted slope is the hedge ratio; the residuals `ε_t = y1_t − α̂ − β̂·y2_t` are the candidate cointegrating series. Validate equal lengths and finiteness.

**6.2.2 — Document the trend assumption.** v0.1 supports the constant-only specification (`statsmodels.coint` default `trend="c"`). Note in the doc comment that the no-trend and linear-trend variants are deferred — each needs its own critical-value column.

---

## Step 6.3 — ADF on Residuals

**6.3.1 — Run ADF on the residuals.** Apply the Phase 1 ADF regression machinery to `ε_t` with **no deterministic terms** (`AdfRegression::None`) — the residuals are already demeaned by construction, and the EG distribution assumes this. Use AIC lag selection (Step 1.4.4) and record `used_lag`. Take the t-statistic on the lagged-residual coefficient as the EG statistic.

**6.3.2 — Why the p-value differs from a plain ADF.** Because the residuals are *estimated* (the regression in 6.2 was run first), the test statistic does not follow the standard ADF distribution — it follows the Engle-Granger distribution, which depends on the number of I(1) variables. This is why Step 6.4 needs a separate table; reusing the Phase 1 ADF p-value here would be wrong. Document this clearly.

---

## Step 6.4 — Engle-Granger Critical Values

**6.4.1 — Commit the EG response-surface table.** Store the MacKinnon (1990/2010) Engle-Granger critical-value / p-value response-surface coefficients for the two-variable, constant-only case as a `static` table. Interpolate the p-value from the statistic and fill the three critical values. This is a different surface from the Phase 1 ADF table — do not reuse it.

**6.4.2 — Cross-check the table.** Include the EG critical values and p-values at several statistics in the reference JSON so the committed table is validated against `statsmodels`, not just the statistic. (Transcribed tables are silent-error-prone — this is the check that catches a wrong row.)

---

## Step 6.5 — `engle_granger`

**6.5.1 — Assemble the function.** `fn engle_granger(y1: &[f64], y2: &[f64]) -> Result<EngleGrangerResult, CinderError>`: run the cointegrating regression (6.2), the residual ADF (6.3), and the p-value lookup (6.4); populate the result. Validate equal lengths, finiteness, and sufficient observations.

**6.5.2 — Harvest discipline.** Lift the regression + residual-test logic and any tuning from the pairs engine, but expose a pure two-slice function — do not carry over a fixed instrument pair, a hardcoded lag, or a stateful/streaming interface. Confirm licensing/provenance before the harvested code lands in the MIT/Apache crate.

**6.5.3 — Note the asymmetry.** Engle-Granger is not symmetric: regressing `y1` on `y2` can give a different result than `y2` on `y1`. Document this and that `statsmodels.coint` reports the first ordering; match its convention so the validation lines up.

---

## Step 6.6 — Validation

**6.6.1 — Reuse the fixture.** Use the `pairs_spread.csv` fixture from Phase 3 (a known cointegrated pair) and add an `engle_granger` block to its reference JSON generated from `statsmodels.coint` under the pinned environment.

**6.6.2 — Statistic and vector.** The EG statistic and the cointegrating vector `[α̂, β̂]` match `statsmodels` within `1e-4`.

**6.6.3 — P-value and critical values.** The interpolated p-value matches within `1e-3`; the three critical values match the committed table (6.4.2).

**6.6.4 — Edge tests.** Unequal-length inputs return `DimensionMismatch`; two independent random walks (not cointegrated) produce a non-significant statistic; a `NaN` in either series returns `NonFiniteValue`.

---

## Phase 6 Completion Checklist

- `engle_granger` and `EngleGrangerResult` implemented and re-exported from `cinder::`.
- The OLS and ADF machinery is reused from Phases 1/`internal`, not reimplemented.
- The residual ADF uses `AdfRegression::None` and the **Engle-Granger** critical-value table, not the plain ADF table.
- The EG table is cross-checked against `statsmodels` in the reference JSON.
- Statistic, cointegrating vector, and p-value all validated within tolerance; the regression-ordering convention matches `statsmodels`.
- Harvested code's licensing/provenance confirmed; the public function is pure over two slices.
- `cargo build --target wasm32-unknown-unknown --no-default-features` still succeeds.
- Clippy, fmt, docs, and the full test suite green in CI.
