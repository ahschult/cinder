# cinder — Phase 3: Kalman Filter

The most architecturally significant phase. The linear Gaussian state-space model is the unifying abstraction — ARIMA (Phase 4) and structural models (v0.2+) are parameterizations of it, so getting the filter, the smoother, and the result types right here is what makes Phase 4 cheap. v0.1 scope is the **linear filter, the RTS smoother, and `kalman_spread`**. EKF, UKF, and EM parameter estimation are deferred to v0.2.

**Harvest note.** Your existing Kalman implementation came from an ML vision model on live-streaming data — a real filter, but shaped by a single tracking use case. Two consequences drive the design below: (1) that code very likely used a **constant** observation matrix and had no missing-data or log-likelihood machinery, both of which the general API needs; (2) `kalman_spread` needs a **time-varying** observation matrix, which the vision code almost certainly did not. So harvest the math and the numerics, but design the struct and the step primitives for the general case. Confirm the harvested code's licensing/provenance before it lands in an MIT/Apache crate.

**Boundary rule.** `kalman/` depends only on `internal/` (and `error`), never on `stats`/`forecast`/`multivariate`. This keeps a future extraction into a standalone `cinder-kalman` crate mechanical.

---

## Overview

| Step | Module | What Gets Built |
|------|--------|-----------------|
| 3.1 | `src/kalman/mod.rs` | `LinearStateSpace`, `KalmanState`, `KalmanResult` |
| 3.2 | `src/kalman/linear.rs` | `predict_step`, `update_step` (Joseph form) primitives |
| 3.3 | `src/kalman/linear.rs` | `kalman_filter` forward pass (missing data, log-likelihood) |
| 3.4 | `src/kalman/linear.rs` | `rts_smoother` backward pass |
| 3.5 | `src/kalman/spread.rs` | `kalman_spread` (harvest, time-varying H) |
| 3.6 | Validation | `pairs_spread` fixture + filter/smoother/LL correctness |

---

## Step 3.1 — State-Space Model and Result Types (`src/kalman/mod.rs`)

**3.1.1 — Define `LinearStateSpace`.** Fields, all row-major `Vec<f64>` with explicit dims: `f` (state transition, `n_state×n_state`), `h` (observation, `n_obs×n_state`), `q` (process-noise cov, `n_state×n_state`), `r` (observation-noise cov, `n_obs×n_obs`), optional `b`/`u` control inputs, `x0` (initial state mean, `n_state`), `p0` (initial state cov, `n_state×n_state`), and `n_state`/`n_obs`. Provide a constructor that validates every matrix dimension and returns `DimensionMismatch` on any inconsistency. The struct is fully multivariate even though every v0.1 consumer is scalar-observation — this is the "design for the general case" decision.

**3.1.2 — Define `KalmanState`.** `{ mean: Vec<f64>, covariance: Vec<f64> }` — the posterior at one time step (`mean` length `n_state`, `covariance` `n_state×n_state` row-major).

**3.1.3 — Define `KalmanResult`.** `{ filtered: Vec<KalmanState>, predicted: Vec<KalmanState>, log_likelihood: f64, innovations: Vec<f64>, warnings: Vec<CinderWarning> }`. Both `filtered` and `predicted` are stored because the RTS smoother needs the one-step-ahead predicted states. `log_likelihood` is accumulated during the forward pass and is the objective the ARIMA/GARCH MLE will maximize.

**3.1.4 — Scalar convenience constructor.** `LinearStateSpace::scalar_obs(...)` for the common `n_obs = 1` case, so callers building ARIMA or a local-level model don't hand-assemble a 1×1 `R`. Document that observations are still passed as length-1 vectors to the general filter.

---

## Step 3.2 — Step Primitives (`src/kalman/linear.rs`)

Factor the predict and update equations into `pub(crate)` functions so both the constant-H filter and the time-varying-H spread reuse them. This factoring is the direct lesson from the harvest note.

**3.2.1 — `predict_step`.** `fn predict_step(x: &[f64], p: &[f64], f: &[f64], q: &[f64], n: usize) -> (Vec<f64>, Vec<f64>)` computing `x⁻ = F x` and `P⁻ = F P Fᵀ + Q` via `internal::linalg`. (Control input `B u` added by the caller when present.)

**3.2.2 — `update_step` with Joseph form.** `fn update_step(x_pred: &[f64], p_pred: &[f64], z: &[f64], h: &[f64], r: &[f64], n_state: usize, n_obs: usize) -> Result<(Vec<f64>, Vec<f64>, f64), CinderError>`. Compute the innovation `y = z − H x⁻`, innovation covariance `S = H P⁻ Hᵀ + R`, gain `K = P⁻ Hᵀ S⁻¹` (via `cholesky_factor` + `cholesky_solve` on `S`, never an explicit inverse), the updated mean, and the updated covariance using the **Joseph form** `P = (I − K H) P⁻ (I − K H)ᵀ + K R Kᵀ`. The third return value is the log-likelihood increment `−0.5·[n_obs·ln(2π) + ln|S| + yᵀ S⁻¹ y]`, with `ln|S|` from the sum of `2·ln(diag(L))` of the Cholesky factor. Return `Singular { context: "innovation covariance" }` if `S` is not positive definite.

**3.2.3 — Why Joseph form.** The naive `(I − K H) P⁻` update accumulates rounding error and loses positive-definiteness over long series; this surfaces at the 50k-point benchmark. Joseph form is the cheap insurance. Enforce symmetry of `P` after the update (`P ← (P + Pᵀ)/2`) as a second guard.

**3.2.4 — Unit tests.** A single predict/update cycle on a hand-computed 1-state/1-obs example matches by hand to `1e-12`; the returned covariance is symmetric and positive definite; a non-PD `S` returns `Singular`.

---

## Step 3.3 — Kalman Filter Forward Pass (`src/kalman/linear.rs`)

**3.3.1 — Signature and observation type.** `fn kalman_filter(model: &LinearStateSpace, observations: &[Option<Vec<f64>]>) -> Result<KalmanResult, CinderError>`. Each element is `Some(z)` (an `n_obs`-length observation) or `None` (a gap). Validate that every `Some` has length `n_obs`.

**3.3.2 — The loop.** Initialize from `x0`/`p0`. For each step: run `predict_step` and store the predicted `KalmanState`; if the observation is `Some`, run `update_step`, store the filtered state, push the scalar innovation (or innovation norm for multivariate) to `innovations`, and add the log-likelihood increment; if `None`, the filtered state equals the predicted state and no likelihood is accumulated. This `Option`-based gap handling is the correct treatment for real-world series with missing observations.

**3.3.3 — Numerical hygiene.** Symmetry enforcement after every update (Step 3.2.3). Document that `kalman_filter` is deterministic given the model, so it is validated to `1e-4` against the reference (it is not a fitting routine).

**3.3.4 — Edge tests.** All-`None` observations produce a pure prediction trajectory with `log_likelihood = 0` and `filtered == predicted` at every step; a dimension-mismatched observation returns `DimensionMismatch`; a length-zero observation slice returns `InsufficientObservations`.

---

## Step 3.4 — RTS Smoother (`src/kalman/linear.rs`)

**3.4.1 — Implement `rts_smoother`.** `fn rts_smoother(model: &LinearStateSpace, filter_result: &KalmanResult) -> Result<Vec<KalmanState>, CinderError>` — the Rauch-Tung-Striebel backward pass. For `t` from `T−2` down to `0`: smoother gain `C_t = P_filt_t Fᵀ (P_pred_{t+1})⁻¹` (Cholesky solve, not inverse), then `x_smooth_t = x_filt_t + C_t (x_smooth_{t+1} − x_pred_{t+1})` and `P_smooth_t = P_filt_t + C_t (P_smooth_{t+1} − P_pred_{t+1}) C_tᵀ`. The last smoothed state equals the last filtered state.

**3.4.2 — Document filter vs smoother.** The filter is the causal estimate (uses data up to `t`); the smoother is the retrospective estimate (uses all data). Note this in the doc comment with a one-line example of when each is appropriate.

**3.4.3 — Validate.** Smoothed states on the `pairs_spread` fixture match a reference implementation within `1e-4`; the smoothed covariance is everywhere ≤ the filtered covariance (sanity check) and symmetric PD.

---

## Step 3.5 — `kalman_spread` (`src/kalman/spread.rs`, harvest)

The dynamic-linear-regression hedge ratio: model the relationship `y1_t = α_t + β_t·y2_t + ε_t` with the coefficient vector `[α_t, β_t]` following a random walk. The **observation matrix is time-varying**: `H_t = [1, y2_t]`. This is exactly the case the generic constant-H filter does not cover, which is why Step 3.2 factored out `update_step`.

**3.5.1 — Build the time-varying model loop.** State = `[α, β]` (`n_state = 2`), `F = I`, `Q = δ·I` (small random-walk variance), scalar observation `z_t = y1_t`, `R = [r]`. Run a loop that calls `predict_step` with `F`/`Q`, then constructs `H_t = [1, y2_t]` for the current step and calls `update_step`. Reuse the primitives — do not duplicate the filter math.

**3.5.2 — Define `KalmanSpreadResult`.** `{ hedge_ratio: Vec<f64>` (the filtered `β_t`), `intercept: Vec<f64>` (filtered `α_t`), `spread: Vec<f64>` (the innovation `y1_t − H_t x⁻`), `spread_std: Vec<f64>` (sqrt of innovation variance `S_t`), `warnings: Vec<CinderWarning> }`. The standardized spread (`spread / spread_std`) is the trading signal practitioners actually use.

**3.5.3 — Signature and parameters.** `fn kalman_spread(y1: &[f64], y2: &[f64], delta: f64, obs_var: f64) -> Result<KalmanSpreadResult, CinderError>`. Validate equal lengths, finiteness, and `n >= 2`. Document sensible defaults for `delta` (e.g. `1e-4`) and `obs_var` in the doc comment, harvested from the working pairs system if available — but expose them as parameters, not hardcoded constants (the harvest lesson: don't bake the application's tuning into the library).

**3.5.4 — Harvest discipline.** Lift the numerics and any hard-won tuning defaults from the existing engine; do **not** lift its API shape if it assumed a fixed instrument pair, a fixed `delta`, or a streaming/stateful interface. cinder's version is a pure function over two slices.

---

## Step 3.6 — Validation

**3.6.1 — Generate the fixture.** Generate `pairs_spread.csv` (a synthetic cointegrated pair with a known, slowly drifting hedge ratio) and its `pairs_spread_reference.json` (filtered states, smoothed states, log-likelihood) using the pinned reference environment. A `filterpy`/`pykalman` reference is acceptable for the generic filter/smoother; the spread reference can come from the original pairs system's known-good output if that is reproducible.

**3.6.2 — Filter correctness.** Filtered states for a fixed local-level model on the fixture match the reference within `1e-4`; accumulated `log_likelihood` matches within `1e-4`.

**3.6.3 — Smoother correctness.** RTS smoothed states match the reference within `1e-4`.

**3.6.4 — Missing-data correctness.** Inject `None` gaps into the observation slice and confirm the predict-only steps behave correctly (state uncertainty grows across the gap, no likelihood contribution).

**3.6.5 — Spread correctness.** `kalman_spread` recovers the known drifting hedge ratio on the fixture to within tolerance; the standardized spread is approximately stationary.

---

## Phase 3 Completion Checklist

- `LinearStateSpace`, `KalmanState`, `KalmanResult`, `KalmanSpreadResult` defined; filter, smoother, and `kalman_spread` re-exported from `cinder::`.
- `predict_step`/`update_step` factored as shared primitives; `update_step` uses Joseph form and Cholesky-based `S⁻¹`.
- Missing observations (`None`) handled as predict-only steps.
- Log-likelihood accumulated in the forward pass and validated against the reference.
- All covariances symmetric and positive definite across the full `pairs_spread` series.
- `kalman/` imports only from `internal` and `error` (boundary rule holds).
- `pairs_spread` fixture and reference committed; filter, smoother, LL, and spread all validated to `1e-4`.
- `cargo build --target wasm32-unknown-unknown --no-default-features` still succeeds.
- Clippy, fmt, docs, and the full test suite green in CI.
