# cinder — Phase 2: Decomposition

Three deterministic decompositions: classical moving-average, STL, and the Hodrick-Prescott filter. STL's LOESS smoother is the reusable computational core. No optimizer required; everything validates to `1e-4`.

---

## Overview

| Step | Module | What Gets Built |
|------|--------|-----------------|
| 2.1 | `src/decomposition/classical.rs` | Additive / multiplicative decomposition |
| 2.2 | `src/decomposition/stl.rs` | LOESS smoother + STL |
| 2.3 | `src/decomposition/hp_filter.rs` | Hodrick-Prescott filter (pentadiagonal solve) |

Create `src/decomposition/mod.rs` declaring the submodules and defining the shared result type. Re-export the public functions and types from `lib.rs`.

---

## Step 2.0 — Shared Result Type

**2.0.1 — Define `DecompositionResult`.** Fields: `trend: Vec<Option<f64>>`, `seasonal: Vec<Option<f64>>`, `residual: Vec<Option<f64>>`, all the same length as the input, with `None` where a value cannot be computed (e.g. the half-window at each end of a centred moving average). Plus `warnings: Vec<CinderWarning>`. Using `Option` rather than padding with `NaN` keeps "not computable" distinct from "computed as zero."

**2.0.2 — Define `DecompositionModel`.** Enum `Additive` | `Multiplicative`, shared by classical decomposition and (later) Holt-Winters. For `Multiplicative`, document that all observations must be strictly positive and return `InvalidParameter` otherwise.

---

## Step 2.1 — Classical Decomposition (`src/decomposition/classical.rs`)

**2.1.1 — Implement the centred moving average.** `fn centred_ma(xs: &[f64], period: usize) -> Vec<Option<f64>>`. For odd `period`, a simple centred average. For **even** `period`, apply a 2×`period` moving average (average two consecutive `period`-length means) so the result stays centred on an integer index. Endpoints where the window does not fit are `None`.

**2.1.2 — Implement `classical_decompose`.** `fn classical_decompose(xs: &[f64], period: usize, model: DecompositionModel) -> Result<DecompositionResult, CinderError>`. Validate: `check_finite`, `period >= 2`, `check_min_len(xs, 2 * period, "classical_decompose")`. Compute the trend via `centred_ma`.

**2.1.3 — Detrend.** Additive: `detrended = xs − trend`. Multiplicative: `detrended = xs / trend` (skip indices where trend is `None`).

**2.1.4 — Seasonal component.** Average the detrended values at each position-within-period (`index mod period`), then center the seasonal indices: subtract their mean (additive) or divide by their mean (multiplicative) so they sum to ~0 / average to ~1. Tile across the full length.

**2.1.5 — Residual.** Additive: `xs − trend − seasonal`. Multiplicative: `xs / (trend · seasonal)`. `None` wherever trend is `None`.

**2.1.6 — Validate.** Additive decomposition of `air_passengers` (period 12) matches the `statsmodels` `seasonal_decompose` trend and seasonal arrays within `1e-4` at all non-`None` positions.

**2.1.7 — Edge tests.** `period = 0` or `1` returns `InvalidParameter`; a multiplicative call on a series containing a non-positive value returns `InvalidParameter`; `n < 2·period` returns `InsufficientObservations`.

---

## Step 2.2 — STL Decomposition (`src/decomposition/stl.rs`)

STL has known implementation variants; the reference is **`statsmodels.tsa.STL`**. Match its parameter conventions and defaults.

**2.2.1 — Define `StlConfig`.** Fields with defaults matching statsmodels: `n_inner: usize` (inner-loop iterations, default 2), `n_outer: usize` (robustness iterations, default 0; set 1–6 for robust), `seasonal: usize` (seasonal smoother span, odd, default 7), `trend: Option<usize>` (trend smoother span, odd; default derived from period per the Cleveland rule when `None`). Provide `StlConfig::default()`.

**2.2.2 — Implement the LOESS smoother.** `fn loess(x: &[f64], y: &[f64], xeval: &[f64], span: usize, weights: Option<&[f64]>, degree: usize) -> Vec<f64>` — weighted local polynomial regression (degree 1 or 2) using the tricube neighbor weight, multiplied by optional robustness `weights`. Solve each local weighted least-squares system with the `internal::linalg` Cholesky path. This is STL's computational core and is reused elsewhere.

**2.2.3 — Implement the inner loop.** For each inner iteration: (1) detrend, (2) cycle-subseries smoothing — LOESS each season-position subseries, (3) low-pass filter the smoothed seasonal (moving averages of length `period`, `period`, 3, then LOESS) and subtract to get the seasonal component, (4) deseasonalize, (5) LOESS the deseasonalized series with the `trend` span to get the trend.

**2.2.4 — Implement the outer robustness loop.** After the inner loop, compute residuals, derive bisquare robustness weights from them, and feed those weights back into the next inner loop's LOESS calls. Skip entirely when `n_outer = 0`. Emit `ConvergenceSlowed` if `n_outer` is exhausted with residual weights still changing materially (informational only).

**2.2.5 — Implement `stl`.** `fn stl(xs: &[f64], period: usize, config: StlConfig) -> Result<DecompositionResult, CinderError>`. Validate inputs (`period >= 2`, sufficient length, odd spans — coerce even spans up by one and document it). STL produces values at every index, so `trend`/`seasonal`/`residual` are fully populated (`Some` everywhere); `residual = xs − trend − seasonal`.

**2.2.6 — Validate.** STL trend on `air_passengers` (period 12, default config) matches `statsmodels.STL` within `1e-4`. Validate the seasonal component sums to approximately zero over each period.

**2.2.7 — Edge tests.** A span coerced from even to odd is recorded/documented; `period` larger than `n/2` returns `InsufficientObservations`.

---

## Step 2.3 — Hodrick-Prescott Filter (`src/decomposition/hp_filter.rs`)

**2.3.1 — Define `HpResult`.** Fields: `trend: Vec<f64>`, `cycle: Vec<f64>` (both full length, no `None`), `lambda: f64`, `warnings: Vec<CinderWarning>`.

**2.3.2 — Build the system.** The HP trend solves `(I + λ DᵀD) τ = y`, where `D` is the `(n-2)×n` second-difference operator. `DᵀD` is symmetric **pentadiagonal** (bandwidth 2), so `(I + λ DᵀD)` is pentadiagonal. Do **not** form the dense matrix.

**2.3.3 — Pentadiagonal solve.** Implement a banded LDLᵀ (or banded Cholesky) solve for the symmetric pentadiagonal system in `O(n)` — store only the main diagonal and the two off-diagonals. `fn hp_filter(xs: &[f64], lambda: f64) -> Result<HpResult, CinderError>`; validate `check_finite`, `lambda > 0` (else `InvalidParameter`), `n >= 4`. `cycle = xs − trend`.

**2.3.4 — Document standard lambdas.** In the doc comment: 1600 (quarterly), 100 (annual), 14400 (monthly). Do not hardcode a default — require the caller to pass `lambda`.

**2.3.5 — Validate.** HP trend on `air_passengers` with `lambda = 14400` matches the `statsmodels.hpfilter` trend within `1e-4`. Confirm `trend + cycle == xs` to `1e-10` (exact reconstruction).

**2.3.6 — Edge tests.** `lambda <= 0` returns `InvalidParameter`; `n < 4` returns `InsufficientObservations`; `lambda → ∞` drives the trend toward a straight line (spot-check with a large value).

---

## Phase 2 Completion Checklist

- `classical_decompose`, `stl`, and `hp_filter` implemented and re-exported from `cinder::`.
- `loess` lives in `stl.rs` (or `internal`) and is unit-tested independently against a known weighted-regression result.
- All three decompositions validated against the pinned reference within `1e-4`.
- HP reconstruction (`trend + cycle == xs`) holds to `1e-10`.
- `Option`-padding behavior for classical decomposition is tested at both series ends.
- Multiplicative-model positivity and all parameter-validation edges return the correct `CinderError`.
- `cargo build --target wasm32-unknown-unknown --no-default-features` still succeeds.
- Clippy, fmt, docs, and the full test suite are green in CI.
