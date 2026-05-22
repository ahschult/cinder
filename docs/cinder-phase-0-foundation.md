# cinder — Phase 0: Foundation

This phase produces no statistical results. It establishes the infrastructure every later phase depends on — most importantly the single shared `internal/` numerics module that every algorithm reuses. Correctness here prevents compounding problems everywhere else.

---

## Overview

| Step | Module | What Gets Built |
|------|--------|-----------------|
| 0.1 | Repository & Tooling | Crate scaffold, CI (incl. WASM job), formatting, contribution rules |
| 0.2 | `src/error.rs` | `CinderError`, `CinderWarning`, exact-display tests |
| 0.3 | `src/internal/moments.rs` | Input checks, mean/variance, demean, diff |
| 0.4 | `src/internal/linalg.rs` | matmul, transpose, Cholesky factor + solve |
| 0.5 | `src/internal/special.rs` | ln-gamma, regularized incomplete gamma, chi-square SF |
| 0.6 | `src/internal/optimize.rs` | Brent 1-D minimizer |
| 0.7 | `src/lib.rs` + `Cargo.toml` | Feature-flag wiring, public re-exports |
| 0.8 | Fixtures | Pinned reference environment + generation scripts |
| 0.9 | `CONTRIBUTING.md` | Style guide, tolerance policy, PR checklist |

---

## Step 0.1 — Repository and Tooling

**0.1.1 — Scaffold the crate.** Run `cargo new --lib cinder`. Confirm `src/lib.rs` exists and `cargo build` succeeds on the empty crate.

**0.1.2 — Set Cargo metadata.** Fill in all fields in `Cargo.toml`: `name`, `version = "0.1.0"`, `edition = "2021"`, `rust-version = "1.75"`, `license = "MIT OR Apache-2.0"`, `description`, `repository`, `keywords` (`["time-series", "kalman", "arima", "garch", "statistics"]`), `categories` (`["science", "mathematics"]`). Run `cargo metadata` and confirm it parses cleanly.

**0.1.3 — Add CI.** Create `.github/workflows/ci.yml` with five jobs that run on every push and PR: `test` (`cargo test`), `test-all` (`cargo test --all-features`), `clippy` (`cargo clippy --all-features -- -D warnings`), `fmt` (`cargo fmt --check`), `docs` (`cargo doc --no-deps --all-features`). All must pass before any PR merges; enforce via branch protection.

**0.1.4 — Add the WASM CI job.** Add a sixth job: `cargo build --target wasm32-unknown-unknown --no-default-features`. This enforces the WASM-safe-core constraint from day one so it never silently breaks. The `fit`, `polars`, and `pyo3` features are explicitly *not* part of the WASM-minimal core and are excluded here.

**0.1.5 — Formatting config.** Add `rustfmt.toml` with `edition = "2021"` and `max_width = 100`. This is the authority on all formatting disputes.

**0.1.6 — Treat warnings as errors.** Add `.cargo/config.toml` with `rustflags = ["-D", "warnings"]` under `[build]`.

**0.1.7 — License files.** Add `LICENSE-MIT` and `LICENSE-APACHE` as actual files in the repo root. crates.io requires both present for dual licensing — the `Cargo.toml` field alone is insufficient.

**0.1.8 — Write README.md before implementation.** Describe the API as it should feel to a quant or astrophysicist arriving from Python. Include the install snippet, a copy-pasteable ACF example, and the feature-flags table. If the example feels awkward to write, revise the API before implementing it.

---

## Step 0.2 — Error Types (`src/error.rs`)

Written before any algorithm because every module's signature depends on it.

**0.2.1 — Add thiserror.** Add `thiserror = "1.0"` to `[dependencies]`. Run `cargo build` to confirm it resolves. This is the only non-dev dependency in the WASM-minimal core.

**0.2.2 — Define CinderError.** Create `src/error.rs` with `#[derive(Debug, Error)]`. Phase 0–2 variants:

- `InsufficientObservations { function: String, required: usize, actual: usize }` — names the function, the minimum, and the actual count.
- `NonFiniteValue { index: usize }` — first offending index containing `NaN` or `±Inf`.
- `InvalidParameter { parameter: String, message: String }` — e.g. a period of 0, a negative lambda.
- `DimensionMismatch { expected: String, actual: String }` — for the linalg helpers.
- `Singular { context: String }` — Cholesky on a non-positive-definite matrix.

Every `#[error(...)]` string answers: what went wrong, which input caused it, and what to do next.

**0.2.3 — Define CinderWarning.** A plain (non-error) enum surfaced through result structs, never through `Result`. Phase 0–2 variants: `ShortSeries { function: String, n: usize }` and `ConvergenceSlowed { algorithm: String, iterations: usize }`. Implement `Display` manually; messages must be user-facing.

**0.2.4 — Decide the warning-propagation convention.** Warnings live **inside each result struct** (a `pub warnings: Vec<CinderWarning>` field or `fn warnings(&self) -> &[CinderWarning]`), not in a `Result<(T, Vec<_>), _>` tuple. Document this in the module header so every later result struct follows it. The common call path stays `let acf = acf(&xs, 20)?;`.

**0.2.5 — Write display tests.** Assert the exact `Display` output of every error and every warning variant. This is the user-facing contract.

**0.2.6 — Re-export from lib.rs.** Add `pub use error::{CinderError, CinderWarning};`.

---

## Step 0.3 — Internal Numerics: Moments and Checks (`src/internal/moments.rs`)

All functions here are `pub(crate)`. Create `src/internal/mod.rs` declaring the four numeric submodules.

**0.3.1 — `check_finite`.** `fn check_finite(xs: &[f64]) -> Result<(), CinderError>` scans for `NaN`/`±Inf` and returns `NonFiniteValue` with the first offending index. Called at the entry of every public algorithm.

**0.3.2 — `check_min_len`.** `fn check_min_len(xs: &[f64], needed: usize, function: &str) -> Result<(), CinderError>` returns `InsufficientObservations` if `xs.len() < needed`.

**0.3.3 — `mean` and `variance`.** `fn mean(xs: &[f64]) -> f64`; `fn variance(xs: &[f64], ddof: usize) -> f64` where `ddof` is the degrees-of-freedom correction (1 for sample, 0 for population). Compute variance in a single pass with a numerically stable accumulation (Welford or two-pass), not the naive sum-of-squares.

**0.3.4 — `demean`.** `fn demean(xs: &[f64]) -> Vec<f64>` subtracts the sample mean. Used in ACF.

**0.3.5 — `diff`.** `fn diff(xs: &[f64], d: usize) -> Vec<f64>` computes the d-th order difference; `d=1` gives `xs[i] - xs[i-1]`, length `n-d`. Used in ADF and later in ARIMA.

**0.3.6 — Unit tests.** Cover: empty slice, single element, all-identical values, a slice containing `NaN` (offending index reported), `variance` with `ddof=0` vs `ddof=1`, `diff` with `d=0` (identity), `d=1`, `d=2`.

---

## Step 0.4 — Internal Numerics: Linear Algebra (`src/internal/linalg.rs`)

Matrices are `&[f64]` in **row-major** order with explicit dimension arguments — no ndarray dependency. These are deliberately not general-purpose; implement only what cinder needs. This module is shared by OLS (ADF), LOESS (STL), and the Kalman filter (Phase 3) — it is **not** Kalman-specific.

**0.4.1 — `matmul`.** `fn matmul(a: &[f64], ar: usize, ac: usize, b: &[f64], br: usize, bc: usize) -> Result<Vec<f64>, CinderError>`. Returns `DimensionMismatch` if `ac != br`. Result is `ar × bc`.

**0.4.2 — `matvec` and `transpose`.** `fn matvec(a: &[f64], ar: usize, ac: usize, x: &[f64]) -> Result<Vec<f64>, CinderError>`; `fn transpose(a: &[f64], r: usize, c: usize) -> Vec<f64>`.

**0.4.3 — `cholesky_factor`.** `fn cholesky_factor(a: &[f64], n: usize) -> Result<Vec<f64>, CinderError>` returns the lower-triangular `L` such that `A = L Lᵀ`. Returns `Singular` if a non-positive pivot is encountered (the caller's matrix was not positive definite).

**0.4.4 — `cholesky_solve`.** `fn cholesky_solve(l: &[f64], n: usize, b: &[f64]) -> Vec<f64>` solves `A x = b` from the factor `L` via forward then back substitution. This is the building block for OLS normal equations (`XᵀX β = Xᵀy`) and for the Kalman innovation-covariance inverse later.

**0.4.5 — Unit tests.** Cover: a known 2×3 · 3×2 `matmul`, `transpose` round-trips, Cholesky of a known 3×3 SPD matrix matches a hand-computed `L`, `cholesky_solve` recovers `x` for a known SPD system to `1e-12`, a non-SPD matrix returns `Singular`, a dimension mismatch returns `DimensionMismatch`.

---

## Step 0.5 — Internal Numerics: Special Functions (`src/internal/special.rs`)

Implemented directly so the core has no statistics-crate dependency. These back the chi-square p-values used by Ljung-Box (Phase 1).

**0.5.1 — `ln_gamma`.** `fn ln_gamma(x: f64) -> f64` via the Lanczos approximation (g=7, standard coefficients). Validate against known values: `ln_gamma(1.0)=0`, `ln_gamma(0.5)=ln(√π)`, `ln_gamma(10.0)=ln(362880)`.

**0.5.2 — `gammp` (regularized lower incomplete gamma).** `fn gammp(a: f64, x: f64) -> f64` returning `P(a, x)`. Use the series expansion for `x < a + 1` and the continued-fraction expansion for `x ≥ a + 1` (Numerical Recipes form). Roughly 40 lines.

**0.5.3 — `chi_square_sf`.** `fn chi_square_sf(stat: f64, df: f64) -> f64` returns the survival function `1 - P(df/2, stat/2)` — the right-tail p-value for a chi-square statistic.

**0.5.4 — Unit tests.** Validate `chi_square_sf` against published table values (e.g. χ²=3.841, df=1 → ≈0.05; χ²=5.991, df=2 → ≈0.05) to `1e-4`. Test `gammp(a, 0.0)=0` and the `x` large limit approaching 1.

---

## Step 0.6 — Internal Numerics: Optimization (`src/internal/optimize.rs`)

**0.6.1 — `brent_minimize`.** `fn brent_minimize<F: Fn(f64) -> f64>(f: F, a: f64, b: f64, tol: f64, max_iter: usize) -> (f64, f64)` — Brent's method for 1-D minimization on a bracketed interval, returning `(argmin, fmin)`. Roughly 60 lines, no dependency. (Used by exponential-smoothing parameter fitting in Phase 4; built here so the `internal` module is complete and self-contained.)

**0.6.2 — Note on the general optimizer.** Constrained multivariate optimization (ARIMA/GARCH MLE) is **not** built here. It arrives in Phase 4 behind the `fit` feature via `argmin`, kept out of the WASM-minimal core. This step only establishes the 1-D primitive.

**0.6.3 — Unit tests.** Minimize `(x-2)²` on `[0,5]` → argmin ≈ 2 to `1e-6`; minimize a known unimodal transcendental function and check against its analytic minimum.

---

## Step 0.7 — Feature Flags and `lib.rs` Wiring

**0.7.1 — Define features in Cargo.toml.**

```toml
[features]
default  = []
spectral = ["dep:rustfft"]   # periodogram + Lomb-Scargle (Phase 1 stretch)
fit      = ["dep:argmin"]    # constrained MLE for ARIMA/GARCH (Phase 4+)
polars   = ["dep:polars"]    # Series/DataFrame extensions (v0.2)
pyo3     = ["dep:pyo3"]      # Python bindings (v0.2+)
```

**0.7.2 — Declare optional dependencies.** `rustfft`, `argmin`, `polars`, and `pyo3` are all `optional = true` regular dependencies. None is in the WASM-minimal core. **Polars is an optional dependency, not a dev-dependency** — this keeps it out of the default `cargo test` build entirely.

**0.7.3 — Dev-dependencies.** `approx = "0.5"` (float assertions), `csv = "1"` (fixture loading without pulling Polars into the default test path), `serde_json = "1"` (parse `*_reference.json`), `criterion = "0.5"` (benches), `insta = "1"`.

**0.7.4 — Wire lib.rs.** Declare `mod internal;` (private), `mod error;`, and re-export the public error types. Add crate-level docs describing the `&[f64]` core and the feature flags. Gate `spectral`, `polars`, and `pyo3` modules behind `#[cfg(feature = "...")]`.

**0.7.5 — Confirm WASM build.** Run the Step 0.4 WASM command locally and confirm the empty-but-wired crate compiles to `wasm32-unknown-unknown` with no features.

---

## Step 0.8 — Fixtures and Validation Strategy

**0.8.1 — Create the fixtures tree.** `tests/fixtures/` for data and reference outputs; `tests/fixtures/scripts/` for the Python generators.

**0.8.2 — Pin the reference environment.** Commit `tests/fixtures/scripts/requirements.txt` with **exact, hash-pinned** versions of `statsmodels`, `arch`, `astropy`, `numpy`, `scipy`, and the Python version used. Record these in a header comment in each script. Without this, "matches statsmodels" is unreproducible — its ADF lag-selection defaults and ARIMA backend have changed across releases.

**0.8.3 — Generate the Phase 0–2 fixtures.** Generate only what Phases 1–2 consume now; later fixtures arrive with their phases.

- `air_passengers.csv` — monthly airline passengers (ACF, classical/STL decomposition, Holt-Winters later).
- `sunspots.csv` — annual sunspot counts (stationarity, periodicity).
- `light_curve.csv` — simulated unevenly sampled light curve (Lomb-Scargle, `spectral` stretch).

(`sp500_returns.csv` is generated in Phase 5; `pairs_spread.csv` in Phase 3.)

**0.8.4 — Generate companion reference outputs.** For each fixture commit a `*_reference.json` with the expected outputs: ACF to 24 lags, PACF to 24 lags, Ljung-Box Q and p at selected lags, ADF statistic / p-value / lag, KPSS statistic, classical and STL trend/seasonal arrays. Tolerance for these deterministic outputs is `1e-6` absolute (or `1e-4` where a documented lower-precision step exists).

**0.8.5 — Note: cross-check the p-value tables.** ADF (MacKinnon response surface) and KPSS (asymptotic) critical-value tables are transcribed by hand in Phase 1 and are silent-error-prone. The reference JSON must include p-values at several inputs so the committed tables are validated, not just the test statistic.

---

## Step 0.9 — CONTRIBUTING.md and PR Checklist

Write the full guide before Phase 1 begins.

**Algorithm correctness standard.** Every new algorithm includes a correctness test against a pinned reference (`statsmodels`/`arch`/`astropy`) on a fixture. **Tolerance is split by algorithm class:** deterministic transforms (ACF, decomposition, filters, Kalman states given fixed parameters) assert absolute `1e-6` (or documented `1e-4`); fitting results (ARIMA/GARCH, optimized smoothing) are validated on **log-likelihood and point forecasts**, never on raw coefficients, because the likelihood surface is flat near the optimum and correct implementations disagree on coefficients.

**Naming conventions.** Functions named for what they compute, not how (`acf(xs, lags)`, not `compute_autocorrelation_function`). Fitted structs end in `Fitted`; builders in `Builder`; results in `Result` or a descriptive name (`AcfResult`, `AdfResult`).

**Return-type conventions.** All public fallible functions return `Result<T, CinderError>`. Warnings are carried inside the result struct (Step 0.2.4), never via `eprintln!`/`println!` and never via a tuple.

**The no-panic rule.** Zero `unwrap()`/`expect()` in `src/` outside `debug_assert!`. Enforced by the PR checklist.

**Module boundary rule.** `internal/` depends on nothing but `std` + `error`. Future `kalman/` may depend only on `internal`, never on `stats`/`forecast`/`multivariate` — this keeps the option of extracting Kalman into its own crate mechanical and cheap.

**PR checklist.** No `unwrap`/`expect` in `src/`; no panics reachable from the public API; no `unsafe`; new `pub` items have doc comments with `# Examples`; new deps justified; correctness test present with the correct tolerance class; happy path, error cases, and edge cases (empty, single element, NaN) tested; `cargo test`, `cargo test --all-features`, `cargo clippy --all-features -- -D warnings`, and the WASM build all pass locally.

---

## Phase 0 Completion Checklist

- `cargo build`, `cargo test`, `cargo test --all-features` all pass with no warnings.
- `cargo clippy --all-features -- -D warnings` and `cargo fmt --check` are clean.
- `cargo doc --no-deps --all-features` generates without warnings.
- `cargo build --target wasm32-unknown-unknown --no-default-features` succeeds.
- CI is green on a pushed branch.
- `CinderError` and `CinderWarning` are accessible from `cinder::`.
- `internal::{moments, linalg, special, optimize}` exist, each with passing unit tests.
- Polars does **not** compile during a default `cargo test`.
- The reference environment is committed and hash-pinned; the three Phase 0 fixtures and their reference JSON exist.
- `CONTRIBUTING.md` exists and covers the tolerance policy, the no-panic rule, and the module-boundary rule.
