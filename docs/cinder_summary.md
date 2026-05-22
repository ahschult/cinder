# cinder

**Native Rust Time Series Analysis Library**

> A performant, DataFrame-native time series crate for the Rust data ecosystem. Matching Python's `statsmodels`, `arch`, and `scipy.signal` surface — with no GIL, no runtime overhead, and first-class Polars integration.

---

## Project Summary

The Rust data ecosystem has credible answers for tabular data (Polars), numerical arrays (ndarray), classical ML (Linfa), deep learning (Burn, Candle), and visualization (charcoal). The gap that forces every Rust quant, astrophysicist, and ML practitioner back to Python is time series analysis: no ACF, no stationarity tests, no decomposition, no ARIMA, no GARCH, no Kalman filter.

Python's dominance in this space is not because the language is better suited — it is because `statsmodels`, `arch`, and `scipy` arrived first and network effects compounded. Rust wins here not by being marginally better at the same things, but by eliminating the structural weaknesses Python cannot escape: the GIL prevents true parallelism, the interpreter imposes unavoidable latency, and deployment requires carrying an entire runtime. A Rust time series library runs on co-location hardware, compiles to WebAssembly for browser deployment, parallelises across all cores without ceremony, and ships as a single static binary.

`cinder` fills this gap with a layered, composable library built on three design decisions:

**Decision 1 — `&[f64]` core with a Polars adapter layer.**
All numerical algorithms operate on `&[f64]` slices. This makes them universally usable, dependency-free at the core, and WASM-compatible without modification. A `polars` feature flag adds extension methods on `Series` and `DataFrame`-aware builders. Users who want Polars integration get it; users who want raw numerical functions get those. The same codebase serves both.

**Decision 2 — State-space as the unifying abstraction.**
ARIMA, exponential smoothing, structural time series models, and pairs spread estimation are all special cases of the linear Gaussian state-space model. The Kalman filter is the inference engine. Building Kalman correctly first means ARIMA fitting becomes a parameterisation of state-space — not a separate implementation — and the door to BSTS and dynamic factor models opens without additional architectural work.

**Decision 3 — Harvest before building.**
The cointegrated pairs trading system already contains battle-tested implementations of Engle-Granger cointegration, Kalman-based spread estimation, and rolling signal generation. These are extracted into `cinder` as first-class citizens rather than application-specific code. The crate becomes the shared foundation that both research tooling and production trading systems build on.

---

## Prior Art and Gaps

| Library | Language | What It Covers | What It Lacks |
|---|---|---|---|
| `statsmodels` | Python | ARIMA, SARIMA, STL, VAR, cointegration, state-space | GIL, deployment friction, latency |
| `arch` | Python | GARCH family, volatility modelling, bootstrap | GIL, no Rust interop |
| `scipy.signal` | Python | FFT, spectral analysis, filtering | No time series modelling |
| `astropy.timeseries` | Python | Lomb-Scargle, BLS, folding | Astronomy-only, no quant |
| `pykalman` | Python | Kalman, EM parameter estimation | Abandoned, slow, no Polars |
| `rustfft` | Rust | Raw FFT computation | No time series abstraction |
| `linfa` | Rust | Classical ML | No time series |
| Various abandoned crates | Rust | Partial ARIMA sketches | Unmaintained, no Polars, no tests |

`cinder` covers the entire middle column of `statsmodels` + `arch` + `scipy.signal` in pure Rust with Polars integration.

---

## Explicit Non-Goals

- A real-time streaming framework (that is a separate architectural concern)
- Deep learning-based forecasting (defer to Burn/Candle)
- Geospatial or spatial time series
- A GUI or notebook — output is data structures and `Vec<f64>`, charcoal handles visualization
- Replacing `rustfft` for low-level signal processing — `cinder` builds on it

---

## Design Principles

**No panics in library code.** Every `unwrap()` and `expect()` in `src/` is a bug. All error conditions return `Result<_, CinderError>`. Panics are acceptable in tests and examples only.

**Errors answer three questions.** What went wrong, where in the user's data, and what to do next. Insufficient observations name the function, the required minimum, and the actual count. Non-stationary inputs to models that require stationarity name the column, the ADF p-value, and recommend differencing.

**Numerical correctness over performance.** Where a choice exists between a simpler algorithm and a faster one, prefer the simpler one unless benchmarks demonstrate the faster version is necessary. Correctness is verified against `statsmodels` output on identical inputs.

**Pure functions at the core.** All statistical algorithms are pure functions over `&[f64]` — no internal state, no side effects, no I/O. Stateful constructs (fitted models, online estimators) are explicit structs that the caller owns.

**WASM compatibility is a constraint, not a goal.** The core layer must compile to `wasm32-unknown-unknown` without conditional compilation. Anything that cannot run in WASM goes behind a feature flag.

**Harvest aggressively from the pairs system.** Before implementing any algorithm that may already exist in the pairs trading codebase, extract and adapt the existing implementation. Verified financial code is worth more than a fresh implementation.

---

## Capability Map

| Category | Algorithms | Python Equivalent |
|---|---|---|
| **Descriptive** | ACF, PACF, Ljung-Box, ADF, KPSS, Lomb-Scargle, PSD | `statsmodels`, `astropy` |
| **Decomposition** | STL, classical (additive/multiplicative), HP filter | `statsmodels` |
| **Filtering** | Kalman filter + smoother, EKF, UKF, RTS smoother, EM fitting | `pykalman`, `filterpy` |
| **Forecasting** | SES, Holt, Holt-Winters, ARIMA, SARIMA | `statsmodels` |
| **Volatility** | GARCH, EGARCH, GJR-GARCH, DCC-GARCH | `arch` |
| **Multivariate** | VAR, Granger causality, Engle-Granger, Johansen | `statsmodels` |
| **Online** | Online mean/variance/skewness, CUSUM, EWMA | `river` |
| **Cross-validation** | Walk-forward, purged k-fold, embargo | `sktime` |

---

## Feature Flags

```toml
[features]
default  = []
polars   = ["dep:polars"]        # DataFrame-native builders and Series extensions
wasm     = []                    # Confirms WASM-safe subset; no additional deps
pyo3     = ["dep:pyo3"]          # Python bindings via PyO3
bench    = ["dep:criterion"]     # Benchmarks (dev only)
```

The core crate with no features enabled compiles to WASM and has zero non-`std` dependencies beyond `thiserror`.

---

## Crate Layout

```
cinder/
├── src/
│   ├── lib.rs                      # Public API re-exports, crate-level docs
│   ├── error.rs                    # CinderError, CinderWarning (thiserror)
│   ├── stats/
│   │   ├── mod.rs
│   │   ├── acf.rs                  # ACF, PACF, Ljung-Box
│   │   ├── stationarity.rs         # ADF, KPSS, Phillips-Perron
│   │   └── spectral.rs             # PSD, Lomb-Scargle periodogram
│   ├── decomposition/
│   │   ├── mod.rs
│   │   ├── stl.rs                  # STL decomposition
│   │   ├── classical.rs            # Additive/multiplicative decomposition
│   │   └── hp_filter.rs            # Hodrick-Prescott filter
│   ├── kalman/
│   │   ├── mod.rs                  # StateSpaceModel definition
│   │   ├── linear.rs               # Standard Kalman filter + RTS smoother
│   │   ├── extended.rs             # EKF
│   │   ├── unscented.rs            # UKF
│   │   └── em.rs                   # EM parameter estimation (Q, R fitting)
│   ├── forecast/
│   │   ├── mod.rs                  # FittedModel trait
│   │   ├── smoothing.rs            # SES, Holt, Holt-Winters
│   │   └── arima.rs                # ARIMA/SARIMA via state-space
│   ├── volatility/
│   │   ├── mod.rs
│   │   ├── garch.rs                # GARCH(p,q), EGARCH, GJR-GARCH
│   │   └── dcc.rs                  # DCC-GARCH (multivariate)
│   ├── multivariate/
│   │   ├── mod.rs
│   │   ├── var.rs                  # Vector Autoregression
│   │   ├── cointegration.rs        # Engle-Granger, Johansen (harvest from pairs)
│   │   └── causality.rs            # Granger causality
│   ├── online/
│   │   ├── mod.rs
│   │   ├── moments.rs              # Welford online mean/variance/skewness/kurtosis
│   │   └── control.rs              # CUSUM, EWMA control charts
│   ├── validation/
│   │   ├── mod.rs
│   │   └── cv.rs                   # Walk-forward, purged k-fold, embargo splits
│   └── polars_ext/                 # Feature-gated: polars feature only
│       ├── mod.rs
│       ├── series_ext.rs           # Extension trait on polars::Series
│       └── frame_ext.rs            # Extension trait on polars::DataFrame
├── examples/
│   ├── acf_pacf.rs
│   ├── stl_decomposition.rs
│   ├── kalman_spread.rs            # Pairs spread estimation — uses harvested code
│   ├── arima_forecast.rs
│   ├── garch_volatility.rs
│   ├── cointegration_test.rs
│   └── lomb_scargle.rs             # Astrophysics light curve example
├── tests/
│   ├── acf_correctness.rs          # Validated against statsmodels output
│   ├── adf_correctness.rs
│   ├── kalman_correctness.rs
│   ├── arima_correctness.rs
│   ├── garch_correctness.rs
│   └── fixtures/                   # CSV files with statsmodels reference outputs
├── benches/
│   └── throughput.rs               # criterion benchmarks
├── CONTRIBUTING.md
└── Cargo.toml
```

---

## Cargo.toml

```toml
[package]
name         = "cinder"
version      = "0.1.0"
edition      = "2021"
rust-version = "1.75"
license      = "MIT OR Apache-2.0"
description  = "Time series analysis for Rust — ACF, Kalman, ARIMA, GARCH, and more."
repository   = "https://github.com/your-handle/cinder"
keywords     = ["time-series", "kalman", "arima", "garch", "polars"]
categories   = ["science", "mathematics"]

[dependencies]
thiserror = "1.0"
rustfft   = "6.0"
polars    = { version = "0.38", features = ["lazy"], optional = true }
pyo3      = { version = "0.21", optional = true }

[dev-dependencies]
polars    = { version = "0.38", features = ["lazy", "csv"] }
criterion = { version = "0.5", features = ["html_reports"] }
approx    = "0.5"   # floating-point assertion helpers
insta     = "1.0"

[features]
default = []
polars  = ["dep:polars"]
pyo3    = ["dep:pyo3"]
```

---

## High-Level Project Phases

```
Phase 0 — Foundation              Weeks 1–2     Repo, CI, errors, numeric utilities, CONTRIBUTING
Phase 1 — Descriptive Statistics  Weeks 2–3     ACF/PACF, stationarity tests, spectral analysis
Phase 2 — Decomposition           Weeks 3–4     STL, classical decomposition, HP filter
Phase 3 — Kalman Filter           Weeks 4–6     Linear KF, EKF, UKF, RTS smoother, EM fitting
Phase 4 — Forecasting             Weeks 6–8     Exponential smoothing, ARIMA via state-space
Phase 5 — Volatility              Weeks 8–10    GARCH family, DCC-GARCH
Phase 6 — Multivariate            Weeks 10–12   VAR, Engle-Granger, Johansen, Granger causality
Phase 7 — Online & Validation     Weeks 12–13   Welford estimators, CUSUM, walk-forward CV
Phase 8 — Polish & Publish        Weeks 13–14   Snapshot tests, examples, docs, crates.io v0.1.0
Phase 9 — Polars & PyO3           Weeks 15–18   DataFrame-native API, Python bindings
```

---

## Phase 0 — Foundation (Weeks 1–2)

This phase produces no statistical results. It produces the infrastructure every subsequent phase depends on. Correctness here prevents compounding problems everywhere else.

### Overview

| Step | Module | What Gets Built |
|------|--------|-----------------|
| 0.1 | Repository & Tooling | Crate scaffold, CI, formatting, contribution rules |
| 0.2 | `src/error.rs` | All error and warning types |
| 0.3 | `src/lib.rs` | Feature flag wiring, public re-exports |
| 0.4 | Numeric utilities | Shared helpers used by all algorithms |
| 0.5 | Fixtures | Reference datasets and statsmodels validation outputs |
| 0.6 | `CONTRIBUTING.md` | Style guide, correctness standard, PR checklist |

### Step 0.1 — Repository and Tooling

**0.1.1** Run `cargo new --lib cinder`. Confirm `src/lib.rs` exists and `cargo build` succeeds on the empty crate.

**0.1.2** Set all metadata fields in `Cargo.toml` as specified above. Run `cargo metadata` and confirm it parses cleanly.

**0.1.3** Add CI with four jobs that run on every push and PR: `test` (`cargo test --all-features`), `clippy` (`cargo clippy --all-features -- -D warnings`), `fmt` (`cargo fmt --check`), and `docs` (`cargo doc --no-deps --all-features`). All four must pass before any PR merges.

**0.1.4** Add `.cargo/config.toml` with `rustflags = ["-D", "warnings"]` under `[build]`. Every warning is a compile error during development.

**0.1.5** Add a WASM check job to CI: `cargo build --target wasm32-unknown-unknown --no-default-features`. This must pass on every commit. The constraint is not optional — it is enforced by CI from day one so it never silently breaks.

**0.1.6** Add `rustfmt.toml` with `edition = "2021"` and `max_width = 100`.

**0.1.7** Add `LICENSE-MIT` and `LICENSE-APACHE` files to the repo root.

**0.1.8** Write `README.md` before any implementation. Describe the API as it should feel to a quant analyst or astrophysicist coming from Python. Include: the install snippet, a copy-pasteable ACF example, and the feature flags table. If the README example feels awkward to write, revise the API before implementing it.

### Step 0.2 — Error Types (`src/error.rs`)

**0.2.1** Add `thiserror = "1.0"` to `[dependencies]`.

**0.2.2** Define `CinderError` with the following variants. Every `#[error(...)]` message must answer: what went wrong, what input caused it, and what to do next.

- `InsufficientObservations { needed: usize, got: usize, context: String }` — emitted when any algorithm requires more data points than provided. `context` names the algorithm.
- `NonStationaryInput { col: String, adf_pvalue: f64 }` — emitted when a model that requires a stationary series receives one that fails the ADF test. Message recommends differencing.
- `NonFiniteValue { index: usize, value: f64 }` — emitted when `NaN` or `±Inf` appears in input data. Names the index.
- `ConvergenceFailure { algorithm: String, iterations: usize }` — emitted when an iterative algorithm (EM, GARCH MLE) fails to converge within the iteration limit.
- `InvalidParameter { name: String, value: f64, reason: String }` — emitted for out-of-range parameters (e.g. negative GARCH order, p-value threshold outside (0,1)).
- `Io(#[from] std::io::Error)` — wraps I/O failures.
- `PolarsError(String)` — wraps Polars errors when the `polars` feature is enabled. Stored as `String` to avoid making `polars` a mandatory dependency.

**0.2.3** Define `CinderWarning` as a plain enum (not an error, returned alongside results):

- `NullsDropped { count: usize }` — null values were removed before computation.
- `SeriesShortened { original: usize, used: usize, reason: String }` — series was truncated for a specific algorithm reason.
- `ConvergenceSlowed { algorithm: String, iterations: usize }` — algorithm converged but required more iterations than expected; results may be less precise.

**0.2.4** Implement `Display` for `CinderWarning` manually. Messages must be user-facing and readable. Write tests asserting the exact display output of every error and warning variant.

**0.2.5** Re-export from `lib.rs`: `pub use error::{CinderError, CinderWarning};`

### Step 0.3 — Numeric Utilities

These are `pub(crate)` helpers used across all algorithm modules. Implement them here to avoid duplication.

**0.3.1** `fn check_finite(xs: &[f64]) -> Result<(), CinderError>` — scans a slice for `NaN` or `±Inf` and returns `NonFiniteValue` with the first offending index. Called at the entry point of every public algorithm.

**0.3.2** `fn check_min_len(xs: &[f64], needed: usize, context: &str) -> Result<(), CinderError>` — returns `InsufficientObservations` if `xs.len() < needed`.

**0.3.3** `fn mean(xs: &[f64]) -> f64` and `fn variance(xs: &[f64], ddof: usize) -> f64` — standard implementations. `ddof` is the degrees-of-freedom correction (1 for sample, 0 for population). Used throughout.

**0.3.4** `fn demean(xs: &[f64]) -> Vec<f64>` — subtracts the sample mean. Used in ACF computation.

**0.3.5** `fn diff(xs: &[f64], d: usize) -> Vec<f64>` — computes the d-th order difference of a series. `d=1` gives `xs[i] - xs[i-1]`. Used in ADF and ARIMA preprocessing.

**0.3.6** Write unit tests for every utility function. Edge cases: empty slice, single-element slice, all-identical values, series containing `NaN`.

### Step 0.4 — Fixtures and Validation Strategy

**0.4.1** Create `tests/fixtures/`. This directory holds CSV files generated by `statsmodels`, `arch`, and `astropy` on known inputs. Every algorithm implemented in `cinder` is validated against these reference outputs.

**0.4.2** Generate the following fixtures using the reference Python scripts committed alongside them in `tests/fixtures/scripts/`:
- `air_passengers.csv` — the classic monthly airline passenger series (Box-Jenkins)
- `sunspots.csv` — annual sunspot count series (stationarity and periodicity testing)
- `sp500_returns.csv` — daily S&P 500 log returns (GARCH validation)
- `light_curve.csv` — simulated unevenly sampled light curve (Lomb-Scargle validation)
- `pairs_spread.csv` — synthetic cointegrated pair (Kalman spread estimation)

**0.4.3** For each fixture, generate and commit a companion `*_reference.json` file containing the expected algorithm outputs: ACF values to 20 lags, ADF test statistic and p-value, ARIMA fitted coefficients, etc. Correctness tests compare `cinder` outputs to these JSON files within a tolerance of `1e-6`.

**0.4.4** Add `approx = "0.5"` to `[dev-dependencies]` for floating-point assertions (`assert_abs_diff_eq!`, `assert_relative_eq!`).

### Step 0.5 — CONTRIBUTING.md

Write the full contribution guide before Phase 1 begins.

**Algorithm correctness standard.** Every new algorithm must include a correctness test comparing output to a reference implementation (`statsmodels`, `arch`, or `astropy`) on a fixture dataset. The tolerance is `1e-6` absolute or `1e-4` relative unless the algorithm has a documented lower-precision guarantee. Correctness tests live in `tests/`, not in `src/`.

**Naming conventions.** Functions are named for what they compute, not how: `acf(xs, lags)` not `compute_autocorrelation_function`. Fitted model structs end in `Fitted`: `ArimaFitted`, `GarchFitted`. Builder structs end in `Builder`. Result structs end in `Result` or carry descriptive names: `AcfResult`, `AdfResult`.

**Return type conventions.** All public fallible functions return `Result<T, CinderError>`. Functions that may generate warnings return `Result<(T, Vec<CinderWarning>), CinderError>`. Never use `eprintln!` or `println!` in `src/` — the caller decides what to do with warnings.

**The no-panic rule.** Zero `unwrap()` or `expect()` in `src/` outside of `debug_assert!`. The PR checklist enforces this.

---

## Phase 1 — Descriptive Statistics (Weeks 2–3)

This is the first phase that produces numerical results. These functions are the most-used entry points — a practitioner checking whether their data is stationary or computing ACF to identify model order will hit these before anything else.

### Overview

| Step | Module | What Gets Built |
|------|--------|-----------------|
| 1.1 | `src/stats/acf.rs` | ACF, PACF, Ljung-Box portmanteau test |
| 1.2 | `src/stats/stationarity.rs` | ADF, KPSS stationarity tests |
| 1.3 | `src/stats/spectral.rs` | Power spectral density, Lomb-Scargle periodogram |

### Step 1.1 — ACF and PACF (`src/stats/acf.rs`)

**1.1.1** Implement `acf(xs: &[f64], lags: usize) -> Result<AcfResult, CinderError>`. Call `check_finite` and `check_min_len` (minimum: `lags + 2`) at entry. Demean the series, then compute autocorrelation at each lag using the biased estimator (dividing by `n` not `n-k`) — this matches `statsmodels` default behaviour. Return `AcfResult` containing: the correlation values, their 95% confidence bounds (`±1.96 / sqrt(n)`), and the lag indices.

**1.1.2** Implement `pacf(xs: &[f64], lags: usize) -> Result<PacfResult, CinderError>` using the Yule-Walker equations. Solve the Toeplitz system via Levinson-Durbin recursion — do not invert the full autocorrelation matrix. This is O(lags²) instead of O(lags³) and avoids a matrix algebra dependency.

**1.1.3** Implement `ljung_box(xs: &[f64], lags: usize) -> Result<LjungBoxResult, CinderError>`. Returns the Q-statistic and p-value at each lag. The chi-squared p-value is computed via the regularised incomplete gamma function — implement this directly (about 30 lines) using the series expansion. No external statistics dependency.

**1.1.4** Validate against fixtures: ACF of the air passengers series to 24 lags must match the `statsmodels` reference output within `1e-6`.

### Step 1.2 — Stationarity Tests (`src/stats/stationarity.rs`)

**1.2.1** Implement `adf_test(xs: &[f64], lags: Option<usize>) -> Result<AdfResult, CinderError>`. When `lags` is `None`, use the AIC-optimal lag selection (fit OLS for lags 0..max_lags, select the minimum AIC). Implement OLS via the normal equations using the numeric utilities from Phase 0. Return `AdfResult` containing: the test statistic, p-value (interpolated from MacKinnon 2010 response surface coefficients stored as a static table), the lag used, and the 1%/5%/10% critical values.

**1.2.2** Implement `kpss_test(xs: &[f64], regression: KpssRegression) -> Result<KpssResult, CinderError>` where `KpssRegression` is an enum with variants `Level` and `Trend`. The KPSS statistic uses a Newey-West long-run variance estimator.

**1.2.3** Validate both tests against the sunspots fixture. ADF statistic must match `statsmodels` within `1e-4`.

### Step 1.3 — Spectral Analysis (`src/stats/spectral.rs`)

**1.3.1** Implement `periodogram(xs: &[f64]) -> Result<PeriodogramResult, CinderError>` using `rustfft` for the underlying FFT. Return frequency bins and power spectral density values. This is the evenly-sampled case.

**1.3.2** Implement `lomb_scargle(t: &[f64], y: &[f64], freqs: &[f64]) -> Result<LombScargleResult, CinderError>` for unevenly sampled data. This is the critical function for astrophysics light curve analysis — the `t` and `y` arrays do not need to be evenly spaced. Validate against the light curve fixture against `astropy` reference output.

**1.3.3** Implement `find_peaks(power: &[f64], freqs: &[f64], threshold: f64) -> Vec<Peak>` — identifies significant peaks in a periodogram above a given power threshold, returned sorted by power descending.

---

## Phase 2 — Decomposition (Weeks 3–4)

### Overview

| Step | Module | What Gets Built |
|------|--------|-----------------|
| 2.1 | `src/decomposition/classical.rs` | Additive and multiplicative decomposition |
| 2.2 | `src/decomposition/stl.rs` | STL (Seasonal-Trend via LOESS) |
| 2.3 | `src/decomposition/hp_filter.rs` | Hodrick-Prescott filter |

### Step 2.1 — Classical Decomposition

**2.1.1** Implement `classical_decompose(xs: &[f64], period: usize, model: DecompositionModel) -> Result<DecompositionResult, CinderError>` where `DecompositionModel` is `Additive` or `Multiplicative`. `DecompositionResult` carries `trend`, `seasonal`, and `residual` as `Vec<f64>` of the same length as input, with `None` padded where the centred moving average cannot be computed.

**2.1.2** The trend is extracted via centred moving average of length `period`. For even periods, apply a 2×m moving average. Seasonal indices are computed by averaging the detrended series at each season position.

### Step 2.2 — STL Decomposition

**2.2.1** Implement `stl(xs: &[f64], period: usize, config: StlConfig) -> Result<DecompositionResult, CinderError>`. STL iterates between seasonal and trend smoothing using LOESS. `StlConfig` carries `n_inner` (inner loop iterations, default 2) and `n_outer` (robustness iterations, default 0 for non-robust, 6 for robust).

**2.2.2** Implement LOESS smoothing as `fn loess(x: &[f64], y: &[f64], xeval: &[f64], bandwidth: f64) -> Vec<f64>` — a weighted local polynomial regression. This is the computational core of STL and will be reused in other contexts.

**2.2.3** Validate against the air passengers fixture. Trend component must match `statsmodels` STL output within `1e-4`.

### Step 2.3 — Hodrick-Prescott Filter

**2.3.1** Implement `hp_filter(xs: &[f64], lambda: f64) -> Result<HpResult, CinderError>` returning `{ trend: Vec<f64>, cycle: Vec<f64> }`. The HP filter is the solution to a penalised least squares problem. Solve it using a sparse banded matrix solver — the second-difference penalty matrix is tridiagonal and can be solved in O(n) without storing the full matrix.

**2.3.2** Standard lambda values: 1600 for quarterly data, 100 for annual, 14400 for monthly. Document these in the function's doc comment.

---

## Phase 3 — Kalman Filter (Weeks 4–6)

This is the most architecturally significant phase. The Kalman filter is the unifying abstraction — ARIMA and structural time series models are parameterisations of state-space, so this phase enables Phase 4 rather than being separate from it.

### Overview

| Step | Module | What Gets Built |
|------|--------|-----------------|
| 3.1 | `src/kalman/mod.rs` | State-space model definition and traits |
| 3.2 | `src/kalman/linear.rs` | Standard Kalman filter and RTS smoother |
| 3.3 | `src/kalman/extended.rs` | Extended Kalman Filter (EKF) |
| 3.4 | `src/kalman/unscented.rs` | Unscented Kalman Filter (UKF) |
| 3.5 | `src/kalman/em.rs` | EM parameter estimation |

### Step 3.1 — State-Space Model Definition

**3.1.1** Define `LinearStateSpace` — the core struct representing a linear Gaussian state-space model:

```
x_t = F * x_{t-1} + B * u_t + w_t,    w_t ~ N(0, Q)
z_t = H * x_t     + v_t,               v_t ~ N(0, R)
```

Where `F` is the state transition matrix, `H` is the observation matrix, `Q` is process noise covariance, `R` is observation noise covariance, and `B`/`u_t` are optional control inputs. Store all matrices as `Vec<f64>` in row-major order with explicit dimension fields — avoid an ndarray dependency in the core.

**3.1.2** Implement matrix multiplication, addition, and transposition as `pub(crate)` functions in a `src/kalman/linalg.rs` helper. These operate on `&[f64]` with explicit dimension parameters. They do not need to be general-purpose — implement only the operations the Kalman filter requires.

**3.1.3** Define `KalmanState { mean: Vec<f64>, covariance: Vec<f64> }` — the filtered or smoothed posterior at a single time step.

**3.1.4** Define `KalmanResult` — the output of a full filter pass: `filtered: Vec<KalmanState>`, `predicted: Vec<KalmanState>`, `log_likelihood: f64`, and `innovations: Vec<f64>`. The log-likelihood is accumulated during the filter pass and is the objective function for MLE parameter estimation.

### Step 3.2 — Linear Kalman Filter and RTS Smoother

**3.2.1** Implement `kalman_filter(model: &LinearStateSpace, observations: &[Option<f64>]) -> Result<KalmanResult, CinderError>`. `Option<f64>` observations allow missing data — when an observation is `None`, the prediction step runs but the update step is skipped. This is the correct handling for real-world time series with gaps.

**3.2.2** The filter loop: for each time step, (1) predict: `x_{t|t-1} = F * x_{t-1|t-1}`, `P_{t|t-1} = F * P_{t-1|t-1} * F' + Q`; (2) if observation is present, update: compute Kalman gain `K = P_{t|t-1} * H' * (H * P_{t|t-1} * H' + R)^{-1}`, update state and covariance; (3) accumulate log-likelihood from the innovation and its covariance.

**3.2.3** Implement matrix inversion for the innovation covariance. For the scalar observation case (single sensor), this is a division. For the multivariate case, implement a Cholesky-based solver — the innovation covariance is symmetric positive definite.

**3.2.4** Implement `rts_smoother(model: &LinearStateSpace, filter_result: &KalmanResult) -> Result<Vec<KalmanState>, CinderError>` — the Rauch-Tung-Striebel backward pass. Takes the forward filter result and returns smoothed posterior estimates. This is the full posterior — the filter gives the causal estimate; the smoother gives the retrospective estimate using all data.

**3.2.5** Harvest: adapt the Kalman spread estimation from the pairs trading system into `kalman_spread(y1: &[f64], y2: &[f64]) -> Result<KalmanSpreadResult, CinderError>` as a convenience wrapper. This is one of the most-used patterns in pairs trading and should be a first-class API entry point, not buried.

**3.2.6** Validate: the filtered states for the pairs spread fixture must match within `1e-4`. Validate the RTS smoother against a reference Python implementation.

### Step 3.3 — Extended Kalman Filter

**3.3.1** Define `NonlinearStateSpace` with function pointers or trait objects for the nonlinear state transition `f(x) -> x` and observation `h(x) -> z`, plus their Jacobians `F_jacobian(x) -> Matrix` and `H_jacobian(x) -> Matrix`.

**3.3.2** Implement `ekf(model: &NonlinearStateSpace, observations: &[Option<f64>]) -> Result<KalmanResult, CinderError>`. The EKF linearises at each step using the Jacobian. The predict and update equations are identical to the linear filter but use the linearised matrices.

### Step 3.4 — Unscented Kalman Filter

**3.4.1** Implement `ukf(model: &NonlinearStateSpace, observations: &[Option<f64>], alpha: f64, beta: f64, kappa: f64) -> Result<KalmanResult, CinderError>`. The UKF propagates sigma points through the nonlinear function rather than linearising — no Jacobian required. More accurate than EKF for highly nonlinear systems. Implement the scaled unscented transform with the standard weight formulas.

### Step 3.5 — EM Parameter Estimation

**3.5.1** Implement `kalman_em(model: &mut LinearStateSpace, observations: &[Option<f64>], max_iter: usize, tol: f64) -> Result<EmResult, CinderError>`. The EM algorithm iterates between the E-step (run the Kalman filter and smoother) and the M-step (update Q, R, and the initial state from the smoothed statistics). This is what `pykalman` is best known for — fitting noise covariances from data rather than requiring the user to specify them.

**3.5.2** `EmResult` contains the final log-likelihood, the number of iterations taken, and a convergence flag. Emit `ConvergenceSlowed` warning if the algorithm required more than half the iteration budget.

---

## Phase 4 — Forecasting (Weeks 6–8)

With the Kalman filter complete, ARIMA is implemented as a state-space model rather than a separate algorithm. This gives ARIMA the missing observation handling, the RTS smoother, and the EM fitting of the Kalman system for free.

### Overview

| Step | Module | What Gets Built |
|------|--------|-----------------|
| 4.1 | `src/forecast/smoothing.rs` | SES, Holt, Holt-Winters |
| 4.2 | `src/forecast/arima.rs` | ARIMA/SARIMA via state-space parameterisation |

### Step 4.1 — Exponential Smoothing

**4.1.1** Implement `ses(xs: &[f64], alpha: f64) -> Result<SmoothedResult, CinderError>` — Simple Exponential Smoothing. Returns the smoothed series and h-step-ahead forecasts.

**4.1.2** Implement `holt(xs: &[f64], alpha: f64, beta: f64) -> Result<SmoothedResult, CinderError>` — Holt's linear method with trend.

**4.1.3** Implement `holt_winters(xs: &[f64], alpha: f64, beta: f64, gamma: f64, period: usize, seasonal: SeasonalModel) -> Result<SmoothedResult, CinderError>` where `SeasonalModel` is `Additive` or `Multiplicative`. Validate against the air passengers fixture.

**4.1.4** Implement `optimize_ses(xs: &[f64]) -> Result<SesOptimized, CinderError>` — fits `alpha` by minimizing SSE using Brent's method. Implement Brent's method directly (~50 lines). No numerical optimization dependency.

### Step 4.2 — ARIMA

**4.2.1** Implement the ARIMA(p,d,q) state-space representation. An ARIMA model maps cleanly to a `LinearStateSpace` struct with a specific `F` and `H` structure determined by the AR and MA orders. Define `arima_state_space(p: usize, d: usize, q: usize) -> LinearStateSpace` — this constructs the companion form matrices.

**4.2.2** Implement `arima_fit(xs: &[f64], p: usize, d: usize, q: usize) -> Result<ArimaFitted, CinderError>`. Difference the series `d` times, construct the state-space representation, then maximise the log-likelihood from the Kalman filter using a bounded L-BFGS-B optimiser over the AR and MA coefficients. Implement a simple line-search L-BFGS-B (~150 lines) rather than pulling in a full optimisation crate.

**4.2.3** `ArimaFitted` contains: the AR and MA coefficients, the fitted noise variance, AIC and BIC, the in-sample residuals (innovations from the Kalman filter), and a `forecast(h: usize) -> Vec<ForecastPoint>` method where `ForecastPoint` carries the point forecast and 95% prediction interval.

**4.2.4** Implement `auto_arima(xs: &[f64], max_p: usize, max_q: usize) -> Result<ArimaFitted, CinderError>` — fits models on a grid of (p, 0..2, q) combinations and returns the minimum-AIC model. This is the most-used entry point for practitioners who don't want to choose orders manually.

**4.2.5** Validate against the air passengers fixture. Fitted coefficients must match `statsmodels` ARIMA within `1e-4`.

---

## Phase 5 — Volatility (Weeks 8–10)

GARCH is the single biggest draw for quant users. The `arch` Python package by Kevin Sheppard is the primary reference — match its API and output on shared test cases.

### Overview

| Step | Module | What Gets Built |
|------|--------|-----------------|
| 5.1 | `src/volatility/garch.rs` | GARCH(p,q), EGARCH, GJR-GARCH |
| 5.2 | `src/volatility/dcc.rs` | DCC-GARCH multivariate |

### Step 5.1 — GARCH Family

**5.1.1** Implement `garch_fit(returns: &[f64], p: usize, q: usize) -> Result<GarchFitted, CinderError>`. The GARCH(p,q) variance equation is `h_t = omega + sum(alpha_i * e_{t-i}^2) + sum(beta_j * h_{t-j})`. Maximise the log-likelihood (assuming normal innovations) over `{omega, alpha_1..p, beta_1..q}` with constraints `omega > 0`, all `alpha >= 0`, all `beta >= 0`, and `sum(alpha + beta) < 1` (covariance stationarity). Use projected gradient or a constrained L-BFGS-B.

**5.1.2** Implement `egarch_fit` — the EGARCH model allows asymmetric volatility response (negative shocks increase volatility more than positive shocks of equal magnitude). The log-variance formulation eliminates positivity constraints.

**5.1.3** Implement `gjr_garch_fit` — the GJR-GARCH model adds a threshold term that captures the leverage effect more simply than EGARCH.

**5.1.4** `GarchFitted` contains: coefficients, the fitted conditional variance series `h_t`, standardised residuals, log-likelihood, AIC/BIC, and a `forecast(h: usize) -> Vec<VarianceForecast>` method.

**5.1.5** Validate the GARCH(1,1) fit against the S&P 500 returns fixture. Coefficients must match `arch` within `1e-4`.

### Step 5.2 — DCC-GARCH

**5.2.1** Implement `dcc_fit(returns: &[[f64]], p: usize, q: usize) -> Result<DccFitted, CinderError>` where `returns` is a slice of series (one per asset). DCC-GARCH estimates time-varying conditional correlations between assets. It is the multivariate generalization of GARCH and is heavily used in portfolio risk modelling and pairs trading.

**5.2.2** Use the two-step Engle (2002) estimator: first fit univariate GARCH to each series, then fit the DCC parameters to the standardised residuals.

---

## Phase 6 — Multivariate (Weeks 10–12)

### Overview

| Step | Module | What Gets Built |
|------|--------|-----------------|
| 6.1 | `src/multivariate/cointegration.rs` | Engle-Granger, Johansen tests (harvest) |
| 6.2 | `src/multivariate/var.rs` | Vector Autoregression |
| 6.3 | `src/multivariate/causality.rs` | Granger causality |

### Step 6.1 — Cointegration (Harvest First)

**6.1.1** Before writing any new code, extract the Engle-Granger and Johansen implementations from the pairs trading system into `src/multivariate/cointegration.rs`. Adapt the interfaces to match `cinder` conventions (return `Result<_, CinderError>`, accept `&[f64]`, emit `CinderWarning` for edge cases). Add the correctness tests using the pairs spread fixture.

**6.1.2** `engle_granger(y1: &[f64], y2: &[f64]) -> Result<CointegrationResult, CinderError>` — tests for cointegration between two series. Returns the test statistic, p-value, and the cointegrating vector (the regression coefficient).

**6.1.3** `johansen_test(series: &[Vec<f64>], lags: usize) -> Result<JohansenResult, CinderError>` — tests for cointegration rank among multiple series. Returns trace and max-eigenvalue statistics with their critical values.

### Step 6.2 — Vector Autoregression

**6.2.1** Implement `var_fit(series: &[Vec<f64>], lags: usize) -> Result<VarFitted, CinderError>`. VAR models each series as a linear function of lagged values of all series. Fit via OLS applied equation-by-equation.

**6.2.2** `VarFitted` provides `forecast(h: usize) -> Vec<Vec<f64>>` and `impulse_response(shock_idx: usize, h: usize) -> Vec<Vec<f64>>` — the impulse response function traces how a shock to one variable propagates through the system.

### Step 6.3 — Granger Causality

**6.3.1** Implement `granger_causality(cause: &[f64], effect: &[f64], lags: usize) -> Result<GrangerResult, CinderError>`. Tests whether `cause` Granger-causes `effect` using an F-test comparing restricted and unrestricted VAR models. Returns the F-statistic, p-value, and a plain-language interpretation in the result struct.

---

## Phase 7 — Online Estimators and Cross-Validation (Weeks 12–13)

### Overview

| Step | Module | What Gets Built |
|------|--------|-----------------|
| 7.1 | `src/online/moments.rs` | Welford online statistics |
| 7.2 | `src/online/control.rs` | CUSUM, EWMA control charts |
| 7.3 | `src/validation/cv.rs` | Walk-forward, purged k-fold, embargo |

### Step 7.1 — Online Moment Estimation

**7.1.1** Implement `OnlineMoments` — a struct that accepts observations one at a time and maintains running estimates of mean, variance, skewness, and kurtosis using Welford's algorithm. No storage of the full series required. This is the correct tool for latency-sensitive pipelines where the full series is never resident in memory.

**7.1.2** `impl OnlineMoments { fn update(&mut self, x: f64); fn mean(&self) -> f64; fn variance(&self) -> f64; fn std(&self) -> f64; fn skewness(&self) -> f64; fn kurtosis(&self) -> f64; fn n(&self) -> usize; }`

### Step 7.2 — Control Charts

**7.2.1** Implement `EwmaChart { fn update(&mut self, x: f64) -> EwmaPoint }` — the EWMA control chart for detecting mean shifts. `EwmaPoint` carries the EWMA value and whether the upper or lower control limit was breached.

**7.2.2** Implement `CusumChart { fn update(&mut self, x: f64) -> CusumPoint }` — cumulative sum control chart for detecting sustained shifts. More sensitive than EWMA for persistent shifts of moderate magnitude.

### Step 7.3 — Time Series Cross-Validation

**7.3.1** Implement `walk_forward_splits(n: usize, min_train: usize, test_size: usize, step: usize) -> Vec<(Range<usize>, Range<usize>)>` — generates training and test index ranges for walk-forward (expanding window) validation.

**7.3.2** Implement `purged_kfold_splits(n: usize, k: usize, embargo: usize) -> Vec<(Vec<usize>, Vec<usize>)>` — purged k-fold with an embargo period prevents leakage when observations close in time are correlated. The `embargo` parameter removes the `embargo` observations immediately after each test fold from the training set. This is the correct cross-validation method for financial time series.

---

## Phase 8 — Polish and Publish (Weeks 13–14)

### Overview

| Step | What Gets Done |
|------|----------------|
| 8.1 | Correctness test suite pass — all fixtures validated |
| 8.2 | Seven runnable examples, one per domain |
| 8.3 | Full doc comment pass — every public item has `# Examples` |
| 8.4 | README final pass and quickstart validation |
| 8.5 | Criterion benchmarks for core algorithms |
| 8.6 | Cross-platform CI matrix and docs.rs validation |
| 8.7 | `cargo publish --dry-run`, then crates.io v0.1.0 |

**8.1 — Correctness pass.** Every algorithm must pass its fixture test before publication. Run the full test suite against all fixtures. Any failure is a blocker.

**8.2 — Examples.** Seven examples, each self-contained and runnable with `cargo run --example`:
- `acf_pacf.rs` — ACF/PACF on the air passengers series, printed as a text correlogram
- `stl_decomposition.rs` — STL on air passengers, outputs trend/seasonal/residual to CSV
- `adf_stationarity.rs` — ADF test with differencing loop until stationarity
- `kalman_spread.rs` — Kalman-based spread estimation on the pairs fixture
- `arima_forecast.rs` — auto_arima on air passengers with h=12 forecast
- `garch_volatility.rs` — GARCH(1,1) on S&P 500 returns with conditional volatility output
- `lomb_scargle.rs` — period detection on the unevenly sampled light curve fixture

**8.5 — Benchmarks.** Add Criterion benchmarks for: ACF to 100 lags on a 10,000-point series, Kalman filter on a 50,000-point series, GARCH(1,1) on a 5,000-point series. Document baseline throughput numbers in the README.

---

## Phase 9 — Polars Integration and PyO3 Bindings (Weeks 15–18)

### Overview

| Step | Module | What Gets Built |
|------|--------|-----------------|
| 9.1 | `src/polars_ext/series_ext.rs` | Extension trait on `polars::Series` |
| 9.2 | `src/polars_ext/frame_ext.rs` | DataFrame-aware builders |
| 9.3 | `pyo3/` | Python bindings exposing the core API |

### Step 9.1 — Series Extension Trait

**9.1.1** Define `CinderSeriesExt` as an extension trait on `polars::Series`. This mirrors charcoal's approach — the DataFrame integration is a thin adapter over the `&[f64]` core. Methods extract the underlying float data, call the core function, and return results in Polars-native types where appropriate.

**9.1.2** Implement methods: `.acf(lags: usize) -> Result<Series, CinderError>`, `.adf_test() -> Result<AdfResult, CinderError>`, `.stl(period: usize) -> Result<DataFrame, CinderError>` (returns a DataFrame with `trend`, `seasonal`, `residual` columns).

### Step 9.2 — DataFrame Extension Trait

**9.2.1** Define `CinderFrameExt` on `polars::DataFrame`. Implements multivariate methods that take column names as arguments — matching the charcoal builder pattern.

**9.2.2** `df.cointegration_test("price_a", "price_b") -> Result<CointegrationResult, CinderError>`, `df.var_fit(&["col1", "col2"], lags: usize) -> Result<VarFitted, CinderError>`, `df.kalman_spread("y1", "y2") -> Result<Series, CinderError>`.

### Step 9.3 — PyO3 Python Bindings

**9.3.1** Add a `pyo3` feature that wraps the core `&[f64]` API in `#[pyfunction]` and `#[pyclass]` annotations. Python arrays are passed as `numpy` arrays and converted to slices at the FFI boundary.

**9.3.2** The Python API is a thin wrapper, not a reimplementation. Every Python-callable function calls directly into the Rust core. No business logic lives in the binding layer.

**9.3.3** Publish as a companion `cinder-py` package on PyPI alongside the `cinder` crate on crates.io. This is the PyO3 bridge that lets Python teams adopt incrementally — they call `cinder_py.garch_fit(returns, p=1, q=1)` and get Rust speed with Python ergonomics.

---

## Success Criteria

### v0.1.0 (MVP)

- All core algorithms validated against `statsmodels` / `arch` / `astropy` reference output within `1e-4`
- ACF, PACF, ADF, KPSS, Lomb-Scargle, STL, HP filter, Kalman (linear + RTS), SES, Holt-Winters, ARIMA, GARCH(1,1) all working and tested
- Engle-Granger and Johansen harvested from pairs system and integrated
- Seven runnable examples covering quant and astrophysics use cases
- Compiles to `wasm32-unknown-unknown` with no features enabled
- Zero `unsafe` blocks in `src/`
- `cargo clippy --all-features -- -D warnings` clean
- `cargo test --all-features` passes on Linux, macOS, Windows
- Cold build time under 15 seconds on a modern developer laptop
- Criterion benchmarks documented in README

### v0.2.0 (Polars + PyO3)

- `polars` feature: full Series and DataFrame extension traits
- `pyo3` feature: Python bindings published to PyPI as `cinder-py`
- EKF and UKF implemented and validated
- DCC-GARCH implemented
- EGARCH and GJR-GARCH implemented
- Purged k-fold and walk-forward CV implemented
- Online moment estimators implemented

### v0.3.0 (Stable)

- Semver stability commitment — no breaking changes without major version bump
- Bayesian Structural Time Series (BSTS) implementation
- Kalman EM parameter estimation (`pykalman` feature parity)
- Full VAR with impulse response functions
- Granger causality
- At least one downstream crate using `cinder` as a dependency
- Contribution guide sufficient for a new Rust developer to add an algorithm unassisted
