# cinder — v0.1 Rescope

**Revision premise: single-person team.** The original plan's 18-week, full-surface scope assumes a funded team. As a solo effort it is off by a large multiple, because difficulty is not uniform across steps — the optimization-dependent algorithms (ARIMA, GARCH, DCC, EM) are 5–10× the work of the deterministic ones, and each reference library being matched (`statsmodels`, `arch`) represents many contributor-years.

This rescope does three things:

1. Cuts v0.1 down to a realistic, mostly-deterministic core a solo developer can finish and validate.
2. Reframes the hard, optimization-heavy, and breadth pieces as a **backlog to chip away at** post-v0.1, rather than MVP requirements.
3. Bakes the review's correctness and decision notes directly into the relevant items.

There is **no week-by-week timeline** here on purpose — for an unfunded solo effort, sequencing by risk tier is more honest than calendar estimates that will slip.

---

## 1. Shared internal numerics — write once, depend everywhere

The single biggest structural change. All shared numeric primitives live in **one** internal module, built and tested in Phase 0, and reused by every algorithm. Nothing gets reimplemented per-module.

```
src/internal/
├── mod.rs
├── linalg.rs      # matmul, transpose, Cholesky factor + solve, small symmetric eigen
├── moments.rs     # mean, variance (ddof), demean, diff, check_finite, check_min_len
├── special.rs     # regularized incomplete gamma (chi-sq p-values), erf if needed
└── optimize.rs    # Brent (1-D); see optimizer note below
```

Notes baked in:

- **`linalg.rs` is promoted out of `kalman/`.** It is not Kalman-specific. The Kalman filter, VAR, GARCH Hessian, and the cointegration tests all consume it.
- **Hand-roll the small, verifiable primitives** (matmul, Cholesky/solve, Brent, incomplete gamma, diff/demean). Each gets its own unit tests against known values. These are cheap to get right and cheap to verify.
- **The general optimizer is the exception.** A robust box-constrained L-BFGS-B is hundreds-to-thousands of lines and is the single component most likely to consume unbounded time. Recommendation: depend on a vetted crate (`argmin` is the leading candidate) rather than hand-roll. Because the optimizer is only needed by the *fitting* functions, it sits behind a feature flag and the WASM-minimal core stays clean even if the optimizer crate is not WASM-safe. **Open item:** confirm `argmin` (or chosen crate) compiles to `wasm32-unknown-unknown` if you want fitting in WASM; if not, accept that fitting is a non-WASM feature.

---

## 2. v0.1 scope, tiered by risk

### Tier A — deterministic core (low risk, do first)

These have closed-form or fixed-iteration outputs and can be validated to tight tolerance. This tier alone is a publishable, useful crate.

| Module | Functions | Validation |
|---|---|---|
| `error.rs` | `CinderError`, `CinderWarning` | exact-display tests |
| `internal/` | shared numerics (above) | unit tests vs known values |
| `stats/acf.rs` | ACF, PACF (Levinson-Durbin), Ljung-Box | abs `1e-6` vs reference |
| `stats/stationarity.rs` | ADF, KPSS | stat to `1e-4`; p-values via committed tables |
| `decomposition/` | classical, STL (+LOESS), HP filter | trend/seasonal to `1e-4` |
| `kalman/linear.rs` | linear Kalman filter + RTS smoother | filtered states to `1e-4` |
| `kalman` convenience | `kalman_spread` (harvested) | pairs fixture to `1e-4` |

### Tier B — fitting core (higher risk, optimizer-dependent)

These depend on the optimizer and on matching a reference library's internal conventions. Keep the count small in v0.1.

| Module | Functions | Notes |
|---|---|---|
| `forecast/smoothing.rs` | SES, Holt, Holt-Winters; optional param fit via Brent | deterministic given params; only the fit is risky |
| `forecast/arima.rs` | `arima_fit` (non-seasonal), `auto_arima` *(stretch)* | see ARIMA note in §4 |
| `volatility/garch.rs` | `garch_fit` for **GARCH(1,1) only** | see GARCH note in §4 |
| `multivariate/cointegration.rs` | `engle_granger` (2-series, harvested) | see harvest note in §4 |

### Optional / stretch for v0.1

- `stats/spectral.rs` — periodogram (`rustfft`) + Lomb-Scargle. Deterministic and a genuine differentiator for the astrophysics angle, so low-risk to include if time allows. If kept, **specify the windowing/detrending convention** so it matches `scipy.signal`.

Everything not listed above is deferred (§5).

---

## 3. Resolved decisions

- **Tolerance is split by algorithm class.** Deterministic transforms assert absolute `1e-6` (or `1e-4` where a documented lower-precision step exists). **Optimization results are *not* asserted on raw coefficients** — the likelihood surface is flat near the optimum and two correct implementations disagree by more than `1e-4`. Instead, validate ARIMA/GARCH on **log-likelihood and point forecasts** to a stated tolerance, and treat coefficient agreement as informational. This replaces the original blanket `1e-4`.

- **Warnings live inside the result struct, not in a tuple.** Drop the `Result<(T, Vec<CinderWarning>), CinderError>` convention — it infects every call site and the Polars layer and fights the "feels good to a Python refugee" goal. Each result struct exposes a `warnings: Vec<CinderWarning>` (or `fn warnings(&self)`), so the common path stays `let acf = series.acf(20)?;`.

- **Polars moves out of the default test path.** The current `[dev-dependencies]` pull of Polars compiles it into *every* `cargo test`, which alone likely breaks the cold-build target and undercuts the lean-core story. Polars-using tests and dev-deps are gated behind the `polars` feature.

- **Kalman covariance update uses Joseph form** (or a square-root filter), not the naive `(I − KH)P`. The naive form loses positive-definiteness over long series and *will* surface at the 50k-point benchmark scale.

- **Reference environment is pinned, not just the scripts.** Commit a hash-pinned `requirements.txt` (or lockfile) for the fixture-generation env. `statsmodels` has changed ADF lag-selection defaults and migrated ARIMA backends (`ARMA` → `SARIMAX`) across versions; without a pinned env "matches statsmodels" is unreproducible.

- **`linalg` is a shared internal module** (see §1), not parked inside `kalman/`.

---

## 4. Open decisions still to make

- **ARIMA: pre-difference vs. exact diffuse initialization.** Pre-differencing then fitting a stationary state-space (the original plan's "difference the series d times") is the simple path but loses clean level-forecasts/intervals and complicates seasonal extension. Exact diffuse initialization (Durbin–Koopman) is the correct-likelihood path and is one of the genuinely hard parts. **Recommendation for v0.1:** ship pre-differencing with a documented limitation, and put diffuse init on the backlog. Decide and write down which, because it shapes the public forecast API.

- **GARCH `h₀` initialization convention.** `arch` uses a specific backcast / sample-variance seed for the conditional-variance recursion. You cannot match `arch` on log-likelihood without matching this. Pick and document the convention before validating.

- **Optimizer dependency vs. hand-roll** (see §1). Defaulting to `argmin`; confirm WASM stance.

- **Critical-value tables.** ADF (MacKinnon response surface) and KPSS (asymptotic table) are the two needed in v0.1. These are transcription-error-prone and silently produce wrong p-values that pass casual review — cross-check each committed table against the reference library on several inputs. (Engle-Granger and Johansen tables are deferred with their algorithms.)

- **Multivariate input representation.** Only `engle_granger` (two `&[f64]`) is in v0.1, so this is mostly deferred — but pick the convention now for consistency (recommend `&[&[f64]]` or a flat row-major `&[f64]` + dims; **not** the original `&[[f64]]`, which is not a valid Rust type). Apply it uniformly when VAR/Johansen land.

- **Polars public-API strategy** (relevant when the `polars` feature lands in v0.2). Exposing `Series`/`DataFrame` in your public surface means downstream users on a different Polars version get hard conflicts, and Polars moves fast. The pinned `0.38` is already stale — **verify the current Polars major** and decide: track a narrow stable subset, support a version range, or invert the dependency so Polars only appears in user-compiled examples. Also decide null-vs-NaN mapping at the Series boundary.

---

## 5. Deferred to v0.2+ — the backlog to chip away at

Reframed from "MVP requirements" to "post-v0.1 work, one piece at a time." Rough ascending order of effort/risk:

- **Spectral** (if not done in v0.1): periodogram, Lomb-Scargle, `find_peaks`.
- **Phillips–Perron** stationarity test (was in the layout, had no step).
- **`auto_arima`** if not reached in v0.1; **SARIMA** (seasonal differencing + seasonal AR/MA in state-space).
- **Exact diffuse ARIMA initialization** (Durbin–Koopman).
- **EGARCH, GJR-GARCH.**
- **Cointegration breadth:** general-rank **Johansen** (Osterwald-Lenum / MHM critical-value tables — this is mostly new work, not a harvest), full **VAR** + impulse response, **Granger causality**.
- **Kalman breadth:** EKF, UKF, **EM parameter estimation** (the `pykalman` headline feature).
- **DCC-GARCH** (multivariate, two-step Engle estimator).
- **Online estimators** (Welford moments, CUSUM, EWMA) and **time-series CV** (walk-forward, purged k-fold, embargo).
- **Polars feature** — Series/DataFrame extension traits (see §4 strategy decision first).
- **PyO3 / `cinder-py`.** Frame honestly as an *adoption funnel*, not the core value prop: a Python caller still pays Python overhead and the GIL rarely bites for batch fitting, so this competes with `statsmodels`/`arch` exactly where the latency argument is weakest. It also means a whole second release pipeline (maturin, manylinux wheels, per-platform CI). The core value is native-Rust consumers.
- **BSTS**, dynamic factor models — the state-space payoff, once the linear Kalman foundation is solid.

---

## 6. Harvest note

"Battle-tested in the pairs trading app" ≠ "correct as a general library." Application code hardcodes the things a library must parameterize (fixed lag, a specific trend term, the 2-variable case, one data frequency). Budget each harvest as **rewrite-with-a-reference-in-hand**, not lift-and-shift. In v0.1 this affects only `engle_granger` and `kalman_spread`, which keeps the risk contained. **Blocker check:** confirm you have the right to relicense the harvested code under MIT/Apache — if any of it is employer or third-party code, that must be cleared before it goes in.

---

## 7. Revised success criteria — v0.1

- Tier A deterministic algorithms validated to abs `1e-6` (or documented `1e-4`) against reference output.
- Tier B fitting algorithms validated on **log-likelihood and point forecasts** to a stated tolerance; coefficients informational only.
- ADF/KPSS critical-value tables cross-checked against the reference on multiple inputs.
- Compiles to `wasm32-unknown-unknown` with no features enabled (optimizer behind a feature flag).
- Zero `unsafe`; zero `unwrap`/`expect` in `src/` outside `debug_assert!`.
- `cargo clippy --all-features -- -D warnings` clean; `cargo test` (default features) passes on Linux/macOS/Windows **without compiling Polars**.
- Cold build time target re-checked *after* removing Polars from the default test path.
- Reference-generation environment committed and pinned.

Deferred to v0.2: Polars feature, PyO3, and everything in §5.
