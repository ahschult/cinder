# cinder — Phase 7: Polish and Publish

No new algorithms. This phase turns a working crate into a published one a stranger can adopt: runnable examples, complete docs, benchmarks, a re-checked build-time budget, cross-platform CI, and the crates.io release. (This was Phase 8 in the original numbering; the renumber follows from moving online estimators / CV to the v0.2 backlog.)

---

## Overview

| Step | Area | What Gets Done |
|------|------|----------------|
| 7.1 | `examples/` | Runnable examples for each capability area |
| 7.2 | Documentation | Doc-comment pass, crate-level guide |
| 7.3 | README | Quickstart validated as a doctest |
| 7.4 | Benchmarks | Criterion benches incl. the 50k-point Kalman target |
| 7.5 | Build budget | Re-check cold-build time after the Polars-dev-dep fix |
| 7.6 | CI | Cross-platform + MSRV + WASM matrix |
| 7.7 | Release gate | Verify the revised v0.1 success criteria |
| 7.8 | Publish | crates.io dry-run, CHANGELOG, version tag, release |

---

## Step 7.1 — Examples (`examples/`)

**7.1.1 — One example per capability area.** Add runnable files: `descriptive.rs` (ACF/PACF/Ljung-Box/ADF/KPSS on `air_passengers`), `decomposition.rs` (classical/STL/HP), `kalman.rs` (filter + smoother + spread on a pair), `forecasting.rs` (Holt-Winters + ARIMA with `--features fit`), `volatility.rs` (GARCH with `--features fit`), `cointegration.rs` (Engle-Granger). Each reads a fixture, runs the analysis, and prints a readable summary.

**7.1.2 — Examples compile in CI.** Add `cargo build --examples --all-features` to CI so examples never rot. Examples that need `fit`/`spectral` are gated and built in the all-features job.

**7.1.3 — Examples are honest.** Each example is something a real user would write — no internal/`pub(crate)` calls, only the public API. If an example is awkward to write, that is late but real feedback on the API.

---

## Step 7.2 — Documentation

**7.2.1 — Every public item documented.** Every `pub` function, struct, enum, and trait has a doc comment with a `# Examples` block that compiles (doctest). Fitting functions' examples are gated with `#[cfg(feature = "fit")]` in the doctest or marked `no_run` where a fixture isn't available.

**7.2.2 — Document the tolerance and matching philosophy.** A crate-level section states what "matches statsmodels/arch" means: deterministic algorithms to `1e-6`/`1e-4`; fitting validated on log-likelihood and forecasts, not coefficients. This sets correct expectations for users diffing against Python.

**7.2.3 — Document feature flags and the WASM core.** A crate-level table: `default` (WASM-safe core), `fit` (ARIMA/GARCH/HW optimization, not WASM-minimal), `spectral`, `polars` (v0.2), `pyo3` (v0.2). State plainly which functions need which feature.

**7.2.4 — Document known limitations.** A short "Limitations" section: ARIMA uses pre-differencing so level-scale prediction intervals are approximate (diffuse init is v0.2); GARCH is `(1,1)` Gaussian only; cointegration is two-variable Engle-Granger only. Honesty here prevents bug reports that are really scope.

**7.2.5 — `cargo doc --no-deps --all-features` is warning-free.** Enforced in CI.

---

## Step 7.3 — README

**7.3.1 — Validate the quickstart.** The README's ACF/ARIMA quickstart (written back in Phase 0) is now a real, compiling example. Make it a doctest (via `doc_comment` or by mirroring it in an example that CI builds) so it can never drift from the API.

**7.3.2 — Update the capability table.** Mark what v0.1 ships vs what is v0.2 backlog, so the README sets accurate expectations on crates.io.

**7.3.3 — Add the comparison framing.** A short, honest "How this relates to statsmodels/arch" note: cinder targets native-Rust and WASM consumers, validates against those libraries, and does not (yet) cover their full surface.

---

## Step 7.4 — Benchmarks

**7.4.1 — Add Criterion benches.** `benches/` covering: ACF on a long series, the Kalman filter on the **50,000-point** target (the case the Joseph form was chosen to survive), `arima_fit`, and `garch_fit`. Benches use the `fit` feature where needed.

**7.4.2 — Record a baseline.** Run on a documented machine and record numbers in a `BENCHMARKS.md`. These are a regression tripwire, not a marketing claim — note the hardware so figures are interpretable.

**7.4.3 — Confirm Kalman stability at scale.** The 50k-point bench must run without the covariance losing positive-definiteness (the Phase 3 symmetry/Joseph guards hold). This is a correctness check disguised as a benchmark.

---

## Step 7.5 — Build-Time Budget Re-Check

**7.5.1 — Measure the cold default build.** `cargo clean && time cargo build` with default features. With Polars moved out of the default test path (Phase 0.7.2/0.7.3), confirm the figure is sane and record it. If it still exceeds the target, the dev-dependencies (`csv`/`serde_json`/`criterion`) are the next thing to audit.

**7.5.2 — Measure the all-features build.** `cargo clean && time cargo build --all-features` separately, since `fit` (`argmin`) and `polars` dominate compile time. Report both numbers rather than a single conflated one.

---

## Step 7.6 — Cross-Platform CI

**7.6.1 — OS matrix.** Run the test suite on Linux, macOS, and Windows. Path/locale/float-formatting differences surface here, not on the author's machine.

**7.6.2 — MSRV job.** Pin and test the declared `rust-version` (1.75) in a dedicated job so the MSRV claim in `Cargo.toml` is real.

**7.6.3 — WASM job stays green.** The `wasm32-unknown-unknown --no-default-features` build from Phase 0 remains a required check.

**7.6.4 — Feature-combination coverage.** Build/test `--no-default-features`, default, `--features fit`, `--features spectral`, and `--all-features`. A feature that only compiles in combination with another is a packaging bug; this catches it.

---

## Step 7.7 — Release Gate: Verify v0.1 Success Criteria

Confirm every item from the rescope's revised success criteria before tagging:

**7.7.1** — Tier A deterministic algorithms validated to `1e-6`/`1e-4` against the pinned reference.

**7.7.2** — Tier B fitting algorithms validated on log-likelihood and forecasts; the fixed-coefficient LL tests (4.7.2, 5.7.2) pass.

**7.7.3** — ADF / KPSS / Engle-Granger critical-value tables cross-checked against the reference, not just the statistics.

**7.7.4** — `wasm32-unknown-unknown` builds with no features; `fit` is not in the WASM-minimal core.

**7.7.5** — Zero `unsafe`; zero `unwrap`/`expect` in `src/` outside `debug_assert!`.

**7.7.6** — `cargo clippy --all-features -- -D warnings` clean; default `cargo test` passes on all three OSes **without compiling Polars**.

**7.7.7** — Reference-generation environment committed and hash-pinned; all fixtures (`air_passengers`, `sunspots`, `light_curve`, `pairs_spread`, `sp500_returns`) and their reference JSON present.

---

## Step 7.8 — Publish

**7.8.1 — Finalize metadata.** Re-verify `Cargo.toml`: description, repository, `keywords`, `categories`, `license`, `readme`, and the `[features]` table. Add `[package.metadata.docs.rs]` with `all-features = true` so docs.rs renders the gated APIs.

**7.8.2 — CHANGELOG.** Write `CHANGELOG.md` with the v0.1.0 entry listing shipped capabilities and explicitly naming the v0.2 backlog so users know what's coming.

**7.8.3 — Dry-run.** `cargo publish --dry-run` and `cargo package --list` to confirm the packaged file set is correct (no fixtures bloating the crate unless intended; consider excluding large fixtures via `exclude`).

**7.8.4 — Tag and publish.** Tag `v0.1.0`, push, confirm CI is green on the tag, then `cargo publish`. Verify the crate renders correctly on crates.io and docs.rs (all-features docs build).

**7.8.5 — Post-publish smoke test.** In a scratch project, `cargo add cinder` and run one example from the README against the published crate — the final confirmation that what shipped is what a user gets.

---

## Phase 7 Completion Checklist

- One runnable example per capability area; `cargo build --examples --all-features` green in CI.
- Every public item documented with a compiling `# Examples`; `cargo doc --no-deps --all-features` warning-free.
- README quickstart validated as a doctest; capability table marks v0.1 vs v0.2.
- Criterion benches exist incl. the 50k-point Kalman case; baseline recorded with hardware noted.
- Default and all-features cold-build times measured and recorded.
- CI matrix covers Linux/macOS/Windows, MSRV 1.75, WASM, and all feature combinations.
- All revised v0.1 success criteria (7.7) verified.
- CHANGELOG written; `cargo publish --dry-run` clean; v0.1.0 tagged, published, and smoke-tested from crates.io.
