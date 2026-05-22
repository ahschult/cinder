# Contributing to cinder

## Algorithm correctness standard

Every new algorithm must include a correctness test comparing output to a pinned
reference implementation (`statsmodels`, `arch`, or `astropy`) on a fixture dataset.

**Tolerance is split by algorithm class:**

| Class | Tolerance | Rationale |
|-------|-----------|-----------|
| Deterministic transforms (ACF, decomposition, Kalman states given fixed params) | absolute `1e-6` | Closed-form; should be exact within float rounding |
| Documented lower-precision steps (ADF statistic, STL trend) | absolute `1e-4` | Multi-pass iteration or table interpolation |
| Fitting results (ARIMA, GARCH, optimized smoothing) | log-likelihood and point forecasts to a stated tolerance | The likelihood surface is flat near the optimum; two correct implementations routinely disagree on raw coefficients by more than `1e-4` |

Never assert raw ARIMA or GARCH coefficients to tight tolerance. Use
log-likelihood and h-step-ahead point forecasts instead.

The fixture reference environment is pinned in `tests/fixtures/scripts/requirements.txt`.
Do not upgrade it without re-generating all `*_reference.json` files and documenting
the change. "Matches statsmodels" is meaningless without a specific version.

## Naming conventions

- Functions are named for what they compute, not how: `acf(xs, lags)` not
  `compute_autocorrelation_function`.
- Fitted model structs end in `Fitted`: `ArimaFitted`, `GarchFitted`.
- Builder structs end in `Builder`.
- Result structs end in `Result` or carry a descriptive name: `AcfResult`, `AdfResult`.

## Return-type conventions

All public fallible functions return `Result<T, CinderError>`.

**Warnings live inside the result struct**, not in a `Result<(T, Vec<_>), _>` tuple.
Each result struct exposes `pub warnings: Vec<CinderWarning>` (or a `fn warnings(&self)`).
This keeps the common path clean: `let acf = acf(&xs, 20)?;`.

Never use `eprintln!` or `println!` in `src/` — the caller decides what to do with warnings.

## The no-panic rule

Zero `unwrap()` or `expect()` in `src/` outside `debug_assert!`. This is enforced
by the PR checklist and by `cargo clippy`.

If a condition is truly impossible (e.g. an index into a buffer you just allocated
to exactly that size), use `debug_assert!` to document the invariant. Do not use
`unwrap()` as a shortcut.

## Module boundary rule

`internal/` depends on nothing but `std` and `crate::error`.

Future algorithm modules (`stats/`, `kalman/`, `decomposition/`, etc.) may depend
on `internal/` and `error`, but never on each other. This rule keeps the option
of extracting any module into its own crate cheap and mechanical.

## Code style

- `rustfmt.toml` is the authority on all formatting disputes. Run `cargo fmt` before pushing.
- Comments explain *why*, not *what*. If removing the comment wouldn't confuse a future
  reader, don't write it.
- No multi-paragraph doc comments. One short sentence or a `# Examples` block is enough.

## PR checklist

Before opening a PR, confirm all of the following:

- [ ] No `unwrap()` or `expect()` in `src/` (outside `debug_assert!`)
- [ ] No `unsafe` blocks in `src/`
- [ ] No panics reachable from the public API
- [ ] Every new `pub` item has a doc comment with a `# Examples` block
- [ ] New dependencies are justified in the PR description
- [ ] Correctness test present with the correct tolerance class (see above)
- [ ] Tests cover: happy path, error cases, and edge cases (empty, single element, NaN)
- [ ] `cargo test` passes (default features)
- [ ] `cargo test --features spectral,fit` passes
- [ ] `cargo clippy --features spectral,fit -- -D warnings` is clean
- [ ] `cargo fmt --check` is clean
- [ ] `cargo doc --no-deps --features spectral,fit` generates without warnings
- [ ] `cargo build --target wasm32-unknown-unknown --no-default-features` succeeds
- [ ] `cargo metadata` parses cleanly

## Adding a new algorithm

1. **Check the harvest list first.** If the algorithm exists in the pairs trading
   codebase, extract and adapt it rather than reimplementing. Note: harvested code
   is treated as a full rewrite against a reference — application code hardcodes
   things a library must parameterize (fixed lags, a specific trend term, one data
   frequency). Confirm you have the right to relicense it under MIT/Apache.

2. **Write the fixture generation script first**, then the tests, then the implementation.
   If the reference output is hard to generate, reconsider the API.

3. **Do not put algorithm logic in `internal/`.** That module is for shared numeric
   primitives only. Algorithm implementations live in their own module under `src/`.

4. **Do not add an ndarray or nalgebra dependency** to the core or any WASM-safe module.
   Matrices are `&[f64]` in row-major order with explicit dimension arguments. If you
   need a new linear algebra operation, add it to `src/internal/linalg.rs` with tests.
