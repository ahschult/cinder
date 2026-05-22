//! `cinder` — time series analysis for Rust.
//!
//! # Overview
//!
//! All numerical algorithms operate on `&[f64]` slices, making them universally usable,
//! free of required DataFrame dependencies, and WASM-compatible without modification.
//!
//! # Feature flags
//!
//! | Flag       | Adds                                                   | WASM safe |
//! |------------|--------------------------------------------------------|-----------|
//! | *(none)*   | Core algorithms — ACF, ADF, KPSS, Kalman, decomp       | Yes       |
//! | `spectral` | Periodogram and Lomb-Scargle via `rustfft`             | Yes       |
//! | `fit`      | Constrained MLE (ARIMA, GARCH) via `argmin`            | No        |
//! | `polars`   | `Series` / `DataFrame` extension traits               | No        |
//! | `pyo3`     | Python bindings                                        | No        |
//!
//! # Error handling
//!
//! All public fallible functions return `Result<T, CinderError>`. Warnings are
//! stored in `result.warnings` rather than returned as a tuple — the common path
//! stays `let acf = acf(&xs, 20)?;`.
//!
//! # No panics
//!
//! Zero `unwrap()` or `expect()` in `src/` outside `debug_assert!`. Every error
//! condition is returned as a `CinderError` variant.

mod error;
mod internal;
pub mod stats;

pub use error::{CinderError, CinderWarning};
