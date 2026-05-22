# cinder

**Time series analysis for Rust — ACF, Kalman, ARIMA, GARCH, and more.**

`cinder` is a native Rust time series library matching the surface of Python's `statsmodels`, `arch`, and `scipy.signal` — with no GIL, no runtime overhead, and WASM-compatible core algorithms.

## Install

```toml
[dependencies]
cinder = "0.1"
```

Optional features:

```toml
[dependencies]
cinder = { version = "0.1", features = ["spectral"] }  # periodogram + Lomb-Scargle
cinder = { version = "0.1", features = ["fit"] }       # ARIMA/GARCH MLE fitting
```

## Quick start

### Autocorrelation

```rust
use cinder::{CinderError, stats::acf};

fn main() -> Result<(), CinderError> {
    let series: Vec<f64> = /* your time series */ vec![];
    let result = acf(&series, 20)?;

    println!("  lag    acf      lower    upper");
    for (i, (&r, (&lo, &hi))) in result.values.iter()
        .zip(result.conf_lower.iter().zip(result.conf_upper.iter()))
        .enumerate()
    {
        let bar = if r > 0.0 { "+" } else { "-" };
        let width = (r.abs() * 40.0) as usize;
        println!("{:4}  {:6.3}  {:6.3}  {:6.3}  {}",
            i + 1, r, lo, hi, bar.repeat(width));
    }
    Ok(())
}
```

### Stationarity test (ADF)

```rust
use cinder::stats::adf_test;

let result = adf_test(&series, None)?;
println!("ADF statistic: {:.4}", result.statistic);
println!("p-value:       {:.4}", result.pvalue);
println!("lags used:     {}", result.lags);
```

### Kalman filter

```rust
use cinder::kalman::{LinearStateSpace, kalman_filter};

let model = LinearStateSpace { /* ... */ };
let observations: Vec<Option<f64>> = series.iter().map(|&x| Some(x)).collect();
let result = kalman_filter(&model, &observations)?;
println!("log-likelihood: {:.4}", result.log_likelihood);
```

## Feature flags

| Flag       | Adds                                              | WASM safe |
|------------|---------------------------------------------------|-----------|
| *(none)*   | Core algorithms — ACF, ADF, KPSS, decomposition, Kalman | Yes |
| `spectral` | Periodogram and Lomb-Scargle (`rustfft`)          | Yes       |
| `fit`      | Constrained MLE — ARIMA, GARCH (`argmin`)         | No        |
| `polars`   | `Series` / `DataFrame` extension traits           | No        |
| `pyo3`     | Python bindings                                   | No        |

The default (no features) crate compiles to `wasm32-unknown-unknown` with zero non-`std` dependencies beyond `thiserror`.

## Capability map

| Category       | Algorithms                                          | Python equivalent         |
|----------------|-----------------------------------------------------|---------------------------|
| Descriptive    | ACF, PACF, Ljung-Box, ADF, KPSS                     | `statsmodels`             |
| Spectral       | Periodogram, Lomb-Scargle *(spectral feature)*      | `scipy.signal`, `astropy` |
| Decomposition  | STL, classical (add/mult), HP filter                | `statsmodels`             |
| Kalman         | Linear KF + RTS smoother, EKF, UKF, EM fitting     | `pykalman`, `filterpy`    |
| Forecasting    | SES, Holt, Holt-Winters, ARIMA *(fit feature)*      | `statsmodels`             |
| Volatility     | GARCH, EGARCH, GJR-GARCH *(fit feature)*            | `arch`                    |
| Multivariate   | VAR, Engle-Granger, Johansen, Granger causality     | `statsmodels`             |

## Design

- **`&[f64]` core.** All algorithms take plain slices — no required DataFrame dependency.
- **No panics.** Every error condition returns `Result<_, CinderError>`. Zero `unwrap`/`expect` in `src/`.
- **Errors that answer three questions.** What went wrong, where in your data, and what to do next.
- **WASM by constraint.** The core layer compiles to `wasm32-unknown-unknown`; anything that cannot is behind a feature flag.

## License

Licensed under either of [MIT](LICENSE-MIT) or [Apache 2.0](LICENSE-APACHE) at your option.
