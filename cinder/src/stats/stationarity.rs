// ADF and KPSS stationarity tests.

use crate::error::{CinderError, CinderWarning};
use crate::internal::{linalg, moments, special};

// ── Enums ─────────────────────────────────────────────────────────────────────

/// Deterministic component included in the ADF regression.
#[derive(Debug, Clone, PartialEq)]
pub enum AdfRegression {
    /// Intercept only (`'c'` in statsmodels). Default.
    Constant,
    /// Intercept and linear trend (`'ct'`).
    ConstantTrend,
    /// No deterministic terms (`'n'`).
    None,
}

// ── Result types ──────────────────────────────────────────────────────────────

/// Result of an Augmented Dickey-Fuller unit-root test.
#[derive(Debug, Clone)]
pub struct AdfResult {
    /// ADF t-statistic (`γ̂ / se(γ̂)`).
    pub statistic: f64,
    /// MacKinnon (2010) approximate p-value.
    pub p_value: f64,
    /// Lag order selected by AIC, or the user-supplied lag.
    pub used_lag: usize,
    /// Critical values at 1 %, 5 %, and 10 %; each entry is `(level, cv)`.
    pub critical_values: [(f64, f64); 3],
    /// Regression specification used.
    pub regression: AdfRegression,
    /// Non-fatal warnings.
    pub warnings: Vec<CinderWarning>,
}

// ── MacKinnon (2010) critical-value response surface ──────────────────────────
//
// For N = 1 (ADF, one unit root): cv(T) = c[0] + c[1]/T + c[2]/T² + c[3]/T³.
// Rows: 1 %, 5 %, 10 %.  Source: tau_2010s in statsmodels.tsa.adfvalues.

const CRIT_C: [[f64; 4]; 3] = [
    [-3.43035, -6.5393, -16.786, -79.433],
    [-2.86154, -2.8903, -4.234, -40.040],
    [-2.56677, -1.5384, -2.809, 0.0],
];
const CRIT_CT: [[f64; 4]; 3] = [
    [-3.95877, -9.0531, -28.428, -134.155],
    [-3.41049, -4.3904, -9.036, -45.374],
    [-3.12705, -2.5856, -3.925, -22.380],
];
const CRIT_N: [[f64; 4]; 3] = [
    [-2.56574, -2.2358, -3.627, 0.0],
    [-1.94100, -0.2686, -3.365, 31.223],
    [-1.61682, 0.2656, -2.714, 25.364],
];
const CRIT_LEVELS: [f64; 3] = [0.01, 0.05, 0.10];

// ── MacKinnon p-value parameters ─────────────────────────────────────────────
//
// For N = 1 and a given regression type, the p-value is:
//   p = Φ( polyval_asc(coef, stat) )
// where the polynomial is selected by stat ≤ tau_star (small-p) or stat > tau_star (large-p).
// Coefficient arrays are in ascending order: c[0] + c[1]·x + c[2]·x² (+ c[3]·x³).
// Source: _tau_smallps / _tau_largeps / _tau_stars / _tau_mins / _tau_maxs
//         in statsmodels.tsa.adfvalues, N=1 row (index 0).

// regression = 'c' (Constant)
const TAU_MAX_C: f64 = 2.74;
const TAU_MIN_C: f64 = -18.83;
const TAU_STAR_C: f64 = -1.61;
const SMALL_P_C: [f64; 3] = [2.1659, 1.4412, 0.038269];
const LARGE_P_C: [f64; 4] = [1.7339, 0.93202, -0.12745, -0.010368];

// regression = 'ct' (ConstantTrend)
const TAU_MAX_CT: f64 = 0.7;
const TAU_MIN_CT: f64 = -16.18;
const TAU_STAR_CT: f64 = -2.89;
const SMALL_P_CT: [f64; 3] = [3.2512, 1.6047, 0.049588];
const LARGE_P_CT: [f64; 4] = [2.5261, 0.61654, -0.37956, -0.060285];

// regression = 'n' (None)
const TAU_MIN_N: f64 = -19.04;
const TAU_STAR_N: f64 = -1.04;
const SMALL_P_N: [f64; 3] = [0.6344, 1.2378, 0.032496];
const LARGE_P_N: [f64; 4] = [0.4797, 0.93557, -0.06999, 0.033066];

// ── Internal helpers ──────────────────────────────────────────────────────────

fn n_const_cols(regression: &AdfRegression) -> usize {
    match regression {
        AdfRegression::None => 0,
        AdfRegression::Constant => 1,
        AdfRegression::ConstantTrend => 2,
    }
}

/// Evaluate a polynomial with ascending coefficients at `x`:
/// `c[0] + c[1]·x + c[2]·x² + …` using Horner's method.
fn polyval_asc(coef: &[f64], x: f64) -> f64 {
    coef.iter().rev().fold(0.0_f64, |acc, &c| acc * x + c)
}

/// MacKinnon (2010) critical values at 1 %, 5 %, 10 % for N = 1.
///
/// `n_obs` is the number of observations used in the final regression
/// (`n − used_lag − 1`), which is what statsmodels passes to `mackinnoncrit`.
fn mackinnon_crit(n_obs: usize, regression: &AdfRegression) -> [(f64, f64); 3] {
    let table = match regression {
        AdfRegression::Constant => &CRIT_C,
        AdfRegression::ConstantTrend => &CRIT_CT,
        AdfRegression::None => &CRIT_N,
    };
    let t = n_obs as f64;
    let mut cvs = [(0.0_f64, 0.0_f64); 3];
    for (i, row) in table.iter().enumerate() {
        let cv = row[0] + row[1] / t + row[2] / (t * t) + row[3] / (t * t * t);
        cvs[i] = (CRIT_LEVELS[i], cv);
    }
    cvs
}

/// MacKinnon (2010) approximate p-value for N = 1.
fn mackinnon_pvalue(stat: f64, regression: &AdfRegression) -> f64 {
    let (tau_max, tau_min, tau_star) = match regression {
        AdfRegression::Constant => (TAU_MAX_C, TAU_MIN_C, TAU_STAR_C),
        AdfRegression::ConstantTrend => (TAU_MAX_CT, TAU_MIN_CT, TAU_STAR_CT),
        AdfRegression::None => (f64::INFINITY, TAU_MIN_N, TAU_STAR_N),
    };
    if stat > tau_max {
        return 1.0;
    }
    if stat < tau_min {
        return 0.0;
    }
    let z = if stat <= tau_star {
        let coef: &[f64] = match regression {
            AdfRegression::Constant => &SMALL_P_C,
            AdfRegression::ConstantTrend => &SMALL_P_CT,
            AdfRegression::None => &SMALL_P_N,
        };
        polyval_asc(coef, stat)
    } else {
        let coef: &[f64] = match regression {
            AdfRegression::Constant => &LARGE_P_C,
            AdfRegression::ConstantTrend => &LARGE_P_CT,
            AdfRegression::None => &LARGE_P_N,
        };
        polyval_asc(coef, stat)
    };
    special::normal_cdf(z)
}

/// OLS for a single ADF lag model; returns `(t_statistic, rss, k)`.
///
/// The sample is `dy[t_start..]` (length `dy.len() − t_start`).
/// Column order: lagged level `y[t]`, `p` lagged differences, then constant and/or trend.
fn adf_ols_inner(
    y: &[f64],
    dy: &[f64],
    p: usize,
    t_start: usize,
    regression: &AdfRegression,
) -> Result<(f64, f64, usize), CinderError> {
    let n_const = n_const_cols(regression);
    let n_obs = dy.len() - t_start;
    let k = 1 + p + n_const;

    if n_obs <= k {
        return Err(CinderError::InsufficientObservations {
            function: "adf_test".to_string(),
            required: k + 1,
            actual: n_obs,
        });
    }

    let mut x_mat = vec![0.0_f64; n_obs * k];
    let mut y_dep = vec![0.0_f64; n_obs];

    for i in 0..n_obs {
        let t = t_start + i;
        y_dep[i] = dy[t];
        x_mat[i * k] = y[t]; // lagged level y_{t-1}
        for j in 1..=p {
            x_mat[i * k + j] = dy[t - j]; // lagged differences Δy_{t-j}
        }
        if n_const >= 1 {
            x_mat[i * k + 1 + p] = 1.0; // constant
        }
        if n_const >= 2 {
            x_mat[i * k + 2 + p] = (i + 1) as f64; // 1-indexed linear trend
        }
    }

    // Normal equations: (XᵀX) β = Xᵀy, factored via Cholesky.
    let xt = linalg::transpose(&x_mat, n_obs, k);
    let xtx = linalg::matmul(&xt, k, n_obs, &x_mat, n_obs, k)?;
    let xty = linalg::matvec(&xt, k, n_obs, &y_dep)?;
    let l = linalg::cholesky_factor(&xtx, k)?;
    let beta = linalg::cholesky_solve(&l, k, &xty);

    // Residuals and RSS.
    let y_hat = linalg::matvec(&x_mat, n_obs, k, &beta)?;
    let rss: f64 = y_dep.iter().zip(&y_hat).map(|(&yd, &yh)| (yd - yh).powi(2)).sum();

    // Standard error of γ̂ = beta[0]:
    //   se(γ̂) = sqrt( σ² · (XᵀX)⁻¹[0,0] )
    // (XᵀX)⁻¹[0,0] = x[0] where (XᵀX) x = e₀ is solved via the same Cholesky.
    let mut e0 = vec![0.0_f64; k];
    e0[0] = 1.0;
    let xtx_inv_e0 = linalg::cholesky_solve(&l, k, &e0);
    let sigma2 = rss / (n_obs - k) as f64;
    let se_gamma = (sigma2 * xtx_inv_e0[0]).sqrt();
    let t_stat = beta[0] / se_gamma;

    Ok((t_stat, rss, k))
}

// ── Public function ───────────────────────────────────────────────────────────

/// Augmented Dickey-Fuller unit-root test.
///
/// Tests H₀: the series has a unit root (non-stationary) against H₁: stationary.
/// A small p-value (< 0.05) rejects the null in favour of stationarity.
///
/// When `lags` is `None`, the lag order is selected by AIC on a fixed common sample
/// using the formula `⌈12 · (n/100)^0.25⌉` for the maximum lag, matching
/// `statsmodels.tsa.stattools.adfuller(autolag='AIC')`.
///
/// Critical values and the p-value use the MacKinnon (2010) response surface for N = 1.
///
/// # Errors
///
/// - [`CinderError::NonFiniteValue`] if any element is `NaN` or `±Inf`.
/// - [`CinderError::InsufficientObservations`] if `xs` is too short.
/// - [`CinderError::Singular`] if the design matrix is rank-deficient (e.g. constant series).
pub fn adf_test(
    xs: &[f64],
    lags: Option<usize>,
    regression: AdfRegression,
) -> Result<AdfResult, CinderError> {
    moments::check_finite(xs)?;
    let n = xs.len();
    let n_const = n_const_cols(&regression);

    // Minimum: p = 0 model with at least 2 residual dof requires n ≥ n_const + 4.
    moments::check_min_len(xs, n_const + 4, "adf_test")?;

    // Maximum lag: statsmodels uses ceil, not floor.
    let auto_max = (12.0 * (n as f64 / 100.0).powf(0.25)).ceil() as usize;
    let requested = lags.unwrap_or(auto_max);

    // Cap so the largest model has ≥ 2 residual dof on the common sample:
    //   n − 1 − max_lags ≥ (1 + max_lags + n_const) + 2  →  max_lags ≤ (n − n_const − 4) / 2
    let max_lags = requested.min((n.saturating_sub(n_const + 4)) / 2);

    let dy = moments::diff(xs, 1);

    // AIC-optimal lag selection on the common sample (t_start = max_lags for all p).
    let n_obs_common = n - 1 - max_lags;
    let mut best_lag = 0usize;
    let mut best_aic = f64::INFINITY;

    for p in 0..=max_lags {
        if let Ok((_, rss, k)) = adf_ols_inner(xs, &dy, p, max_lags, &regression) {
            let aic = n_obs_common as f64 * (rss / n_obs_common as f64).ln() + 2.0 * k as f64;
            if aic < best_aic {
                best_aic = aic;
                best_lag = p;
            }
        }
    }

    // Final regression: full sample for the chosen lag (t_start = best_lag).
    let (t_stat, _, _) = adf_ols_inner(xs, &dy, best_lag, best_lag, &regression)?;

    // Critical values use the final-fit sample size, matching statsmodels.
    let n_obs_final = n - 1 - best_lag;
    let critical_values = mackinnon_crit(n_obs_final, &regression);
    let p_value = mackinnon_pvalue(t_stat, &regression);

    Ok(AdfResult {
        statistic: t_stat,
        p_value,
        used_lag: best_lag,
        critical_values,
        regression,
        warnings: Vec::new(),
    })
}

// ── Unit tests ────────────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;

    // ── error cases ───────────────────────────────────────────────────────────

    #[test]
    fn adf_empty_returns_error() {
        assert!(matches!(
            adf_test(&[], None, AdfRegression::Constant),
            Err(CinderError::InsufficientObservations { .. })
        ));
    }

    #[test]
    fn adf_too_short_returns_error() {
        // Constant needs n ≥ 5 (n_const + 4 = 1 + 4 = 5)
        assert!(matches!(
            adf_test(&[1.0, 2.0, 3.0, 4.0], None, AdfRegression::Constant),
            Err(CinderError::InsufficientObservations { .. })
        ));
    }

    #[test]
    fn adf_nan_returns_error() {
        let xs = vec![1.0, 2.0, f64::NAN, 4.0, 5.0, 6.0, 7.0, 8.0];
        assert!(matches!(
            adf_test(&xs, None, AdfRegression::Constant),
            Err(CinderError::NonFiniteValue { .. })
        ));
    }

    #[test]
    fn adf_inf_returns_error() {
        let xs = vec![1.0, f64::INFINITY, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0];
        assert!(matches!(
            adf_test(&xs, None, AdfRegression::Constant),
            Err(CinderError::NonFiniteValue { .. })
        ));
    }

    #[test]
    fn adf_constant_series_returns_singular() {
        // All-constant series → y[t] collinear with the constant column → singular XᵀX.
        // n=26 → n_obs=25=5², so L[1,0]=sqrt(25)=5 exactly → s=25-25=0 detected reliably.
        let xs = vec![5.0_f64; 26];
        assert!(matches!(
            adf_test(&xs, Some(0), AdfRegression::Constant),
            Err(CinderError::Singular { .. })
        ));
    }

    // ── result structure ──────────────────────────────────────────────────────

    #[test]
    fn adf_result_critical_value_levels() {
        let xs: Vec<f64> = (0..50).map(|i| (i as f64 * 0.5_f64).sin() * 5.0).collect();
        let r = adf_test(&xs, Some(1), AdfRegression::Constant).unwrap();
        assert!((r.critical_values[0].0 - 0.01).abs() < 1e-15);
        assert!((r.critical_values[1].0 - 0.05).abs() < 1e-15);
        assert!((r.critical_values[2].0 - 0.10).abs() < 1e-15);
    }

    #[test]
    fn adf_critical_values_ordered() {
        // 1% CV < 5% CV < 10% CV (more negative = stronger rejection threshold).
        let xs: Vec<f64> = (0..50).map(|i| (i as f64 * 0.5_f64).sin() * 5.0).collect();
        let r = adf_test(&xs, Some(1), AdfRegression::Constant).unwrap();
        assert!(r.critical_values[0].1 < r.critical_values[1].1);
        assert!(r.critical_values[1].1 < r.critical_values[2].1);
    }

    #[test]
    fn adf_pvalue_in_unit_interval() {
        // Stationary sine wave: non-degenerate, RSS > 0, produces a valid t-statistic.
        let xs: Vec<f64> = (0..50).map(|i| (i as f64 * 0.5_f64).sin() * 5.0).collect();
        let r = adf_test(&xs, Some(1), AdfRegression::Constant).unwrap();
        assert!((0.0..=1.0).contains(&r.p_value), "p={}", r.p_value);
    }

    #[test]
    fn adf_regression_stored_correctly() {
        let xs: Vec<f64> = (0..50).map(|i| (i as f64 * 0.5_f64).sin() * 5.0).collect();
        let r = adf_test(&xs, Some(0), AdfRegression::None).unwrap();
        assert_eq!(r.regression, AdfRegression::None);
    }

    #[test]
    fn adf_warnings_empty() {
        let xs: Vec<f64> = (0..50).map(|i| (i as f64 * 0.5_f64).sin() * 5.0).collect();
        let r = adf_test(&xs, Some(1), AdfRegression::Constant).unwrap();
        assert!(r.warnings.is_empty());
    }

    // ── MacKinnon helpers ─────────────────────────────────────────────────────

    #[test]
    fn polyval_asc_degree2() {
        // 1 + 2x + 3x² at x=2: 1 + 4 + 12 = 17
        assert!((polyval_asc(&[1.0, 2.0, 3.0], 2.0) - 17.0).abs() < 1e-12);
    }

    #[test]
    fn mackinnon_pvalue_above_max_is_one() {
        assert_eq!(mackinnon_pvalue(3.0, &AdfRegression::Constant), 1.0);
    }

    #[test]
    fn mackinnon_pvalue_below_min_is_zero() {
        assert_eq!(mackinnon_pvalue(-20.0, &AdfRegression::Constant), 0.0);
    }
}
