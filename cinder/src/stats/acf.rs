// ACF, PACF, and Ljung-Box portmanteau test.

use crate::error::{CinderError, CinderWarning};
use crate::internal::{moments, special};

// ── Result types ─────────────────────────────────────────────────────────────

/// Result of an autocorrelation function (ACF) computation.
#[derive(Debug, Clone)]
pub struct AcfResult {
    /// Autocorrelation values at lags 0, 1, …, lags. `values[0]` is always 1.0.
    pub values: Vec<f64>,
    /// White-noise confidence half-width `1.96 / √n` (constant for all lags).
    /// The 95% band is `values[k] ± confidence[k]`.
    pub confidence: Vec<f64>,
    /// Number of lags computed; length of `values` is `lags + 1`.
    pub lags: usize,
    /// Number of observations in the input series.
    pub n: usize,
    /// Non-fatal warnings generated during computation.
    pub warnings: Vec<CinderWarning>,
}

/// Result of a partial autocorrelation function (PACF) computation.
#[derive(Debug, Clone)]
pub struct PacfResult {
    /// PACF values at lags 0, 1, …, lags. `values[0]` is always 1.0.
    pub values: Vec<f64>,
    /// White-noise confidence half-width `1.96 / √n` (constant for all lags).
    pub confidence: Vec<f64>,
    /// Number of lags computed; length of `values` is `lags + 1`.
    pub lags: usize,
    /// Number of observations in the input series.
    pub n: usize,
    /// Non-fatal warnings generated during computation.
    pub warnings: Vec<CinderWarning>,
}

/// Result of a Ljung-Box portmanteau test.
#[derive(Debug, Clone)]
pub struct LjungBoxResult {
    /// Cumulative Q-statistic at each lag 1, …, lags. Length equals `lags`.
    pub statistic: Vec<f64>,
    /// p-value corresponding to each Q-statistic. Length equals `lags`.
    pub p_value: Vec<f64>,
    /// Number of lags tested.
    pub lags: usize,
    /// Non-fatal warnings generated during computation.
    pub warnings: Vec<CinderWarning>,
}

// ── Internal helper ───────────────────────────────────────────────────────────

/// ACF values at lags 0..=lags.
///
/// Caller is responsible for validation (`check_finite`, `check_min_len`).
/// Returns `values[0] = 1.0` and `values[k] = cov_k / var` for k ≥ 1,
/// where `var = Σ x_t² / n` (biased variance, consistent denominator for lag 0).
///
/// When `biased = true`: `cov_k = Σ x_t x_{t+k} / n` (MLE, matches `statsmodels acf`).
/// When `biased = false`: `cov_k = Σ x_t x_{t+k} / (n−k)` (adjusted, matches
/// `statsmodels pacf` default `ywadjusted` method).
///
/// All-constant series returns `[1.0, 0.0, 0.0, …]`.
fn acf_values_inner(xs: &[f64], lags: usize, biased: bool) -> Vec<f64> {
    let n = xs.len();
    let demeaned = moments::demean(xs);

    let var: f64 = demeaned.iter().map(|&x| x * x).sum::<f64>() / n as f64;

    let mut values = Vec::with_capacity(lags + 1);
    values.push(1.0);

    if var == 0.0 {
        values.resize(lags + 1, 0.0);
        return values;
    }

    for k in 1..=lags {
        let raw: f64 = demeaned[..n - k]
            .iter()
            .zip(&demeaned[k..])
            .map(|(&a, &b)| a * b)
            .sum::<f64>();
        let cov = if biased { raw / n as f64 } else { raw / (n - k) as f64 };
        values.push(cov / var);
    }

    values
}

// ── Public functions ──────────────────────────────────────────────────────────

/// Computes the autocorrelation function (ACF) of `xs` to `lags` lags.
///
/// Uses the biased estimator (dividing by `n`, not `n − k`), matching
/// `statsmodels.tsa.stattools.acf` default behaviour.
///
/// The confidence half-width in `result.confidence` is the white-noise
/// approximation `1.96 / √n`, constant for all lags (not the Bartlett band).
///
/// # Errors
///
/// - [`CinderError::NonFiniteValue`] if any element of `xs` is `NaN` or `±Inf`.
/// - [`CinderError::InsufficientObservations`] if `xs.len() < lags + 2`.
///
/// # Warnings
///
/// - [`CinderWarning::ShortSeries`] if `xs.len() < lags + 10`; high-lag estimates
///   are unreliable but are still returned.
pub fn acf(xs: &[f64], lags: usize) -> Result<AcfResult, CinderError> {
    moments::check_finite(xs)?;
    moments::check_min_len(xs, lags + 2, "acf")?;

    let n = xs.len();
    let values = acf_values_inner(xs, lags, true);
    let half_width = 1.96 / (n as f64).sqrt();
    let confidence = vec![half_width; lags + 1];

    let mut warnings = Vec::new();
    if n < lags + 10 {
        warnings.push(CinderWarning::ShortSeries {
            function: "acf".to_string(),
            n,
        });
    }

    Ok(AcfResult { values, confidence, lags, n, warnings })
}

/// Computes the partial autocorrelation function (PACF) via Levinson-Durbin.
///
/// Solves the Yule-Walker system using the Levinson-Durbin recursion — O(lags²),
/// no matrix inversion required. The reflection coefficient at each AR order is
/// the PACF value at that lag.
///
/// `values[0]` is always 1.0 (lag 0). Values may exceed `|1|` for near-unit-root
/// series; no clamping is applied, mirroring `statsmodels` behaviour. This is a
/// signal of near-singularity, not an error.
///
/// # Errors
///
/// - [`CinderError::NonFiniteValue`] if any element of `xs` is `NaN` or `±Inf`.
/// - [`CinderError::InsufficientObservations`] if `xs.len() < lags + 2`.
pub fn pacf(xs: &[f64], lags: usize) -> Result<PacfResult, CinderError> {
    moments::check_finite(xs)?;
    moments::check_min_len(xs, lags + 2, "pacf")?;

    let n = xs.len();
    // ywadjusted: unbiased covariance (÷(n−k)) normalized by biased variance — matches
    // statsmodels pacf(..., method='ywadjusted') default.
    let r = acf_values_inner(xs, lags, false);

    let mut pacf_values = Vec::with_capacity(lags + 1);
    pacf_values.push(1.0); // lag 0

    if lags >= 1 {
        // phi[j] = current AR coefficient at position j (1-indexed; phi[0] unused).
        let mut phi = vec![0.0_f64; lags + 1];

        // Order m = 1: reflection coefficient = r[1]
        phi[1] = r[1];
        pacf_values.push(r[1]);

        for m in 2..=lags {
            // Numerator: r[m] - Σ_{j=1}^{m-1} phi[j] · r[m-j]
            let num: f64 = r[m] - (1..m).map(|j| phi[j] * r[m - j]).sum::<f64>();
            // Denominator: 1 - Σ_{j=1}^{m-1} phi[j] · r[j]
            let den: f64 = 1.0 - (1..m).map(|j| phi[j] * r[j]).sum::<f64>();

            // Near-unit-root: denominator → 0; return 0 rather than ±Inf.
            let phi_mm = if den.abs() < f64::EPSILON { 0.0 } else { num / den };

            // phi_{m,j} = phi_{m-1,j} - phi_{m,m} · phi_{m-1,m-j}
            // All updates depend on the OLD phi values — snapshot before overwriting.
            let old: Vec<f64> = phi[1..m].to_vec(); // old[i] = phi[i+1] before update
            for j in 1..m {
                phi[j] = old[j - 1] - phi_mm * old[m - j - 1];
            }
            phi[m] = phi_mm;

            pacf_values.push(phi_mm);
        }
    }

    let half_width = 1.96 / (n as f64).sqrt();
    let confidence = vec![half_width; lags + 1];

    let mut warnings = Vec::new();
    if n < lags + 10 {
        warnings.push(CinderWarning::ShortSeries {
            function: "pacf".to_string(),
            n,
        });
    }

    Ok(PacfResult { values: pacf_values, confidence, lags, n, warnings })
}

/// Computes the Ljung-Box portmanteau test statistic at each lag up to `lags`.
///
/// `Q(h) = n(n+2) · Σ_{k=1}^{h} r_k² / (n − k)`
///
/// where `r_k` is the biased ACF at lag `k`. p-values are from the chi-square
/// distribution with `h` degrees of freedom.
///
/// **Note for residual testing:** when testing model residuals rather than raw
/// series, the degrees of freedom should be reduced by the number of fitted
/// parameters. This function always uses `df = h`; callers must adjust if needed.
///
/// # Errors
///
/// - [`CinderError::NonFiniteValue`] if any element of `xs` is `NaN` or `±Inf`.
/// - [`CinderError::InsufficientObservations`] if `xs.len() < lags + 2`.
pub fn ljung_box(xs: &[f64], lags: usize) -> Result<LjungBoxResult, CinderError> {
    moments::check_finite(xs)?;
    moments::check_min_len(xs, lags + 2, "ljung_box")?;

    let n = xs.len();
    let r = acf_values_inner(xs, lags, true);

    let nf = n as f64;
    let scale = nf * (nf + 2.0);

    let mut statistic = Vec::with_capacity(lags);
    let mut p_value = Vec::with_capacity(lags);
    let mut q = 0.0_f64;

    for (h, &rh) in r.iter().enumerate().skip(1) {
        q += rh * rh / (nf - h as f64);
        let q_h = scale * q;
        statistic.push(q_h);
        p_value.push(special::chi_square_sf(q_h, h as f64));
    }

    Ok(LjungBoxResult { statistic, p_value, lags, warnings: Vec::new() })
}

// ── Unit tests ────────────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;

    // ── acf edge cases ────────────────────────────────────────────────────────

    #[test]
    fn acf_empty_returns_error() {
        assert!(matches!(
            acf(&[], 1),
            Err(CinderError::InsufficientObservations { .. })
        ));
    }

    #[test]
    fn acf_too_short_returns_error() {
        // Need lags + 2 = 3, provide 2
        assert!(matches!(
            acf(&[1.0, 2.0], 1),
            Err(CinderError::InsufficientObservations { .. })
        ));
    }

    #[test]
    fn acf_nan_returns_error() {
        let xs = [1.0, f64::NAN, 3.0, 4.0];
        assert!(matches!(acf(&xs, 1), Err(CinderError::NonFiniteValue { .. })));
    }

    #[test]
    fn acf_inf_returns_error() {
        let xs = [1.0, f64::INFINITY, 3.0, 4.0];
        assert!(matches!(acf(&xs, 1), Err(CinderError::NonFiniteValue { .. })));
    }

    #[test]
    fn acf_lag0_is_one() {
        let xs: Vec<f64> = (1..=20).map(|x| x as f64).collect();
        let r = acf(&xs, 5).unwrap();
        assert!((r.values[0] - 1.0).abs() < 1e-15);
    }

    #[test]
    fn acf_all_constant_higher_lags_zero() {
        let xs = vec![3.0_f64; 20];
        let r = acf(&xs, 5).unwrap();
        assert!((r.values[0] - 1.0).abs() < 1e-15);
        for &v in &r.values[1..] {
            assert!(v.abs() < 1e-15, "expected 0, got {v}");
        }
    }

    #[test]
    fn acf_short_series_warning() {
        // n=12, lags=5 → n < lags + 10 = 15 → ShortSeries warning
        let xs: Vec<f64> = (1..=12).map(|x| x as f64).collect();
        let r = acf(&xs, 5).unwrap();
        assert_eq!(r.warnings.len(), 1);
        assert!(matches!(
            &r.warnings[0],
            CinderWarning::ShortSeries { function, .. } if function == "acf"
        ));
    }

    #[test]
    fn acf_no_warning_long_series() {
        let xs: Vec<f64> = (1..=100).map(|x| x as f64).collect();
        let r = acf(&xs, 5).unwrap();
        assert!(r.warnings.is_empty());
    }

    #[test]
    fn acf_confidence_is_constant() {
        let xs: Vec<f64> = (1..=50).map(|x| x as f64).collect();
        let r = acf(&xs, 10).unwrap();
        let expected = 1.96 / (50.0_f64).sqrt();
        for &c in &r.confidence {
            assert!((c - expected).abs() < 1e-15);
        }
    }

    // ── pacf edge cases ───────────────────────────────────────────────────────

    #[test]
    fn pacf_empty_returns_error() {
        assert!(matches!(
            pacf(&[], 1),
            Err(CinderError::InsufficientObservations { .. })
        ));
    }

    #[test]
    fn pacf_nan_returns_error() {
        let xs = [1.0, f64::NAN, 3.0, 4.0];
        assert!(matches!(pacf(&xs, 1), Err(CinderError::NonFiniteValue { .. })));
    }

    #[test]
    fn pacf_lag0_is_one() {
        let xs: Vec<f64> = (1..=20).map(|x| x as f64).collect();
        let r = pacf(&xs, 5).unwrap();
        assert!((r.values[0] - 1.0).abs() < 1e-15);
    }

    #[test]
    fn pacf_result_structure() {
        let xs: Vec<f64> = (1..=30).map(|x| x as f64).collect();
        let p = pacf(&xs, 5).unwrap();
        assert_eq!(p.values.len(), 6); // lags 0..=5
        assert_eq!(p.confidence.len(), 6);
        assert!((p.values[0] - 1.0).abs() < 1e-15);
        let hw = 1.96 / (30.0_f64).sqrt();
        for &c in &p.confidence {
            assert!((c - hw).abs() < 1e-15);
        }
    }

    #[test]
    fn pacf_all_constant() {
        let xs = vec![5.0_f64; 20];
        let r = pacf(&xs, 5).unwrap();
        assert!((r.values[0] - 1.0).abs() < 1e-15);
        for &v in &r.values[1..] {
            assert!(v.abs() < 1e-14, "expected 0, got {v}");
        }
    }

    // ── ljung_box edge cases ──────────────────────────────────────────────────

    #[test]
    fn ljung_box_empty_returns_error() {
        assert!(matches!(
            ljung_box(&[], 1),
            Err(CinderError::InsufficientObservations { .. })
        ));
    }

    #[test]
    fn ljung_box_nan_returns_error() {
        let xs = [1.0, f64::NAN, 3.0, 4.0];
        assert!(matches!(
            ljung_box(&xs, 1),
            Err(CinderError::NonFiniteValue { .. })
        ));
    }

    #[test]
    fn ljung_box_result_length() {
        let xs: Vec<f64> = (1..=30).map(|x| x as f64).collect();
        let r = ljung_box(&xs, 10).unwrap();
        assert_eq!(r.statistic.len(), 10);
        assert_eq!(r.p_value.len(), 10);
    }

    #[test]
    fn ljung_box_statistic_monotone() {
        // Q is a cumulative sum of non-negative terms, so it must be non-decreasing.
        let xs: Vec<f64> = (0..50).map(|i| (i as f64 * 0.5).sin()).collect();
        let r = ljung_box(&xs, 10).unwrap();
        for w in r.statistic.windows(2) {
            assert!(w[1] >= w[0], "Q not monotone: {} < {}", w[1], w[0]);
        }
    }

    #[test]
    fn ljung_box_pvalue_in_unit_interval() {
        let xs: Vec<f64> = (0..50).map(|i| (i as f64 * 0.5).sin()).collect();
        let r = ljung_box(&xs, 10).unwrap();
        for &p in &r.p_value {
            assert!((0.0..=1.0).contains(&p), "p-value {p} out of [0, 1]");
        }
    }
}
