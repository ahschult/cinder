//! Input validation and moment estimators.
// Functions here are used by algorithm modules added in later phases.
#![allow(dead_code)]

use crate::error::CinderError;

/// Returns an error if any element of `xs` is `NaN` or `±Inf`.
///
/// Called at the entry of every public algorithm.
pub(crate) fn check_finite(xs: &[f64]) -> Result<(), CinderError> {
    for (i, &x) in xs.iter().enumerate() {
        if !x.is_finite() {
            return Err(CinderError::NonFiniteValue { index: i });
        }
    }
    Ok(())
}

/// Returns an error if `xs.len() < needed`.
pub(crate) fn check_min_len(xs: &[f64], needed: usize, function: &str) -> Result<(), CinderError> {
    if xs.len() < needed {
        return Err(CinderError::InsufficientObservations {
            function: function.to_string(),
            required: needed,
            actual: xs.len(),
        });
    }
    Ok(())
}

/// Arithmetic mean of `xs`. Returns `0.0` for an empty slice.
pub(crate) fn mean(xs: &[f64]) -> f64 {
    if xs.is_empty() {
        return 0.0;
    }
    xs.iter().sum::<f64>() / xs.len() as f64
}

/// Variance of `xs` with `ddof` degrees-of-freedom correction.
///
/// Use `ddof = 1` for sample variance, `ddof = 0` for population variance.
/// Returns `0.0` when `xs.len() <= ddof`.
///
/// Uses Welford's one-pass algorithm for numerical stability.
pub(crate) fn variance(xs: &[f64], ddof: usize) -> f64 {
    let n = xs.len();
    if n <= ddof {
        return 0.0;
    }
    let mut m = 0.0_f64;
    let mut m2 = 0.0_f64;
    for (i, &x) in xs.iter().enumerate() {
        let delta = x - m;
        m += delta / (i + 1) as f64;
        m2 += delta * (x - m);
    }
    m2 / (n - ddof) as f64
}

/// Returns a new `Vec<f64>` with the sample mean subtracted.
pub(crate) fn demean(xs: &[f64]) -> Vec<f64> {
    let m = mean(xs);
    xs.iter().map(|&x| x - m).collect()
}

/// Computes the `d`-th order difference of `xs`.
///
/// - `d = 0` returns a copy of `xs`.
/// - `d = 1` returns `[xs[1]-xs[0], xs[2]-xs[1], ...]` (length `n-1`).
/// - `d = k` applies the first-difference operator `k` times (length `n-k`).
///
/// Returns an empty `Vec` if `xs.len() <= d`.
pub(crate) fn diff(xs: &[f64], d: usize) -> Vec<f64> {
    if d == 0 {
        return xs.to_vec();
    }
    let mut result = xs.to_vec();
    for _ in 0..d {
        if result.len() < 2 {
            return Vec::new();
        }
        result = result.windows(2).map(|w| w[1] - w[0]).collect();
    }
    result
}

#[cfg(test)]
mod tests {
    use super::*;

    // ── check_finite ────────────────────────────────────────────────────────

    #[test]
    fn check_finite_clean() {
        assert!(check_finite(&[1.0, 2.0, 3.0]).is_ok());
    }

    #[test]
    fn check_finite_nan_reports_index() {
        let xs = [1.0, 2.0, f64::NAN, 4.0];
        let err = check_finite(&xs).unwrap_err();
        assert_eq!(err, CinderError::NonFiniteValue { index: 2 });
    }

    #[test]
    fn check_finite_inf_reports_index() {
        let xs = [1.0, f64::INFINITY];
        let err = check_finite(&xs).unwrap_err();
        assert_eq!(err, CinderError::NonFiniteValue { index: 1 });
    }

    #[test]
    fn check_finite_neg_inf_reports_index() {
        let xs = [f64::NEG_INFINITY, 2.0];
        let err = check_finite(&xs).unwrap_err();
        assert_eq!(err, CinderError::NonFiniteValue { index: 0 });
    }

    #[test]
    fn check_finite_empty_ok() {
        assert!(check_finite(&[]).is_ok());
    }

    // ── check_min_len ───────────────────────────────────────────────────────

    #[test]
    fn check_min_len_ok() {
        assert!(check_min_len(&[1.0, 2.0, 3.0], 3, "f").is_ok());
    }

    #[test]
    fn check_min_len_fails() {
        let err = check_min_len(&[1.0], 3, "acf").unwrap_err();
        assert_eq!(
            err,
            CinderError::InsufficientObservations {
                function: "acf".to_string(),
                required: 3,
                actual: 1,
            }
        );
    }

    // ── mean ────────────────────────────────────────────────────────────────

    #[test]
    fn mean_basic() {
        let xs = [1.0, 2.0, 3.0, 4.0, 5.0];
        assert!((mean(&xs) - 3.0).abs() < 1e-15);
    }

    #[test]
    fn mean_empty() {
        assert_eq!(mean(&[]), 0.0);
    }

    #[test]
    fn mean_single() {
        assert_eq!(mean(&[7.0]), 7.0);
    }

    #[test]
    fn mean_all_identical() {
        assert!((mean(&[5.0, 5.0, 5.0]) - 5.0).abs() < 1e-15);
    }

    // ── variance ────────────────────────────────────────────────────────────

    #[test]
    fn variance_sample() {
        // [2, 4, 4, 4, 5, 5, 7, 9] — known sample variance = 4.5714...
        let xs = [2.0_f64, 4.0, 4.0, 4.0, 5.0, 5.0, 7.0, 9.0];
        let v = variance(&xs, 1);
        assert!((v - 4.571_428_571).abs() < 1e-9, "got {v}");
    }

    #[test]
    fn variance_population_ddof0() {
        let xs = [2.0_f64, 4.0, 4.0, 4.0, 5.0, 5.0, 7.0, 9.0];
        let v = variance(&xs, 0);
        assert!((v - 4.0).abs() < 1e-12, "got {v}");
    }

    #[test]
    fn variance_empty() {
        assert_eq!(variance(&[], 1), 0.0);
    }

    #[test]
    fn variance_single_sample() {
        // Sample variance of 1 element is undefined — we return 0.
        assert_eq!(variance(&[5.0], 1), 0.0);
    }

    #[test]
    fn variance_all_identical() {
        let xs = [3.0_f64; 10];
        assert!(variance(&xs, 1).abs() < 1e-15);
        assert!(variance(&xs, 0).abs() < 1e-15);
    }

    // ── demean ──────────────────────────────────────────────────────────────

    #[test]
    fn demean_basic() {
        let demeaned = demean(&[1.0, 2.0, 3.0]);
        assert!((demeaned[0] - (-1.0)).abs() < 1e-15);
        assert!((demeaned[1] - 0.0).abs() < 1e-15);
        assert!((demeaned[2] - 1.0).abs() < 1e-15);
    }

    #[test]
    fn demean_sum_is_zero() {
        let demeaned = demean(&[1.0, 3.0, 7.0, 11.0]);
        let sum: f64 = demeaned.iter().sum();
        assert!(sum.abs() < 1e-13);
    }

    // ── diff ────────────────────────────────────────────────────────────────

    #[test]
    fn diff_d0_is_identity() {
        let xs = vec![1.0, 3.0, 6.0, 10.0];
        assert_eq!(diff(&xs, 0), xs);
    }

    #[test]
    fn diff_d1() {
        let xs = [1.0, 3.0, 6.0, 10.0];
        assert_eq!(diff(&xs, 1), vec![2.0, 3.0, 4.0]);
    }

    #[test]
    fn diff_d2() {
        let xs = [1.0, 3.0, 6.0, 10.0];
        assert_eq!(diff(&xs, 2), vec![1.0, 1.0]);
    }

    #[test]
    fn diff_empty() {
        assert!(diff(&[], 1).is_empty());
    }

    #[test]
    fn diff_single() {
        // d=1 on a single-element slice → empty (length n-1 = 0)
        assert!(diff(&[5.0], 1).is_empty());
    }

    #[test]
    fn diff_too_many_orders() {
        // d > n → empty
        assert!(diff(&[1.0, 2.0], 3).is_empty());
    }
}
