//! Error and warning types for cinder.
//!
//! Every public fallible function returns `Result<T, CinderError>`.
//! Warnings are carried inside each result struct as `pub warnings: Vec<CinderWarning>`,
//! so the common call path stays `let acf = acf(&xs, 20)?;`.

use thiserror::Error;

/// All error conditions produced by cinder algorithms.
///
/// Every variant answers three questions: what went wrong, which input caused it,
/// and what to do next.
#[derive(Debug, Error, PartialEq)]
pub enum CinderError {
    /// A function received fewer observations than its minimum requirement.
    #[error(
        "'{function}' requires at least {required} observations but received {actual}; \
         provide a longer series"
    )]
    InsufficientObservations {
        function: String,
        required: usize,
        actual: usize,
    },

    /// A `NaN` or `±Inf` value was found in the input at the given index.
    #[error(
        "non-finite value (NaN or ±Inf) at index {index}; \
         remove or interpolate the value before calling cinder functions"
    )]
    NonFiniteValue { index: usize },

    /// A parameter value is outside its valid range.
    #[error("invalid value for parameter '{parameter}': {message}")]
    InvalidParameter { parameter: String, message: String },

    /// Matrix dimension mismatch in a linear algebra operation.
    #[error("dimension mismatch — expected {expected}, got {actual}")]
    DimensionMismatch { expected: String, actual: String },

    /// A matrix is singular (not positive definite) and cannot be factored.
    #[error(
        "matrix is singular and cannot be factored: {context}; \
         verify that the input matrix is positive definite"
    )]
    Singular { context: String },
}

/// Non-fatal conditions that accompany a result.
///
/// Warnings never prevent a result from being returned. They are stored in
/// `result.warnings` and should be inspected by the caller.
#[derive(Debug, Clone, PartialEq)]
pub enum CinderWarning {
    /// The series is short enough that results may be unreliable.
    ShortSeries { function: String, n: usize },
    /// An iterative algorithm converged but required more iterations than expected.
    ConvergenceSlowed {
        algorithm: String,
        iterations: usize,
    },
}

impl std::fmt::Display for CinderWarning {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            CinderWarning::ShortSeries { function, n } => write!(
                f,
                "'{function}' received a short series of {n} observations; \
                 results may be unreliable"
            ),
            CinderWarning::ConvergenceSlowed {
                algorithm,
                iterations,
            } => write!(
                f,
                "'{algorithm}' converged slowly after {iterations} iterations; \
                 results may be less precise"
            ),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    // ── CinderError display ─────────────────────────────────────────────────

    #[test]
    fn display_insufficient_observations() {
        let e = CinderError::InsufficientObservations {
            function: "acf".to_string(),
            required: 10,
            actual: 3,
        };
        assert_eq!(
            e.to_string(),
            "'acf' requires at least 10 observations but received 3; \
             provide a longer series"
        );
    }

    #[test]
    fn display_non_finite_value() {
        let e = CinderError::NonFiniteValue { index: 7 };
        assert_eq!(
            e.to_string(),
            "non-finite value (NaN or ±Inf) at index 7; \
             remove or interpolate the value before calling cinder functions"
        );
    }

    #[test]
    fn display_invalid_parameter() {
        let e = CinderError::InvalidParameter {
            parameter: "lambda".to_string(),
            message: "must be positive".to_string(),
        };
        assert_eq!(
            e.to_string(),
            "invalid value for parameter 'lambda': must be positive"
        );
    }

    #[test]
    fn display_dimension_mismatch() {
        let e = CinderError::DimensionMismatch {
            expected: "inner dimensions equal (a cols = 3)".to_string(),
            actual: "b rows = 2".to_string(),
        };
        assert_eq!(
            e.to_string(),
            "dimension mismatch — expected inner dimensions equal (a cols = 3), got b rows = 2"
        );
    }

    #[test]
    fn display_singular() {
        let e = CinderError::Singular {
            context: "Cholesky factorization failed: matrix is not positive definite".to_string(),
        };
        assert!(e.to_string().contains("singular"));
        assert!(e.to_string().contains("positive definite"));
    }

    // ── CinderWarning display ───────────────────────────────────────────────

    #[test]
    fn display_short_series() {
        let w = CinderWarning::ShortSeries {
            function: "acf".to_string(),
            n: 5,
        };
        assert_eq!(
            w.to_string(),
            "'acf' received a short series of 5 observations; results may be unreliable"
        );
    }

    #[test]
    fn display_convergence_slowed() {
        let w = CinderWarning::ConvergenceSlowed {
            algorithm: "brent".to_string(),
            iterations: 500,
        };
        assert_eq!(
            w.to_string(),
            "'brent' converged slowly after 500 iterations; results may be less precise"
        );
    }
}
