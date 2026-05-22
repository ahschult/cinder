//! Row-major linear algebra primitives.
// Functions here are used by algorithm modules added in later phases.
#![allow(dead_code)]
//!
//! Matrices are `&[f64]` in row-major order with explicit dimension arguments.
//! Only the operations needed by cinder algorithms are implemented here.

use crate::error::CinderError;

/// Matrix multiply: `A (ar×ac) · B (br×bc) → C (ar×bc)`.
///
/// Returns `DimensionMismatch` if `ac != br`.
pub(crate) fn matmul(
    a: &[f64],
    ar: usize,
    ac: usize,
    b: &[f64],
    br: usize,
    bc: usize,
) -> Result<Vec<f64>, CinderError> {
    if ac != br {
        return Err(CinderError::DimensionMismatch {
            expected: format!("inner dimensions equal (a cols = {ac})"),
            actual: format!("b rows = {br}"),
        });
    }
    let mut c = vec![0.0_f64; ar * bc];
    for i in 0..ar {
        for k in 0..ac {
            let aik = a[i * ac + k];
            for j in 0..bc {
                c[i * bc + j] += aik * b[k * bc + j];
            }
        }
    }
    Ok(c)
}

/// Matrix-vector multiply: `A (ar×ac) · x (ac) → y (ar)`.
///
/// Returns `DimensionMismatch` if `ac != x.len()`.
pub(crate) fn matvec(a: &[f64], ar: usize, ac: usize, x: &[f64]) -> Result<Vec<f64>, CinderError> {
    if ac != x.len() {
        return Err(CinderError::DimensionMismatch {
            expected: format!("vector length = {ac}"),
            actual: format!("{}", x.len()),
        });
    }
    let mut y = vec![0.0_f64; ar];
    for i in 0..ar {
        for j in 0..ac {
            y[i] += a[i * ac + j] * x[j];
        }
    }
    Ok(y)
}

/// Transpose of `A (r×c)` → `Aᵀ (c×r)`.
pub(crate) fn transpose(a: &[f64], r: usize, c: usize) -> Vec<f64> {
    let mut t = vec![0.0_f64; r * c];
    for i in 0..r {
        for j in 0..c {
            t[j * r + i] = a[i * c + j];
        }
    }
    t
}

/// Cholesky factorization of a symmetric positive-definite `n×n` matrix `A`.
///
/// Returns the lower-triangular factor `L` such that `A = L Lᵀ`.
/// Returns `Singular` if a non-positive pivot is encountered.
pub(crate) fn cholesky_factor(a: &[f64], n: usize) -> Result<Vec<f64>, CinderError> {
    let mut l = vec![0.0_f64; n * n];
    for i in 0..n {
        for j in 0..=i {
            let mut s = a[i * n + j];
            for k in 0..j {
                s -= l[i * n + k] * l[j * n + k];
            }
            if i == j {
                if s <= 0.0 {
                    return Err(CinderError::Singular {
                        context: "Cholesky factorization failed: matrix is not positive definite"
                            .to_string(),
                    });
                }
                l[i * n + i] = s.sqrt();
            } else {
                l[i * n + j] = s / l[j * n + j];
            }
        }
    }
    Ok(l)
}

/// Solve `A x = b` given the Cholesky factor `L` of `A` (i.e. `A = L Lᵀ`).
///
/// Performs forward substitution (`L y = b`) then back substitution (`Lᵀ x = y`).
pub(crate) fn cholesky_solve(l: &[f64], n: usize, b: &[f64]) -> Vec<f64> {
    // Forward: L y = b
    let mut y = vec![0.0_f64; n];
    for i in 0..n {
        let mut s = b[i];
        for j in 0..i {
            s -= l[i * n + j] * y[j];
        }
        y[i] = s / l[i * n + i];
    }
    // Back: Lᵀ x = y
    let mut x = vec![0.0_f64; n];
    for i in (0..n).rev() {
        let mut s = y[i];
        for j in (i + 1)..n {
            s -= l[j * n + i] * x[j];
        }
        x[i] = s / l[i * n + i];
    }
    x
}

#[cfg(test)]
mod tests {
    use super::*;

    // ── matmul ──────────────────────────────────────────────────────────────

    #[test]
    fn matmul_2x3_by_3x2() {
        // A = [[1,2,3],[4,5,6]], B = [[7,8],[9,10],[11,12]]
        // C = [[1*7+2*9+3*11, 1*8+2*10+3*12], [4*7+5*9+6*11, 4*8+5*10+6*12]]
        //   = [[58, 64], [139, 154]]
        let a = [1.0_f64, 2.0, 3.0, 4.0, 5.0, 6.0];
        let b = [7.0_f64, 8.0, 9.0, 10.0, 11.0, 12.0];
        let c = matmul(&a, 2, 3, &b, 3, 2).unwrap();
        assert_eq!(c, vec![58.0, 64.0, 139.0, 154.0]);
    }

    #[test]
    fn matmul_dimension_mismatch() {
        let a = [1.0_f64; 6]; // 2×3
        let b = [1.0_f64; 4]; // 2×2  (inner mismatch: 3 ≠ 2)
        assert!(matmul(&a, 2, 3, &b, 2, 2).is_err());
    }

    // ── matvec ──────────────────────────────────────────────────────────────

    #[test]
    fn matvec_basic() {
        // A = [[1,2],[3,4]], x = [1,2]  →  y = [5, 11]
        let a = [1.0_f64, 2.0, 3.0, 4.0];
        let x = [1.0_f64, 2.0];
        let y = matvec(&a, 2, 2, &x).unwrap();
        assert_eq!(y, vec![5.0, 11.0]);
    }

    #[test]
    fn matvec_dimension_mismatch() {
        let a = [1.0_f64; 4]; // 2×2
        let x = [1.0_f64; 3]; // length 3 ≠ 2
        assert!(matvec(&a, 2, 2, &x).is_err());
    }

    // ── transpose ───────────────────────────────────────────────────────────

    #[test]
    fn transpose_2x3() {
        let a = [1.0_f64, 2.0, 3.0, 4.0, 5.0, 6.0]; // 2×3
        let t = transpose(&a, 2, 3); // 3×2
        assert_eq!(t, vec![1.0, 4.0, 2.0, 5.0, 3.0, 6.0]);
    }

    #[test]
    fn transpose_round_trip() {
        let a: Vec<f64> = (1..=12).map(|x| x as f64).collect(); // 3×4
        let t = transpose(&a, 3, 4); // 4×3
        let tt = transpose(&t, 4, 3); // back to 3×4
        assert_eq!(tt, a);
    }

    // ── cholesky ────────────────────────────────────────────────────────────

    /// The 3×3 SPD matrix:
    ///   A = [[4, 2, 2], [2, 5, 3], [2, 3, 6]]
    /// has known Cholesky factor L (lower triangular):
    ///   L = [[2, 0, 0], [1, 2, 0], [1, 1, 2]]
    #[test]
    fn cholesky_3x3_known() {
        let a = [4.0_f64, 2.0, 2.0, 2.0, 5.0, 3.0, 2.0, 3.0, 6.0];
        let l = cholesky_factor(&a, 3).unwrap();
        let expected = [2.0_f64, 0.0, 0.0, 1.0, 2.0, 0.0, 1.0, 1.0, 2.0];
        for (got, exp) in l.iter().zip(expected.iter()) {
            assert!((got - exp).abs() < 1e-12, "got {got}, expected {exp}");
        }
    }

    #[test]
    fn cholesky_singular_returns_error() {
        // Non-positive-definite: [[1,2],[2,3]] is positive definite,
        // but [[-1,0],[0,1]] is not.
        let a = [-1.0_f64, 0.0, 0.0, 1.0];
        assert!(cholesky_factor(&a, 2).is_err());
    }

    // ── cholesky_solve ───────────────────────────────────────────────────────

    #[test]
    fn cholesky_solve_recovers_x() {
        // A x = b  →  x = A^{-1} b
        // A = [[4, 2, 2], [2, 5, 3], [2, 3, 6]], b = [8, 10, 11]
        // Ground truth: x ≈ [1, 1, 1]
        let a = [4.0_f64, 2.0, 2.0, 2.0, 5.0, 3.0, 2.0, 3.0, 6.0];
        let b = [8.0_f64, 10.0, 11.0];
        let l = cholesky_factor(&a, 3).unwrap();
        let x = cholesky_solve(&l, 3, &b);
        assert!((x[0] - 1.0).abs() < 1e-12, "x[0] = {}", x[0]);
        assert!((x[1] - 1.0).abs() < 1e-12, "x[1] = {}", x[1]);
        assert!((x[2] - 1.0).abs() < 1e-12, "x[2] = {}", x[2]);
    }

    #[test]
    fn cholesky_solve_2x2() {
        // A = [[4, 2], [2, 3]], b = [6, 5]  → x = [1, 1]
        let a = [4.0_f64, 2.0, 2.0, 3.0];
        let b = [6.0_f64, 5.0];
        let l = cholesky_factor(&a, 2).unwrap();
        let x = cholesky_solve(&l, 2, &b);
        assert!((x[0] - 1.0).abs() < 1e-12);
        assert!((x[1] - 1.0).abs() < 1e-12);
    }
}
