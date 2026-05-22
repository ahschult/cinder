//! 1-D optimization primitive.
// Functions here are used by algorithm modules added in later phases.
#![allow(dead_code)]
//!
//! The general constrained multivariate optimizer (ARIMA/GARCH MLE) is NOT here —
//! it lives behind the `fit` feature via `argmin`. This module only contains the
//! Brent 1-D minimizer used by exponential-smoothing parameter fitting.

/// Brent's method for 1-D minimization on a bracketed interval `[a, b]`.
///
/// Combines golden-section search with parabolic interpolation.
/// Returns `(argmin, fmin)`.
///
/// # Parameters
/// - `f` — objective function (must have a unique minimum in `[a, b]`)
/// - `a`, `b` — search interval bounds (`a < b`)
/// - `tol` — relative tolerance on `argmin` (e.g. `1e-8`)
/// - `max_iter` — maximum number of function evaluations
pub(crate) fn brent_minimize<F: Fn(f64) -> f64>(
    f: F,
    mut a: f64,
    mut b: f64,
    tol: f64,
    max_iter: usize,
) -> (f64, f64) {
    // (3 - √5) / 2 — golden-section complement
    const CGOLD: f64 = 0.381_966_011_250_105_15;
    const ZEPS: f64 = 1.0e-10;

    let mut v = a + CGOLD * (b - a);
    let mut w = v;
    let mut x = v;
    let mut e = 0.0_f64; // step size on the iteration before last
    let mut d = 0.0_f64;
    let mut fx = f(x);
    let mut fv = fx;
    let mut fw = fx;

    for _ in 0..max_iter {
        let xm = 0.5 * (a + b);
        let tol1 = tol * x.abs() + ZEPS;
        let tol2 = 2.0 * tol1;

        // Convergence test
        if (x - xm).abs() <= tol2 - 0.5 * (b - a) {
            return (x, fx);
        }

        let (try_parabolic, p, q_par) = if e.abs() > tol1 {
            let r = (x - w) * (fx - fv);
            let mut q = (x - v) * (fx - fw);
            let mut p = (x - v) * q - (x - w) * r;
            q = 2.0 * (q - r);
            if q > 0.0 {
                p = -p;
            } else {
                q = -q;
            }
            (true, p, q)
        } else {
            (false, 0.0, 1.0)
        };

        let use_parabolic = try_parabolic
            && p.abs() < (0.5 * q_par * e).abs()
            && p > q_par * (a - x)
            && p < q_par * (b - x);

        d = if use_parabolic {
            let d_new = p / q_par;
            let u = x + d_new;
            // Don't evaluate too close to bracket ends.
            if (u - a) < tol2 || (b - u) < tol2 {
                if x < xm { tol1 } else { -tol1 }
            } else {
                e = d;
                d_new
            }
        } else {
            // Golden-section fallback
            e = if x < xm { b - x } else { a - x };
            CGOLD * e
        };

        let u = x + if d.abs() >= tol1 {
            d
        } else if d > 0.0 {
            tol1
        } else {
            -tol1
        };
        let fu = f(u);

        if fu <= fx {
            if u < x {
                b = x;
            } else {
                a = x;
            }
            v = w;
            fv = fw;
            w = x;
            fw = fx;
            x = u;
            fx = fu;
        } else {
            if u < x {
                a = u;
            } else {
                b = u;
            }
            if fu <= fw || w == x {
                v = w;
                fv = fw;
                w = u;
                fw = fu;
            } else if fu <= fv || v == x || v == w {
                v = u;
                fv = fu;
            }
        }
    }

    (x, fx)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn minimize_quadratic() {
        // f(x) = (x - 2)²  →  argmin = 2, fmin = 0
        let (xmin, fmin) = brent_minimize(|x| (x - 2.0).powi(2), 0.0, 5.0, 1e-8, 200);
        assert!((xmin - 2.0).abs() < 1e-6, "argmin = {xmin}");
        assert!(fmin.abs() < 1e-12, "fmin = {fmin}");
    }

    #[test]
    fn minimize_transcendental() {
        // f(x) = x * ln(x)  has minimum at x = 1/e ≈ 0.36788, fmin = -1/e
        let exact = 1.0 / std::f64::consts::E;
        let (xmin, fmin) = brent_minimize(|x| x * x.ln(), 0.05, 1.0, 1e-8, 200);
        assert!(
            (xmin - exact).abs() < 1e-6,
            "argmin = {xmin}, expected ≈ {exact}"
        );
        let expected_fmin = -1.0 / std::f64::consts::E;
        assert!((fmin - expected_fmin).abs() < 1e-10, "fmin = {fmin}");
    }
}
