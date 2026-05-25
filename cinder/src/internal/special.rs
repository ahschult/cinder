//! Special functions for statistical computing.
// Functions here are used by algorithm modules added in later phases.
#![allow(dead_code)]
//!
//! Implemented directly so the WASM-minimal core has no external statistics dependency.
//! These back the chi-square p-values used by Ljung-Box (Phase 1).

use std::f64::consts::PI;

/// Natural log of the gamma function via the Lanczos approximation (g=7, n=9).
///
/// Valid for all `x > 0`.
pub(crate) fn ln_gamma(x: f64) -> f64 {
    // Coefficients from Numerical Recipes, 3rd ed., §6.1
    const G: f64 = 7.0;
    const C: [f64; 9] = [
        0.999_999_999_999_809_9,
        676.520_368_121_885_1,
        -1_259.139_216_722_402_8,
        771.323_428_777_653_1,
        -176.615_029_162_140_6,
        12.507_343_278_686_905,
        -0.138_571_095_265_720_12,
        9.984_369_578_019_572e-6,
        1.505_632_735_149_311_6e-7,
    ];

    if x < 0.5 {
        // Reflection formula: ln Γ(x) = ln(π/sin(πx)) - ln Γ(1-x)
        (PI / (PI * x).sin()).ln() - ln_gamma(1.0 - x)
    } else {
        let z = x - 1.0;
        let mut a = C[0];
        for (i, &ci) in C[1..].iter().enumerate() {
            a += ci / (z + (i + 1) as f64);
        }
        let t = z + G + 0.5;
        (2.0 * PI).sqrt().ln() + (z + 0.5) * t.ln() - t + a.ln()
    }
}

/// Regularized lower incomplete gamma function `P(a, x) = γ(a,x) / Γ(a)`.
///
/// Uses the series expansion for `x < a + 1`, the continued-fraction expansion otherwise.
/// Returns a value in `[0, 1]`.
pub(crate) fn gammp(a: f64, x: f64) -> f64 {
    if x < 0.0 || a <= 0.0 {
        return 0.0;
    }
    if x == 0.0 {
        return 0.0;
    }
    if x < a + 1.0 {
        gammp_series(a, x)
    } else {
        1.0 - gammq_cf(a, x)
    }
}

/// Series expansion for `P(a, x)` — converges for `x < a + 1`.
fn gammp_series(a: f64, x: f64) -> f64 {
    const MAX_ITER: usize = 300;
    const EPS: f64 = 3.0e-8;

    let gln = ln_gamma(a);
    let mut ap = a;
    let mut del = 1.0 / a;
    let mut sum = del;

    for _ in 0..MAX_ITER {
        ap += 1.0;
        del *= x / ap;
        sum += del;
        if del.abs() < sum.abs() * EPS {
            return sum * (-x + a * x.ln() - gln).exp();
        }
    }
    // Converged as well as it's going to.
    sum * (-x + a * x.ln() - gln).exp()
}

/// Continued-fraction for `Q(a, x) = 1 - P(a, x)` — converges for `x ≥ a + 1`.
fn gammq_cf(a: f64, x: f64) -> f64 {
    const MAX_ITER: usize = 300;
    const EPS: f64 = 3.0e-8;
    const FPMIN: f64 = 1.0e-300;

    let gln = ln_gamma(a);
    let mut b = x + 1.0 - a;
    let mut c = 1.0 / FPMIN;
    let mut d = 1.0 / b;
    let mut h = d;

    for i in 1..=MAX_ITER {
        let an = -(i as f64) * (i as f64 - a);
        b += 2.0;
        d = an * d + b;
        if d.abs() < FPMIN {
            d = FPMIN;
        }
        c = b + an / c;
        if c.abs() < FPMIN {
            c = FPMIN;
        }
        d = 1.0 / d;
        let del = d * c;
        h *= del;
        if (del - 1.0).abs() < EPS {
            return (-x + a * x.ln() - gln).exp() * h;
        }
    }
    (-x + a * x.ln() - gln).exp() * h
}

/// Standard normal CDF: `Φ(z) = P(Z ≤ z)`.
///
/// Uses `P(½, z²/2)` — the regularized lower incomplete gamma function, which equals
/// `erf(z / √2)` — so no extra dependency is required.
pub(crate) fn normal_cdf(z: f64) -> f64 {
    if z == 0.0 {
        return 0.5;
    }
    let p = gammp(0.5, z * z / 2.0);
    if z > 0.0 { 0.5 * (1.0 + p) } else { 0.5 * (1.0 - p) }
}

/// Chi-square survival function: `P(χ² > stat | df)`.
///
/// Returns the right-tail p-value for a chi-square statistic.
pub(crate) fn chi_square_sf(stat: f64, df: f64) -> f64 {
    if stat <= 0.0 {
        return 1.0;
    }
    1.0 - gammp(df / 2.0, stat / 2.0)
}

#[cfg(test)]
mod tests {
    use super::*;

    // ── ln_gamma ────────────────────────────────────────────────────────────

    #[test]
    fn ln_gamma_one() {
        assert!((ln_gamma(1.0) - 0.0).abs() < 1e-12);
    }

    #[test]
    fn ln_gamma_half_is_ln_sqrt_pi() {
        let expected = (PI.sqrt()).ln();
        assert!((ln_gamma(0.5) - expected).abs() < 1e-10);
    }

    #[test]
    fn ln_gamma_ten() {
        // Γ(10) = 9! = 362880
        let expected = (362_880.0_f64).ln();
        assert!((ln_gamma(10.0) - expected).abs() < 1e-9);
    }

    // ── gammp ───────────────────────────────────────────────────────────────

    #[test]
    fn gammp_at_zero() {
        assert_eq!(gammp(1.0, 0.0), 0.0);
        assert_eq!(gammp(2.5, 0.0), 0.0);
    }

    #[test]
    fn gammp_large_x_approaches_one() {
        // P(1, 100) should be very close to 1.
        let p = gammp(1.0, 100.0);
        assert!((p - 1.0).abs() < 1e-6, "got {p}");
    }

    #[test]
    fn gammp_known_value() {
        // P(1, 1) = 1 - e^{-1} ≈ 0.6321
        let p = gammp(1.0, 1.0);
        assert!((p - (1.0 - (-1.0_f64).exp())).abs() < 1e-9, "got {p}");
    }

    // ── normal_cdf ───────────────────────────────────────────────────────────

    #[test]
    fn normal_cdf_zero() {
        assert!((normal_cdf(0.0) - 0.5).abs() < 1e-15);
    }

    #[test]
    fn normal_cdf_positive() {
        // Φ(1.96) ≈ 0.975
        assert!((normal_cdf(1.96) - 0.975).abs() < 1e-4);
    }

    #[test]
    fn normal_cdf_negative() {
        // Φ(-1.96) ≈ 0.025
        assert!((normal_cdf(-1.96) - 0.025).abs() < 1e-4);
    }

    #[test]
    fn normal_cdf_symmetry() {
        // Φ(z) + Φ(-z) = 1
        for z in [0.5, 1.0, 2.0, 3.0] {
            let sum = normal_cdf(z) + normal_cdf(-z);
            assert!((sum - 1.0).abs() < 1e-12, "z={z}: sum={sum}");
        }
    }

    // ── chi_square_sf ────────────────────────────────────────────────────────

    #[test]
    fn chi_sq_sf_df1_at_3_841() {
        // Standard table: χ²=3.841, df=1 → p ≈ 0.05
        let p = chi_square_sf(3.841, 1.0);
        assert!((p - 0.05).abs() < 1e-4, "got {p}");
    }

    #[test]
    fn chi_sq_sf_df2_at_5_991() {
        // Standard table: χ²=5.991, df=2 → p ≈ 0.05
        let p = chi_square_sf(5.991, 2.0);
        assert!((p - 0.05).abs() < 1e-4, "got {p}");
    }

    #[test]
    fn chi_sq_sf_zero_stat() {
        assert_eq!(chi_square_sf(0.0, 1.0), 1.0);
    }

    #[test]
    fn chi_sq_sf_large_stat() {
        // Very large statistic → p close to 0.
        let p = chi_square_sf(1000.0, 1.0);
        assert!(p < 1e-10, "got {p}");
    }
}
