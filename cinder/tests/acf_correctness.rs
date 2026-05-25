// Correctness tests for ACF, PACF, and Ljung-Box against statsmodels reference fixtures.

use cinder::stats::{acf, ljung_box, pacf};

// ── Fixture helpers ───────────────────────────────────────────────────────────

fn load_json(path: &str) -> serde_json::Value {
    let s = std::fs::read_to_string(path).expect("fixture file missing — run generate_phase0.py");
    serde_json::from_str(&s).expect("invalid JSON in fixture")
}

fn json_f64_vec(v: &serde_json::Value, key: &str) -> Vec<f64> {
    v[key]
        .as_array()
        .unwrap_or_else(|| panic!("key '{key}' not found in fixture"))
        .iter()
        .map(|x| x.as_f64().unwrap())
        .collect()
}

const AIR_PASSENGERS: &[f64] = &[
    112., 118., 132., 129., 121., 135., 148., 148., 136., 119., 104., 118., 115., 126., 141.,
    135., 125., 149., 170., 170., 158., 133., 114., 140., 145., 150., 178., 163., 172., 178.,
    199., 199., 184., 162., 146., 166., 171., 180., 193., 181., 183., 218., 230., 242., 209.,
    191., 172., 194., 196., 196., 236., 235., 229., 243., 264., 272., 237., 211., 180., 201.,
    204., 188., 235., 227., 234., 264., 302., 293., 259., 229., 203., 229., 242., 233., 267.,
    269., 270., 315., 364., 347., 312., 274., 237., 278., 284., 277., 317., 313., 318., 374.,
    413., 405., 355., 306., 271., 306., 315., 301., 356., 348., 355., 422., 465., 467., 404.,
    347., 305., 336., 340., 318., 362., 348., 363., 435., 491., 505., 404., 359., 310., 337.,
    360., 342., 406., 396., 420., 472., 548., 559., 463., 407., 362., 405., 417., 391., 419.,
    461., 472., 535., 622., 606., 508., 461., 390., 432.,
];

fn load_sunspots() -> Vec<f64> {
    let path = "tests/fixtures/sunspots.csv";
    let mut rdr = csv::Reader::from_path(path).expect("sunspots.csv missing");
    rdr.records()
        .map(|r| r.unwrap()[1].parse::<f64>().unwrap())
        .collect()
}

// ── ACF correctness ───────────────────────────────────────────────────────────

#[test]
fn acf_air_passengers_matches_statsmodels() {
    let ref_path = "tests/fixtures/air_passengers_reference.json";
    let fixture = load_json(ref_path);
    let expected = json_f64_vec(&fixture, "acf");
    let tol = fixture["tolerance"]["acf"].as_f64().unwrap();

    let result = acf(AIR_PASSENGERS, 24).unwrap();

    assert_eq!(result.values.len(), 25); // lags 0..=24
    assert!((result.values[0] - 1.0).abs() < 1e-15, "lag-0 should be 1.0");

    for (k, (&got, &exp)) in result.values[1..].iter().zip(&expected).enumerate() {
        assert!(
            (got - exp).abs() <= tol,
            "ACF lag {}: got {got:.8}, expected {exp:.8}, diff {:.2e}",
            k + 1,
            (got - exp).abs()
        );
    }
}

// ── PACF correctness ──────────────────────────────────────────────────────────

#[test]
fn pacf_air_passengers_matches_statsmodels() {
    let ref_path = "tests/fixtures/air_passengers_reference.json";
    let fixture = load_json(ref_path);
    let expected = json_f64_vec(&fixture, "pacf");
    let tol = fixture["tolerance"]["acf"].as_f64().unwrap(); // same 1e-6 tolerance

    let result = pacf(AIR_PASSENGERS, 24).unwrap();

    assert_eq!(result.values.len(), 25);
    assert!((result.values[0] - 1.0).abs() < 1e-15, "lag-0 should be 1.0");

    for (k, (&got, &exp)) in result.values[1..].iter().zip(&expected).enumerate() {
        assert!(
            (got - exp).abs() <= tol,
            "PACF lag {}: got {got:.8}, expected {exp:.8}, diff {:.2e}",
            k + 1,
            (got - exp).abs()
        );
    }
}

#[test]
fn pacf_lag1_matches_fixture_not_acf() {
    // pacf() uses ywadjusted (unbiased cov ÷(n-k)), acf() uses biased (÷n).
    // They use different estimators, so PACF[1] ≠ ACF[1] — each matches its own reference.
    let a = acf(AIR_PASSENGERS, 1).unwrap();
    let p = pacf(AIR_PASSENGERS, 1).unwrap();
    assert!(
        (p.values[1] - a.values[1]).abs() > 1e-4,
        "PACF[1] and ACF[1] should differ (different estimators)"
    );
}

// ── Ljung-Box correctness ─────────────────────────────────────────────────────

#[test]
fn ljung_box_air_passengers_q_matches_statsmodels() {
    let ref_path = "tests/fixtures/air_passengers_reference.json";
    let fixture = load_json(ref_path);
    let expected_q = json_f64_vec(&fixture, "ljung_box_q");
    let tol = fixture["tolerance"]["ljung_box_q"].as_f64().unwrap();

    let result = ljung_box(AIR_PASSENGERS, 24).unwrap();

    for (h, (&got, &exp)) in result.statistic.iter().zip(&expected_q).enumerate() {
        assert!(
            (got - exp).abs() <= tol,
            "Ljung-Box Q lag {}: got {got:.6}, expected {exp:.6}, diff {:.2e}",
            h + 1,
            (got - exp).abs()
        );
    }
}

#[test]
fn ljung_box_air_passengers_pvalue_matches_statsmodels() {
    let ref_path = "tests/fixtures/air_passengers_reference.json";
    let fixture = load_json(ref_path);
    let expected_p = json_f64_vec(&fixture, "ljung_box_p");
    let tol = fixture["tolerance"]["ljung_box_p"].as_f64().unwrap();

    let result = ljung_box(AIR_PASSENGERS, 24).unwrap();

    for (h, (&got, &exp)) in result.p_value.iter().zip(&expected_p).enumerate() {
        assert!(
            (got - exp).abs() <= tol,
            "Ljung-Box p lag {}: got {got:.6}, expected {exp:.6}, diff {:.2e}",
            h + 1,
            (got - exp).abs()
        );
    }
}

#[test]
fn ljung_box_sunspots_q_at_lags_10_and_20() {
    let sunspots = load_sunspots();
    let ref_path = "tests/fixtures/sunspots_reference.json";
    let fixture = load_json(ref_path);
    let expected_q = json_f64_vec(&fixture, "ljung_box_q");
    let tol = fixture["tolerance"]["ljung_box_q"].as_f64().unwrap();

    let result = ljung_box(&sunspots, 20).unwrap();

    // Fixture stores Q at lags [10, 20]; our result is 0-indexed (index 9 = lag 10).
    assert!(
        (result.statistic[9] - expected_q[0]).abs() <= tol,
        "Q(10): got {:.4}, expected {:.4}",
        result.statistic[9],
        expected_q[0]
    );
    assert!(
        (result.statistic[19] - expected_q[1]).abs() <= tol,
        "Q(20): got {:.4}, expected {:.4}",
        result.statistic[19],
        expected_q[1]
    );
}

#[test]
fn ljung_box_sunspots_pvalue_at_lags_10_and_20() {
    let sunspots = load_sunspots();
    let ref_path = "tests/fixtures/sunspots_reference.json";
    let fixture = load_json(ref_path);
    let expected_p = json_f64_vec(&fixture, "ljung_box_p");
    let tol = fixture["tolerance"]["ljung_box_p"].as_f64().unwrap();

    let result = ljung_box(&sunspots, 20).unwrap();

    assert!(
        (result.p_value[9] - expected_p[0]).abs() <= tol,
        "p(10): got {:.6}, expected {:.6}",
        result.p_value[9],
        expected_p[0]
    );
    assert!(
        (result.p_value[19] - expected_p[1]).abs() <= tol,
        "p(20): got {:.6}, expected {:.6}",
        result.p_value[19],
        expected_p[1]
    );
}
