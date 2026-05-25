// Correctness tests for ADF against statsmodels reference fixtures.

use cinder::stats::{AdfRegression, adf_test};

// ── Fixture helpers ───────────────────────────────────────────────────────────

fn load_json(path: &str) -> serde_json::Value {
    let s = std::fs::read_to_string(path).expect("fixture file missing — run generate_phase0.py");
    serde_json::from_str(&s).expect("invalid JSON in fixture")
}

fn load_sunspots() -> Vec<f64> {
    let path = "tests/fixtures/sunspots.csv";
    let mut rdr = csv::Reader::from_path(path).expect("sunspots.csv missing");
    rdr.records()
        .map(|r| r.unwrap()[1].parse::<f64>().unwrap())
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

// ── ADF correctness: sunspots ─────────────────────────────────────────────────

#[test]
fn adf_sunspots_statistic_matches_statsmodels() {
    let ss = load_sunspots();
    let fixture = load_json("tests/fixtures/sunspots_reference.json");
    let expected_stat = fixture["adf_statistic"].as_f64().unwrap();
    let tol = fixture["tolerance"]["adf_statistic"].as_f64().unwrap();

    let r = adf_test(&ss, None, AdfRegression::Constant).unwrap();
    assert!(
        (r.statistic - expected_stat).abs() <= tol,
        "ADF stat: got {:.8}, expected {:.8}, diff {:.2e}",
        r.statistic,
        expected_stat,
        (r.statistic - expected_stat).abs()
    );
}

#[test]
fn adf_sunspots_pvalue_matches_statsmodels() {
    let ss = load_sunspots();
    let fixture = load_json("tests/fixtures/sunspots_reference.json");
    let expected_pval = fixture["adf_pvalue"].as_f64().unwrap();
    let tol = 1e-3; // p-value tolerance is looser than statistic

    let r = adf_test(&ss, None, AdfRegression::Constant).unwrap();
    assert!(
        (r.p_value - expected_pval).abs() <= tol,
        "ADF p-value: got {:.8}, expected {:.8}, diff {:.2e}",
        r.p_value,
        expected_pval,
        (r.p_value - expected_pval).abs()
    );
}

#[test]
fn adf_sunspots_lag_matches_statsmodels() {
    let ss = load_sunspots();
    let fixture = load_json("tests/fixtures/sunspots_reference.json");
    let expected_lag = fixture["adf_lags"].as_u64().unwrap() as usize;

    let r = adf_test(&ss, None, AdfRegression::Constant).unwrap();
    assert_eq!(r.used_lag, expected_lag, "ADF lag: got {}, expected {}", r.used_lag, expected_lag);
}

#[test]
fn adf_sunspots_critical_values_match_statsmodels() {
    let ss = load_sunspots();
    let fixture = load_json("tests/fixtures/sunspots_reference.json");
    let tol = fixture["tolerance"]["adf_statistic"].as_f64().unwrap();

    let r = adf_test(&ss, None, AdfRegression::Constant).unwrap();

    let cv1 = fixture["adf_critical_values"]["1pct"].as_f64().unwrap();
    let cv5 = fixture["adf_critical_values"]["5pct"].as_f64().unwrap();
    let cv10 = fixture["adf_critical_values"]["10pct"].as_f64().unwrap();

    assert!((r.critical_values[0].1 - cv1).abs() <= tol, "CV 1%: got {:.8}, exp {:.8}", r.critical_values[0].1, cv1);
    assert!((r.critical_values[1].1 - cv5).abs() <= tol, "CV 5%: got {:.8}, exp {:.8}", r.critical_values[1].1, cv5);
    assert!((r.critical_values[2].1 - cv10).abs() <= tol, "CV 10%: got {:.8}, exp {:.8}", r.critical_values[2].1, cv10);
}

// ── ADF correctness: air_passengers ──────────────────────────────────────────

#[test]
fn adf_air_passengers_statistic_matches_statsmodels() {
    let fixture = load_json("tests/fixtures/air_passengers_reference.json");
    let expected_stat = fixture["adf_statistic"].as_f64().unwrap();
    let tol = fixture["tolerance"]["adf_statistic"].as_f64().unwrap();

    let r = adf_test(AIR_PASSENGERS, None, AdfRegression::Constant).unwrap();
    assert!(
        (r.statistic - expected_stat).abs() <= tol,
        "ADF stat: got {:.8}, expected {:.8}, diff {:.2e}",
        r.statistic,
        expected_stat,
        (r.statistic - expected_stat).abs()
    );
}

#[test]
fn adf_air_passengers_pvalue_matches_statsmodels() {
    let fixture = load_json("tests/fixtures/air_passengers_reference.json");
    let expected_pval = fixture["adf_pvalue"].as_f64().unwrap();
    let tol = 1e-3;

    let r = adf_test(AIR_PASSENGERS, None, AdfRegression::Constant).unwrap();
    assert!(
        (r.p_value - expected_pval).abs() <= tol,
        "ADF p-value: got {:.8}, expected {:.8}, diff {:.2e}",
        r.p_value,
        expected_pval,
        (r.p_value - expected_pval).abs()
    );
}

#[test]
fn adf_air_passengers_lag_matches_statsmodels() {
    let fixture = load_json("tests/fixtures/air_passengers_reference.json");
    let expected_lag = fixture["adf_lags"].as_u64().unwrap() as usize;

    let r = adf_test(AIR_PASSENGERS, None, AdfRegression::Constant).unwrap();
    assert_eq!(r.used_lag, expected_lag, "ADF lag: got {}, expected {}", r.used_lag, expected_lag);
}

#[test]
fn adf_air_passengers_critical_values_match_statsmodels() {
    let fixture = load_json("tests/fixtures/air_passengers_reference.json");
    let tol = fixture["tolerance"]["adf_statistic"].as_f64().unwrap();

    let r = adf_test(AIR_PASSENGERS, None, AdfRegression::Constant).unwrap();

    let cv1 = fixture["adf_critical_values"]["1pct"].as_f64().unwrap();
    let cv5 = fixture["adf_critical_values"]["5pct"].as_f64().unwrap();
    let cv10 = fixture["adf_critical_values"]["10pct"].as_f64().unwrap();

    assert!((r.critical_values[0].1 - cv1).abs() <= tol, "CV 1%: got {:.8}, exp {:.8}", r.critical_values[0].1, cv1);
    assert!((r.critical_values[1].1 - cv5).abs() <= tol, "CV 5%: got {:.8}, exp {:.8}", r.critical_values[1].1, cv5);
    assert!((r.critical_values[2].1 - cv10).abs() <= tol, "CV 10%: got {:.8}, exp {:.8}", r.critical_values[2].1, cv10);
}
