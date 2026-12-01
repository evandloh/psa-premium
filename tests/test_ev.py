"""EV math on an example small enough to compute on paper."""

import sqlite3
from pathlib import Path

import pytest

from psa_premium.ev import (GradePrice, expected_value, grade_probabilities, resolve_prices,
                            scale_gem_rate, scenarios)

COSTS = {"grading_fee_usd": 20, "shipping_insurance_usd": 10, "selling_fee_pct": 0.10,
         "gem_rate_haircut": 0.8, "optimistic_gem_multiplier": 1.5,
         "low_grade_price_factor": 1.0, "fallback_max_grade": 8, "min_sales_for_price": 3}


def _setup():
    # 25% PSA 10, 50% PSA 9, 25% PSA 8.  Prices 200 / 100 / 40 (8 and below via fallback, raw = 40).
    probs = grade_probabilities({10: 25, 9: 50, 8: 25})
    prices = resolve_prices({10: (200.0, 5), 9: (100.0, 5)}, raw_market_price=40.0, costs=COSTS)
    return probs, prices


def test_probabilities_sum_to_one():
    probs, _ = _setup()
    assert sum(probs.values()) == pytest.approx(1.0)
    assert probs[10] == 0.25 and probs[1] == 0.0


def test_hand_computed_ev():
    # net = price * 0.9      -> 180, 90, 36
    # profit = net - 30 - 30 -> 120, 30, -24      (raw 30, grading 20 + shipping 10)
    # EV = .25*120 + .5*30 + .25*(-24) = 30 + 15 - 6 = 39
    probs, prices = _setup()
    r = expected_value(probs, prices, raw_price=30, costs=COSTS)
    assert r.expected_profit == pytest.approx(39.0)
    assert r.prob_loss == pytest.approx(0.25)
    assert r.breakeven_raw_price == pytest.approx(69.0)   # E[net] 99 - 30 fixed costs
    assert r.breakeven_gem_rate is None and r.ev_if_no_tens > 0   # PSA 9 alone is profitable


def test_breakeven_gem_rate():
    # raw = 60: profits 90, 0, -54. Below-10 average = (.5*0 + .25*-54)/.75 = -18.
    # q* = 18 / (90 + 18) = 1/6, and EV at q* must be 0.
    probs, prices = _setup()
    r = expected_value(probs, prices, raw_price=60, costs=COSTS)
    assert r.breakeven_gem_rate == pytest.approx(1 / 6)
    at_be = expected_value(scale_gem_rate(probs, (1 / 6) / probs[10]), prices, 60, COSTS)
    assert at_be.expected_profit == pytest.approx(0.0, abs=1e-9)


def test_scale_gem_rate_keeps_shape():
    probs, _ = _setup()
    s = scale_gem_rate(probs, 0.8)
    assert s[10] == pytest.approx(0.20)
    assert sum(s.values()) == pytest.approx(1.0)
    assert s[9] / s[8] == pytest.approx(probs[9] / probs[8])   # 1-9 keep their ratio
    assert scale_gem_rate(probs, 10)[10] == 1.0                  # capped


def test_fallback_is_flagged_and_9_10_required():
    _, prices = _setup()
    assert prices[8].source.startswith("FALLBACK") and prices[8].price == 40.0
    with pytest.raises(ValueError):
        resolve_prices({10: (200.0, 5), 9: (100.0, 1)}, 40.0, COSTS)


def test_haircut_lowers_ev():
    probs, prices = _setup()
    sc = scenarios(probs, prices, 30, COSTS)
    assert sc["optimistic copy"].expected_profit > sc["pop report as-is"].expected_profit \
        > sc["base (haircut)"].expected_profit


# --- partial population rows (written from /api/prices: PSA 10 + total only) ----------
from datetime import date

from conftest import load_fixture
from psa_premium import db
from psa_premium.ev import (PartialPopulationError, is_partial_population, load_card_inputs, main,
                            missing_grades)


def _db_with_partial_row():
    conn = db.connect(":memory:")
    db.upsert_cards(conn, [{"pokeinvest_id": "pi_test", "name": "Testmon ex", "set_name": "Test Set"}])
    prices = load_fixture("prices_pi_test.json")          # population: psa_10=250, psa_total=1000
    db.insert_prices(conn, "pi_test", prices, date(2026, 12, 1))
    db.insert_population_from_prices(conn, "pi_test", prices, date(2026, 12, 1))
    return conn


def test_grade_probabilities_refuses_unknown_counts():
    with pytest.raises(PartialPopulationError):
        grade_probabilities({10: 250, 9: None, 8: float("nan")})
    # Grades simply left out (manual --pop) still count as 0.
    assert grade_probabilities({10: 1, 9: 3})[8] == 0.0


def test_partial_row_never_becomes_a_misleading_ev(settings):
    conn = _db_with_partial_row()
    ci = load_card_inputs(conn, "pi_test", settings)
    assert ci.pop_counts[10] == 250 and missing_grades(ci.pop_counts) == list(range(1, 10))
    assert is_partial_population(ci.pop_counts)
    # Treating NULL as 0 would have given P(10) = 1.0; we refuse instead.
    with pytest.raises(PartialPopulationError):
        grade_probabilities(ci.pop_counts)


def test_full_row_is_preferred_over_newer_partial_row(settings):
    conn = _db_with_partial_row()                         # partial row on 2026-12-01
    db.insert_population(conn, "pi_test", load_fixture("population_pi_test.json"), date(2026, 11, 20))
    ci = load_card_inputs(conn, "pi_test", settings)
    # The fixture's psa_1 is null (the schema allows it): a stray null in a full
    # row becomes 0 with a warning; the row is not "partial".
    assert not missing_grades(ci.pop_counts) and ci.pop_counts[1] == 0
    assert grade_probabilities(ci.pop_counts)[10] == pytest.approx(0.25)


def test_cli_refuses_partial_population(tmp_path, monkeypatch, capsys):
    root = tmp_path
    (root / "config").mkdir()
    real = Path(__file__).parent.parent / "config"
    for name in ("settings.yaml", "costs.yaml"):
        (root / "config" / name).write_text((real / name).read_text())
    conn = _db_with_partial_row()
    (root / "data").mkdir()
    disk = sqlite3.connect(root / "data" / "cards.db")
    conn.backup(disk)
    disk.close()
    monkeypatch.setenv("PSA_PREMIUM_ROOT", str(root))
    with pytest.raises(SystemExit) as exc:
        main(["--id", "pi_test", "--raw", "40"])
    assert exc.value.code == 2
    assert "refusing to treat them as 0" in capsys.readouterr().err
