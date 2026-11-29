"""Outlier / keyword filters and the premium + gem-rate features, checked by hand."""

from datetime import date

import numpy as np
import pandas as pd
import pytest

from conftest import load_fixture
from psa_premium import db
from psa_premium.features import (build_features, filter_price_outliers, filter_title_keywords,
                                  load_inputs)

AS_OF = date(2026, 11, 20)


def _sales(prices, titles=None, grade="10"):
    titles = titles or [f"card {i}" for i in range(len(prices))]
    return pd.DataFrame({"pokeinvest_id": "pi_x", "grade": grade, "price_usd": prices,
                         "title": titles, "sale_date": "2026-11-01"})


def test_outlier_band_is_inclusive():
    # median = 100 -> keep [33.33.., 300]; 300 is exactly on the edge and stays.
    kept, removed = filter_price_outliers(_sales([100, 100, 100, 300, 301, 30]), 3.0)
    assert sorted(kept["price_usd"]) == [100, 100, 100, 300]
    assert sorted(removed["price_usd"]) == [30, 301]


def test_outliers_are_per_grade():
    s = pd.concat([_sales([100, 110, 90], grade="9"), _sales([1000, 1100, 900], grade="10")])
    kept, removed = filter_price_outliers(s, 3.0)
    assert len(removed) == 0      # $1000 is normal for a 10 even though it's 10x a 9


def test_keyword_filter_whole_words_only():
    titles = ["LOT of 3", "lots of cards", "Card slot sleeve", "Charlotte's PSA 10",
              "Custom art proxy", "Clean PSA 10"]
    kept, removed = filter_title_keywords(_sales([1] * 6, titles), ["lot", "proxy", "custom"])
    assert list(kept["title"]) == ["Card slot sleeve", "Charlotte's PSA 10", "Clean PSA 10"]
    # "lots" is reported under its base keyword "lot".
    assert list(removed["reason"]) == ["title keyword: lot", "title keyword: lot", "title keyword: custom"]


def _fixture_db():
    conn = db.connect(":memory:")
    db.upsert_cards(conn, [{"pokeinvest_id": "pi_test", "name": "Testmon ex", "set_name": "Test Set",
                            "card_number": "200", "rarity_type": "SIR", "release_date": "2025-11-20"}])
    db.insert_prices(conn, "pi_test", load_fixture("prices_pi_test.json"), AS_OF)
    db.insert_population(conn, "pi_test", load_fixture("population_pi_test.json"), AS_OF)
    for g in ("9", "10"):
        db.insert_sales(conn, "pi_test", load_fixture(f"sales_pi_test_psa{g}.json"))
    return conn


def test_features_by_hand(settings):
    # PSA 10: 8 sales -> drop LOT (keyword) -> median 260 -> drop $2500 (> 780) -> 6 left, median 255.
    # PSA 9 : 7 sales -> drop May sale (window) -> 'slot' kept -> 6 left, median 100.
    df, dropped = build_features(load_inputs(_fixture_db()), settings, as_of=AS_OF)
    assert dropped.empty
    r = df.iloc[0]
    assert r["psa10_price"] == 255 and r["psa10_n"] == 6 and r["psa10_source"] == "sales"
    assert r["psa9_price"] == 100 and r["psa9_n"] == 6
    assert r["premium_ratio"] == pytest.approx(2.55)
    assert r["log_premium"] == pytest.approx(np.log(2.55))
    assert r["gem_rate"] == pytest.approx(0.25)
    assert r["log_gem_rate"] == pytest.approx(np.log(0.25))
    assert r["card_age_months"] == pytest.approx(365 / (365.25 / 12))


def test_fallback_and_drop(settings):
    # Require 7 sales: PSA 9 falls back to the API median (12 sales), PSA 10 can't (API has 4) -> dropped.
    settings["features"]["min_sales_per_grade"] = 7
    df, dropped = build_features(load_inputs(_fixture_db()), settings, as_of=AS_OF)
    assert df.empty
    assert dropped.iloc[0]["reason"] == "fewer than 7 PSA 10 sales"
