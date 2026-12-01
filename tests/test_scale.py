"""Phase 2 (scale.py): filters, dropout counts, flags, and the clustered model.

Everything runs on synthetic, made-up cards (no real API data, no network).
"""

from datetime import date

import numpy as np
import pandas as pd
import pytest

from psa_premium import db
from psa_premium.catalog import CatalogCard
from psa_premium.scale import (MAIN_FORMULA, FilterRules, add_features, apply_filters,
                               dropout_report, era_of, fit_model, interpret, leave_one_set_out,
                               load_cards, results_table, subset_of)


def make_cards(n_sets=8, per_set=30, slope=-0.02, seed=0):
    """Synthetic cards with a known within-set slope of ln(premium) on gem rate (pp)."""
    rng = np.random.default_rng(seed)
    rows = []
    for s in range(n_sets):
        set_effect = rng.normal(0, 0.3)
        for i in range(per_set):
            gem = rng.uniform(10, 80)
            rarity = ["UR", "SIR", "IR"][i % 3]
            log_prem = 1.5 + set_effect + slope * gem + {"UR": 0, "SIR": 0.2, "IR": -0.1}[rarity] \
                + rng.normal(0, 0.15)
            psa9 = rng.uniform(10, 200)
            rows.append({
                "pokeinvest_id": f"pi_{s}_{i}", "name": f"Fakemon {i}", "set_name": f"Set {s}",
                "card_number": str(i + 1), "rarity_type": rarity,
                "release_date": f"{2018 + s // 2}-0{1 + s % 2}-15",
                "psa9_median": psa9, "psa10_median": psa9 * np.exp(log_prem),
                "psa9_sales": 20, "psa10_sales": 20, "psa9_window": 90, "psa10_window": 90,
                "psa_10": gem * 10, "pop_total": 1000, "snapshot_date": "2026-12-01",
            })
    return pd.DataFrame(rows)


def test_filters_drop_in_order_and_counts_add_up():
    df = make_cards(n_sets=2, per_set=6)
    df.loc[0, "psa10_median"] = np.nan                 # step 1
    df.loc[1, "psa9_sales"] = 4                        # step 2
    df.loc[2, ["psa10_sales", "psa9_window"]] = [3, 365]   # fails 2 AND 3: counted at step 2 only
    df.loc[3, "psa10_window"] = 181                    # step 3
    df.loc[6, "pop_total"] = np.nan                    # step 4 (Set 1)
    kept, table = apply_filters(df, FilterRules(min_sales=5, max_window_days=180))
    t = table.loc["Set 0"]
    assert t["dropped: no PSA 9 or PSA 10 price"] == 1
    assert t["dropped: < 5 sales at PSA 9 or PSA 10"] == 2
    assert t["dropped: price window > 180 days"] == 1
    assert t["usable"] == 2
    assert table.loc["Set 1", "dropped: no PSA population"] == 1
    steps = [c for c in table.columns if c.startswith("dropped")]
    assert (table["collected"] == table[steps].sum(axis=1) + table["usable"]).all()
    assert len(kept) == table["usable"].sum()


def test_thresholds_are_inclusive():
    df = make_cards(n_sets=1, per_set=3)
    df.loc[0, ["psa9_sales", "psa10_window"]] = [5, 180]       # exactly at the limits: kept
    kept, _ = apply_filters(df, FilterRules(5, 180))
    assert len(kept) == 3
    kept, _ = apply_filters(df, FilterRules(6, 180))
    assert len(kept) == 2                                       # only the 5-sale card drops
    kept, _ = apply_filters(df, FilterRules(5, 179))
    assert len(kept) == 2                                       # only the 180-day card drops


def test_dropout_report_adds_collection_columns_and_total():
    df = make_cards(n_sets=2, per_set=5)
    _, table = apply_filters(df, FilterRules())
    meta = pd.DataFrame({"set_name": ["Set 0", "Set 1"], "release_date": ["2018-01-15", "2018-02-15"],
                         "cards_in_set": [12, 9], "excluded_common": [4, 2], "excluded_uncommon": [2, 1],
                         "excluded_known_404": [0, 0]})
    rep = dropout_report(table, meta)
    assert list(rep.index) == ["Set 0", "Set 1", "TOTAL"]
    assert rep.loc["Set 0", "excluded_by_rarity"] == 6
    assert rep.loc["Set 0", "not_on_pokeinvest"] == 12 - 6 - 5
    assert rep.loc["TOTAL", "collected"] == 10 and rep.loc["TOTAL", "cards_in_set"] == 21


def test_flags_era_subset_recent():
    assert era_of("2019-08-23") == "Sun & Moon" and era_of("2020-02-07") == "Sword & Shield"
    assert era_of("2025-09-26") == "Mega Evolution"
    assert subset_of("TG05") == "Trainer Gallery" and subset_of("GG56") == "Galarian Gallery"
    assert subset_of("SV083") == "Shiny Vault" and subset_of("SV1") == "Shiny Vault"
    assert subset_of("170") is None and subset_of(None) is None
    df = make_cards(n_sets=1, per_set=2)
    df["release_date"] = ["2026-06-02", "2026-05-31"]
    out = add_features(df, pd.Timestamp("2026-12-01"))
    assert list(out["recent_set"]) == [True, False]           # cutoff = 2026-06-01


def test_main_model_recovers_known_slope():
    df = add_features(make_cards(n_sets=10, per_set=40, slope=-0.02), pd.Timestamp("2026-12-01"))
    r = fit_model(df, MAIN_FORMULA, "main")
    assert r.n_sets == 10 and r.n_cards == 400
    assert r.ci_low < -0.02 < r.ci_high and r.p_cluster < 0.001
    assert r.se_cluster > 0 and r.se_hc3 > 0
    e, lo, hi = r.effect_10pp()
    assert e == pytest.approx((np.exp(10 * r.coef) - 1) * 100)
    assert "lower" in interpret(r)


def test_leave_one_set_out_has_one_fold_per_set():
    df = add_features(make_cards(n_sets=6, per_set=30), pd.Timestamp("2026-12-01"))
    loso = leave_one_set_out(df)
    assert len(loso) == 6 and (loso["sets"] == 5).all() and (loso["N"] == 150).all()
    table = results_table([fit_model(df, MAIN_FORMULA, "main")])
    assert table.loc[0, "effect_of_+10pp"].endswith("%)")


def test_load_cards_from_database():
    """End to end from the SQLite tables collection writes (made-up payload)."""
    conn = db.connect(":memory:")
    card = CatalogCard("111", "Fakemon", "7", "Ultra Rare", "Set A", "2024-01-01")
    db.upsert_catalog(conn, [card])
    db.add_card_if_missing(conn, {"pokeinvest_id": "pi_1", "name": "Fakemon", "set_name": "Set A",
                                  "card_number": "7", "rarity_type": "UR", "release_date": "2024-01-01"})
    payload = {"graded": [
        {"grader": "PSA", "grade": "10", "median_usd": 300.0, "sales": 9, "window_days": 90},
        {"grader": "PSA", "grade": "9", "median_usd": 100.0, "sales": 7, "window_days": 180},
        {"grader": "CGC", "grade": "10", "median_usd": 250.0, "sales": 3, "window_days": 90}],
        "population": {"psa_10": 40, "psa_total": 100}}
    d = date(2026, 12, 1)
    db.insert_prices(conn, "pi_1", payload, d)
    db.insert_population_from_prices(conn, "pi_1", payload, d)
    db.mark_catalog(conn, "111", "ok", d, "pi_1")
    row = load_cards(conn).iloc[0]
    assert (row["psa10_median"], row["psa9_median"]) == (300.0, 100.0)
    assert (row["psa9_sales"], row["psa9_window"]) == (7, 180)
    assert (row["psa_10"], row["pop_total"]) == (40, 100)


def test_interacted_model_drops_singletons_without_changing_slope():
    import statsmodels.formula.api as smf
    from psa_premium.scale import (INTERACTED_FORMULA, add_rarity_set_cells, cell_size_summary,
                                   fit_interacted)
    df = add_features(make_cards(n_sets=6, per_set=30, slope=-0.02), pd.Timestamp("2026-12-01"))
    extra = df.iloc[[0]].copy()
    extra["pokeinvest_id"], extra["rarity_type"] = "pi_lonely", "HR"      # a 1-card cell
    df = pd.concat([df, extra], ignore_index=True)

    cells = cell_size_summary(df)
    assert cells.loc["1 card", "cells"] == 1 and cells.loc["total", "cards"] == len(df)
    r = fit_interacted(df, "interacted")
    assert r.n_cards == len(df) - 1 and "1 singleton" in r.note
    full = smf.ols(INTERACTED_FORMULA, add_rarity_set_cells(df)).fit().params["gem_rate_pp"]
    assert r.coef == pytest.approx(full)                                  # singleton changes nothing
    assert r.ci_low < -0.02 < r.ci_high
