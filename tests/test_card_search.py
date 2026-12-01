"""Card search (Phase 3a) on made-up cards. No network, no real data."""

import shutil
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from psa_premium import db
from psa_premium.card_search import (MISSING, build_table, clean_name, edit_distance, find,
                                     model_predictions, name_matches, normalize, search)
from psa_premium.catalog import CatalogCard

TODAY = pd.Timestamp("2026-12-01")
NAMES = ["Fakeon ex", "Fakeon GX (Full Art)", "Fakeon VMAX", "Fakeon & Mockrai GX",
         "Mockrai V", "Rotom Dex", "Exeggfake", "Flabébé", "Ho-Oh GX", "Fakeon ex - 060/131"]


def card_row(i, name, set_name="Set A", number=None, release="2024-01-01", p9=10.0, p10=40.0,
             s9=20, s10=20, w9=90, w10=90, psa10=300, total=1000, rarity="UR"):
    return {"pokeinvest_id": f"pi_{i}", "tcgplayer_id": str(1000 + i), "name": name,
            "set_name": set_name, "card_number": number or str(i + 1), "tcg_rarity": "Ultra Rare",
            "rarity_type": rarity, "release_date": release, "psa9_median": p9, "psa10_median": p10,
            "psa9_sales": s9, "psa10_sales": s10, "psa9_window": w9, "psa10_window": w10,
            "snapshot_date": "2026-12-01", "psa_10": psa10, "pop_total": total}


def name_cards():
    return pd.DataFrame([card_row(i, n) for i, n in enumerate(NAMES)])


def model_cards(n_sets=6, per_set=12, slope=-0.02, seed=0):
    """Made-up cards with a known within-set slope, enough to fit the main model."""
    rng = np.random.default_rng(seed)
    rows, i = [], 0
    for s in range(n_sets):
        eff = rng.normal(0, 0.2)
        for _ in range(per_set):
            gem = rng.uniform(15, 75)
            p9 = rng.uniform(20, 200)
            prem = np.exp(1.4 + eff + slope * gem + rng.normal(0, 0.1))
            rows.append(card_row(i, f"Testmon {i}", f"Set {s}", release=f"202{s % 4}-03-01",
                                 p9=p9, p10=p9 * prem, psa10=gem * 10, total=1000,
                                 rarity=["UR", "SIR", "IR"][i % 3]))
            i += 1
    return pd.DataFrame(rows)


# --- text ----------------------------------------------------------------------
def test_normalize_and_clean_name():
    assert normalize("Flabébé") == "flabebe"
    assert normalize("Farfetch'd") == "farfetchd"
    assert normalize("Ho-Oh GX") == "ho oh gx"
    assert clean_name("Fakeon ex - 060/131") == "Fakeon ex"
    assert clean_name("Fakeon V - TG05/TG30") == "Fakeon V"
    assert clean_name("Fakeon GX (Full Art)") == "Fakeon GX (Full Art)"


def test_edit_distance():
    assert edit_distance("fakeon", "fakeon") == 0
    assert edit_distance("fakon", "fakeon") == 1
    assert edit_distance("faekon", "fakeon") == 2
    assert edit_distance("a", "abcdefgh", limit=2) == 3        # stops early past the limit


# --- matching ------------------------------------------------------------------
def found(query, cards=None):
    m, fuzzy = find(name_cards() if cards is None else cards, query)
    return set(m["name"]), fuzzy


def test_finds_all_variants_and_tag_teams_case_insensitive():
    names, fuzzy = found("FAKEON")
    assert names == {"Fakeon ex", "Fakeon GX (Full Art)", "Fakeon VMAX", "Fakeon & Mockrai GX",
                     "Fakeon ex - 060/131"} and not fuzzy
    assert found("mockrai")[0] == {"Fakeon & Mockrai GX", "Mockrai V"}
    assert found("fakeon vmax")[0] == {"Fakeon VMAX"}
    assert found("fake")[0] >= {"Fakeon ex", "Fakeon VMAX"}       # prefix of a word


def test_short_words_match_whole_words_only():
    names, _ = found("ex")
    assert names == {"Fakeon ex", "Fakeon ex - 060/131"}           # not Rotom Dex / Exeggfake
    assert found("gx")[0] == {"Fakeon GX (Full Art)", "Fakeon & Mockrai GX", "Ho-Oh GX"}
    assert found("ho-oh")[0] == {"Ho-Oh GX"}


def test_accents_and_numbers_suffix():
    assert found("flabebe")[0] == {"Flabébé"}
    assert not name_matches("131", "Fakeon ex - 060/131")             # printed number is not the name


def test_typos_fall_back_to_fuzzy_only_when_nothing_exact():
    names, fuzzy = found("fakon")                                     # 1 typo, 5 letters
    assert fuzzy and "Fakeon ex" in names and "Mockrai V" not in names
    names, fuzzy = found("mokrai v")
    assert fuzzy and names == {"Mockrai V"}
    assert found("zzzzzz")[0] == set()
    assert found("ez")[0] == set()                                    # 2-letter words never fuzzy-match


# --- table ---------------------------------------------------------------------
def test_missing_values_show_dash_and_sort_last():
    cards = pd.DataFrame([
        card_row(0, "Fakeon A", p10=500.0),
        card_row(1, "Fakeon B", p9=np.nan, p10=np.nan, s9=np.nan, s10=np.nan, psa10=np.nan, total=np.nan),
        card_row(2, "Fakeon C", p9=np.nan, p10=900.0),
    ])
    preds = pd.DataFrame(columns=["pokeinvest_id", "predicted_premium", "residual_pct"])
    table, _, _ = build_table(cards, preds, TODAY)
    assert list(table["Card"]) == ["Fakeon C", "Fakeon A", "Fakeon B"]   # PSA 10 desc, missing last
    b = table.iloc[2]
    assert (b["PSA 9 (sales)"], b["PSA 10 (sales)"], b["Premium"], b["Gem rate"], b["PSA pop"]) == \
           (MISSING,) * 5
    c = table.iloc[0]
    assert c["Premium"] == MISSING and c["PSA 10 (sales)"] == "$900.00 (20)"
    assert table.iloc[1]["Premium"] == "50.00x" and table.iloc[1]["Gem rate"] == "30.0%"
    assert (table["Model pred."] == MISSING).all() and (table["Residual"] == MISSING).all()


def test_markers_for_subset_and_recent_sets():
    cards = pd.DataFrame([
        card_row(0, "Fakeon V", number="TG05"),
        card_row(1, "Fakeon VSTAR", number="GG12", release="2026-09-01"),
        card_row(2, "Fakeon ex", release="2026-09-01"),
        card_row(3, "Fakeon", release="2026-05-01"),                    # 7 months old: no marker
    ])
    preds = pd.DataFrame(columns=["pokeinvest_id", "predicted_premium", "residual_pct"])
    table, any_subset, any_recent = build_table(cards, preds, TODAY)
    marks = dict(zip(table["No."], table["Card"]))
    assert marks["TG05"].endswith(" *") and marks["GG12"].endswith(" *†")
    assert marks["3"].endswith(" †") and marks["4"] == "Fakeon"
    assert any_subset and any_recent


# --- model -------------------------------------------------------------------------
def test_predictions_only_for_cards_passing_filters():
    cards = model_cards()
    cards.loc[0, "psa9_sales"] = 3                          # fails >= 5 sales
    cards.loc[1, "psa10_window"] = 365                      # fails <= 180 days
    preds = model_predictions(cards, TODAY)
    assert "pi_0" not in set(preds["pokeinvest_id"]) and "pi_1" not in set(preds["pokeinvest_id"])
    assert len(preds) == len(cards) - 2
    row = cards.set_index("pokeinvest_id").loc["pi_5"]
    p = preds.set_index("pokeinvest_id").loc["pi_5"]
    actual = row["psa10_median"] / row["psa9_median"]
    assert p["residual_pct"] == pytest.approx((actual / p["predicted_premium"] - 1) * 100)
    assert abs(p["residual_pct"]) < 50                       # good fit on low-noise made-up data

    res = search(cards, "testmon", preds, TODAY, limit=None)
    by_name = dict(zip(res.table["Card"], res.table["Model pred."]))
    assert by_name["Testmon 0"] == MISSING and by_name["Testmon 5"].endswith("x")


def test_too_few_cards_gives_no_predictions():
    assert model_predictions(name_cards().head(3), TODAY).empty


# --- command line ------------------------------------------------------------------
def test_cli_end_to_end(tmp_path, monkeypatch, capsys):
    """Build a small made-up cards.db the way collection does, then run the script."""
    import importlib.util
    (tmp_path / "config").mkdir()
    shutil.copy(Path(__file__).parent.parent / "config" / "settings.yaml", tmp_path / "config")
    conn = db.connect(tmp_path / "data" / "cards.db")
    d = date(2026, 12, 1)
    rows = model_cards(n_sets=4, per_set=6).to_dict("records")
    rows.append(card_row(999, "Fakeon & Mockrai GX", "Set 0", p9=np.nan, s9=np.nan))
    for r in rows:
        card = CatalogCard(r["tcgplayer_id"], r["name"], r["card_number"], "Ultra Rare",
                           r["set_name"], r["release_date"])
        db.upsert_catalog(conn, [card])
        db.add_card_if_missing(conn, r)
        graded = [{"grader": "PSA", "grade": "10", "median_usd": r["psa10_median"],
                   "sales": r["psa10_sales"], "window_days": r["psa10_window"]}]
        if not np.isnan(r["psa9_median"]):
            graded.append({"grader": "PSA", "grade": "9", "median_usd": r["psa9_median"],
                           "sales": r["psa9_sales"], "window_days": r["psa9_window"]})
        payload = {"graded": graded, "population": {"psa_10": r["psa_10"], "psa_total": r["pop_total"]}}
        db.insert_prices(conn, r["pokeinvest_id"], payload, d)
        db.insert_population_from_prices(conn, r["pokeinvest_id"], payload, d)
        db.mark_catalog(conn, r["tcgplayer_id"], "ok", d, r["pokeinvest_id"])
    conn.close()
    monkeypatch.setenv("PSA_PREMIUM_ROOT", str(tmp_path))

    spec = importlib.util.spec_from_file_location("search_script",
                                                  Path(__file__).parent.parent / "scripts" / "search.py")
    script = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(script)

    assert script.main(["mockrai"]) == 0
    out = capsys.readouterr().out
    assert '1 card(s) matching "mockrai"' in out and "Fakeon & Mockrai GX" in out
    assert MISSING in out and "Prices by PokeInvest" in out

    assert script.main(["testmn"]) == 0                     # typo
    out = capsys.readouterr().out
    assert "showing close matches" in out and "Testmon" in out

    assert script.main(["nothing here"]) == 0
    assert "No cards match" in capsys.readouterr().out
