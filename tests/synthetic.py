"""Synthetic data with KNOWN true coefficients, for tests and offline demos.

Nothing here comes from PokeInvest. It exists so that (a) tests can check
the regression recovers a coefficient we planted, and (b) the whole
pipeline can be exercised without spending API calls.
"""

from __future__ import annotations

import sqlite3
from datetime import date, timedelta

import numpy as np
import pandas as pd

from psa_premium import db

SETS = {  # name -> release date (true set effects are below)
    "Set A": "2024-09-13", "Set B": "2024-11-08", "Set C": "2025-01-17",
    "Set D": "2025-03-28", "Set E": "2025-05-30",
}
SET_EFFECT = {"Set A": 0.0, "Set B": 0.10, "Set C": 0.25, "Set D": -0.05, "Set E": 0.15}
RARITY_EFFECT = {"SIR": 0.0, "IR": -0.10, "HR": -0.20, "UR": -0.15}

TRUE_BETA_GEM = -0.60      # elasticity of the premium w.r.t. gem rate
TRUE_BETA_PSA9 = 0.10
TRUE_INTERCEPT = 0.20


def synthetic_features(n: int = 300, seed: int = 0, noise_sd: float = 0.15) -> pd.DataFrame:
    """A features-shaped DataFrame whose log_premium follows a known linear model."""
    rng = np.random.default_rng(seed)
    sets = rng.choice(list(SETS), size=n)
    rarity = rng.choice(list(RARITY_EFFECT), size=n, p=[0.5, 0.2, 0.15, 0.15])
    gem = rng.uniform(0.05, 0.6, size=n)
    psa9 = np.exp(rng.uniform(np.log(30), np.log(800), size=n))
    log_premium = (TRUE_INTERCEPT + TRUE_BETA_GEM * np.log(gem) + TRUE_BETA_PSA9 * np.log(psa9)
                   + np.array([SET_EFFECT[s] for s in sets])
                   + np.array([RARITY_EFFECT[r] for r in rarity])
                   + rng.normal(0, noise_sd, size=n))
    as_of = date(2026, 11, 20)
    age = [(as_of - date.fromisoformat(SETS[s])).days / (365.25 / 12) for s in sets]
    return pd.DataFrame({
        "pokeinvest_id": [f"pi_syn{i}" for i in range(n)],
        "name": [f"Synthetic card {i}" for i in range(n)],
        "set_name": pd.Categorical(sets), "rarity_type": pd.Categorical(rarity),
        "gem_rate": gem, "log_gem_rate": np.log(gem),
        "psa9_price": psa9, "log_psa9_price": np.log(psa9),
        "psa10_price": psa9 * np.exp(log_premium),
        "premium_ratio": np.exp(log_premium), "log_premium": log_premium,
        "card_age_months": age,
    })


def populate_synthetic_db(conn: sqlite3.Connection, n: int = 60, seed: int = 1,
                          as_of: date = date(2026, 11, 20)) -> pd.DataFrame:
    """Fill a database as if fetch.py had run, from the same known model.

    Adds realistic mess on purpose (lot/proxy titles, wild outliers, thin
    cards) so the cleaning steps have something to remove.
    """
    rng = np.random.default_rng(seed)
    truth = synthetic_features(n=n, seed=seed)
    db.upsert_cards(conn, [{
        "pokeinvest_id": r.pokeinvest_id, "name": r.name, "set_name": r.set_name,
        "card_number": str(100 + i), "rarity_type": r.rarity_type,
        "release_date": SETS[r.set_name],
    } for i, r in enumerate(truth.itertuples())])

    for i, r in enumerate(truth.itertuples()):
        total = int(np.exp(rng.uniform(np.log(500), np.log(30000))))
        p10 = max(1, round(total * r.gem_rate))
        rest = total - p10
        shares = np.array([0.62, 0.22, 0.08, 0.03, 0.02, 0.01, 0.01, 0.005, 0.005])  # PSA 9..1
        counts = np.floor(rest * shares).astype(int)
        counts[0] += rest - counts.sum()          # rounding leftovers go to PSA 9
        pop = {f"psa_{g}": int(c) for g, c in zip(range(9, 0, -1), counts)}
        pop.update({"psa_10": p10, "total": total})
        db.insert_population(conn, r.pokeinvest_id, {
            "population": pop, "gem_rate_pct": round(100 * p10 / total, 2),
            "psa_last_updated": as_of.isoformat()}, as_of)

        raw = r.psa9_price * 0.45
        db.insert_prices(conn, r.pokeinvest_id, {
            "ungraded": {"median_usd": round(raw, 2), "sales": 40, "window_days": 30},
            "graded": [
                {"grader": "PSA", "grade": "10", "median_usd": round(r.psa10_price, 2), "sales": 12, "window_days": 90},
                {"grader": "PSA", "grade": "9", "median_usd": round(r.psa9_price, 2), "sales": 15, "window_days": 90},
                {"grader": "PSA", "grade": "8", "median_usd": round(r.psa9_price * 0.6, 2), "sales": 6, "window_days": 90},
            ]}, as_of)

        # Every 10th card is thin on PSA 10 sales -> exercises the fallback/drop logic.
        for grade, center in (("9", r.psa9_price), ("10", r.psa10_price)):
            n_sales = 3 if (grade == "10" and i % 10 == 0) else int(rng.integers(8, 30))
            sales = []
            for k in range(n_sales):
                d = as_of - timedelta(days=int(rng.integers(0, 170)))
                price = round(center * np.exp(rng.normal(0, 0.12)), 2)
                sales.append({"date": d.isoformat(), "price_usd": price, "grader": "PSA",
                              "grade": grade, "platform": "eBay", "sale_type": "auction",
                              "title": f"{r.name} PSA {grade} #{k}", "url": None})
            # Mess: one lot listing, one proxy, one absurd outlier per grade.
            d = (as_of - timedelta(days=5)).isoformat()
            sales += [
                {"date": d, "price_usd": round(center * 3.5, 2), "grader": "PSA", "grade": grade,
                 "platform": "eBay", "sale_type": "auction", "title": f"LOT of 4 {r.name} PSA {grade}"},
                {"date": d, "price_usd": round(center * 0.2, 2), "grader": "PSA", "grade": grade,
                 "platform": "eBay", "sale_type": "auction", "title": f"{r.name} PSA {grade} proxy"},
                {"date": d, "price_usd": round(center * 10, 2), "grader": "PSA", "grade": grade,
                 "platform": "eBay", "sale_type": "auction", "title": f"{r.name} PSA {grade} WOW"},
            ]
            db.insert_sales(conn, r.pokeinvest_id, {"sales": sales})
    return truth
