"""Turn raw database tables into one row of model features per card.

Pipeline (each step logs what it removed, so nothing disappears silently):
    1. Keep PSA sales of grade 9 and 10 inside the price window (default 90 days).
    2. Drop sales whose titles suggest they are not one clean copy (lot, proxy...).
    3. Drop price outliers: outside [median / k, median * k] within card+grade.
    4. Price each grade as the median of what's left; if too few sales, fall
       back to the /api/prices median (if *that* has enough sales).
    5. Require a PSA 9 and a PSA 10 price for each card, plus a usable
       population report; build ratios, logs and age.

Why medians: card sale prices are right-skewed (a few huge auction results),
and the median ignores them while the mean is pulled up.
Why logs: the premium is a ratio. ln(ratio) is symmetric (2x and 0.5x are
+0.69 and -0.69) and turns multiplicative effects into additive ones, which
is what a linear regression can fit.
"""

from __future__ import annotations

import logging
import re
import sqlite3
from datetime import date
from typing import Any

import numpy as np
import pandas as pd

from . import db

log = logging.getLogger(__name__)

DAYS_PER_MONTH = 365.25 / 12   # average month length, so age is in fractional months


# --- step 0: load ---------------------------------------------------------------
def _latest_on_or_before(conn: sqlite3.Connection, table: str, max_snapshot: str) -> pd.DataFrame:
    """Rows of each card's newest snapshot dated on or before `max_snapshot`."""
    return db.read_table(conn, f"""
        SELECT t.* FROM {table} t
        JOIN (SELECT pokeinvest_id, MAX(snapshot_date) AS d FROM {table}
              WHERE snapshot_date <= ? GROUP BY pokeinvest_id) m
          ON t.pokeinvest_id = m.pokeinvest_id AND t.snapshot_date = m.d""", (max_snapshot,))


def load_inputs(conn: sqlite3.Connection, card_ids: list[str] | None = None,
                max_snapshot: str | None = None) -> dict[str, pd.DataFrame]:
    """Read the tables features need. Only PSA 9/10 sales are pulled.

    Why PSA only: CGC/BGS slabs trade at different prices for the "same"
    number, so mixing graders would blur the PSA 10 vs PSA 9 comparison.

    `card_ids` restricts the analysis to those cards; `max_snapshot`
    (ISO date) ignores snapshots and sales after it. Together they pin an
    analysis to a fixed universe and date, so later fetches into the same
    database can't change it (used for the v1 reports).
    """
    sales_sql = "SELECT * FROM sales WHERE grader = 'PSA' AND grade IN ('9', '10')"
    if max_snapshot:
        inputs = {
            "cards": db.read_table(conn, "SELECT * FROM cards"),
            "sales": db.read_table(conn, sales_sql + " AND sale_date <= ?", (max_snapshot,)),
            "population": _latest_on_or_before(conn, "population_snapshots", max_snapshot),
            "prices": _latest_on_or_before(conn, "price_snapshots", max_snapshot),
        }
    else:
        inputs = {
            "cards": db.read_table(conn, "SELECT * FROM cards"),
            "sales": db.read_table(conn, sales_sql),
            "population": db.latest_population(conn),
            "prices": db.latest_prices(conn),
        }
    if card_ids is not None:
        keep = set(card_ids)
        inputs = {k: v[v["pokeinvest_id"].isin(keep)].reset_index(drop=True) for k, v in inputs.items()}
        missing = keep - set(inputs["cards"]["pokeinvest_id"])
        if missing:
            log.warning("%d pinned card(s) not in the database: %s", len(missing), sorted(missing)[:5])
    return inputs


def default_as_of(inputs: dict[str, pd.DataFrame]) -> date:
    """The "as of" date for the analysis: when the newest data was fetched.

    Why not today(): if you analyse data fetched three weeks ago, a 90-day
    window counted from today would quietly shrink to ~69 days of sales.
    """
    dates = []
    for name in ("population", "prices"):
        df = inputs[name]
        if len(df):
            dates.append(df["snapshot_date"].max())
    return date.fromisoformat(max(dates)) if dates else date.today()


# --- steps 1-3: sale cleaning ---------------------------------------------------
def filter_window(sales: pd.DataFrame, as_of: date, window_days: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Keep sales in (as_of - window_days, as_of]. Returns (kept, removed)."""
    sale_dates = pd.to_datetime(sales["sale_date"]).dt.date
    start = pd.Timestamp(as_of) - pd.Timedelta(days=window_days)
    mask = (sale_dates > start.date()) & (sale_dates <= as_of)
    removed = sales[~mask].assign(reason=f"older than {window_days} days")
    return sales[mask].copy(), removed


def filter_title_keywords(sales: pd.DataFrame, keywords: list[str]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Drop sales whose listing title contains an excluded keyword.

    Matching is whole-word and case-insensitive, with an optional plural "s":
    "lot" matches "Lot of 3" and "lots", but not "slot" or "Charlotte".
    """
    if not keywords:
        return sales.copy(), sales.iloc[0:0].assign(reason="")
    pattern = re.compile(r"\b(" + "|".join(map(re.escape, keywords)) + r")s?\b", re.IGNORECASE)
    titles = sales["title"].fillna("")
    hits = titles.str.extract(pattern, expand=False)   # the keyword that matched, or NaN
    mask = hits.isna()
    removed = sales[~mask].assign(reason="title keyword: " + hits[~mask].str.lower())
    return sales[mask].copy(), removed


def filter_price_outliers(sales: pd.DataFrame, multiple: float) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Drop sales outside [median / multiple, median * multiple] within card+grade.

    Why a multiplicative band: prices live on a ratio scale, so "3x too high"
    and "3x too low" are equally suspicious. A $5 sale of a $300 slab is
    almost certainly a mislabeled raw card or a scam; $3,000 is a typo or a
    different card. The band is centered on the median because the median is
    not dragged around by the very outliers we are trying to find.
    """
    med = sales.groupby(["pokeinvest_id", "grade"])["price_usd"].transform("median")
    mask = (sales["price_usd"] >= med / multiple) & (sales["price_usd"] <= med * multiple)
    removed = sales[~mask].assign(reason=f"price outside median/{multiple:g}..median*{multiple:g}")
    return sales[mask].copy(), removed


def clean_sales(sales: pd.DataFrame, settings: dict[str, Any], as_of: date) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Run window -> keyword -> outlier filters. Returns (clean, removed_with_reason).

    Order matters: outlier medians are computed only after lots/proxies are
    gone, so junk listings can't shift the median used to judge other sales.
    """
    f = settings["features"]
    sales = sales.copy()
    sales["grade"] = sales["grade"].astype(str).str.replace(r"\.0$", "", regex=True)
    kept, r1 = filter_window(sales, as_of, f["price_window_days"])
    kept, r2 = filter_title_keywords(kept, f["title_exclude_keywords"])
    kept, r3 = filter_price_outliers(kept, f["outlier_multiple"])
    removed = pd.concat([r1, r2, r3], ignore_index=True)
    log.info("sales cleaning: %d in, %d kept; removed %d (window), %d (title keyword), %d (outlier)",
             len(sales), len(kept), len(r1), len(r2), len(r3))
    return kept, removed


# --- step 4: price per grade ------------------------------------------------------
def grade_prices(clean: pd.DataFrame, latest_prices: pd.DataFrame, card_ids: list[str],
                 min_sales: int) -> pd.DataFrame:
    """One row per (card, grade) with price, n_sales, source.

    source is 'sales' (median of our cleaned sales), 'api_median' (fallback
    to the /api/prices median when we have too few individual sales) or
    'none' (not enough data either way -> the card will be dropped).
    """
    stats = (clean.groupby(["pokeinvest_id", "grade"])["price_usd"]
                  .agg(price="median", n_sales="size").reset_index())
    api = latest_prices[latest_prices["grader"] == "PSA"] if len(latest_prices) else latest_prices
    rows = []
    for cid in card_ids:
        for grade in ("9", "10"):
            s = stats[(stats["pokeinvest_id"] == cid) & (stats["grade"] == grade)]
            n = int(s["n_sales"].iloc[0]) if len(s) else 0
            if n >= min_sales:
                rows.append((cid, grade, float(s["price"].iloc[0]), n, "sales"))
                continue
            a = api[(api["pokeinvest_id"] == cid) & (api["grade"] == grade)] if len(api) else api
            if len(a) and pd.notna(a["median_usd"].iloc[0]) and (a["sales"].iloc[0] or 0) >= min_sales:
                rows.append((cid, grade, float(a["median_usd"].iloc[0]), int(a["sales"].iloc[0]), "api_median"))
            else:
                rows.append((cid, grade, np.nan, n, "none"))
    return pd.DataFrame(rows, columns=["pokeinvest_id", "grade", "price", "n_sales", "source"])


# --- step 5: assemble -------------------------------------------------------------
def build_features(inputs: dict[str, pd.DataFrame], settings: dict[str, Any],
                   as_of: date | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Build the modelling table. Returns (features, dropped_cards_with_reason)."""
    as_of = as_of or default_as_of(inputs)
    f = settings["features"]
    cards = inputs["cards"]
    if cards.empty:
        raise ValueError("the cards table is empty: run `python scripts/fetch.py` "
                         "(after build_universe.py) before the analysis")
    clean, _ = clean_sales(inputs["sales"], settings, as_of)
    gp = grade_prices(clean, inputs["prices"], cards["pokeinvest_id"].tolist(), f["min_sales_per_grade"])

    # Wide format: one row per card with psa9_* and psa10_* columns.
    wide = gp.pivot(index="pokeinvest_id", columns="grade", values=["price", "n_sales", "source"])
    wide.columns = [f"psa{g}_{v}" for v, g in wide.columns]
    wide = wide.rename(columns={"psa9_n_sales": "psa9_n", "psa10_n_sales": "psa10_n"}).reset_index()

    pop = inputs["population"][["pokeinvest_id", "psa_10", "total"]].rename(columns={"total": "pop_total"})
    df = cards.merge(wide, on="pokeinvest_id", how="left").merge(pop, on="pokeinvest_id", how="left")

    # Record every reason a card can't be used. A card can fail several checks;
    # we keep the first so the counts add up to the number dropped.
    reasons = pd.Series("", index=df.index)
    def flag(mask: pd.Series, why: str) -> None:
        reasons[mask & (reasons == "")] = why
    flag(df["psa10_price"].isna(), f"fewer than {f['min_sales_per_grade']} PSA 10 sales")
    flag(df["psa9_price"].isna(), f"fewer than {f['min_sales_per_grade']} PSA 9 sales")
    flag(df["pop_total"].isna() | (df["pop_total"] <= 0), "no PSA population data")
    flag(df["psa_10"].isna() | (df["psa_10"] <= 0), "zero PSA 10 population (log undefined)")

    dropped = df.loc[reasons != "", ["pokeinvest_id", "name", "set_name"]].assign(reason=reasons[reasons != ""])
    df = df.loc[reasons == ""].copy()
    for why, n in dropped["reason"].value_counts().items():
        log.info("dropped %d card(s): %s", n, why)
    log.info("features: %d of %d cards usable (as of %s)", len(df), len(cards), as_of)

    # The features themselves.
    df["psa9_price"] = df["psa9_price"].astype(float)
    df["psa10_price"] = df["psa10_price"].astype(float)
    df["premium_ratio"] = df["psa10_price"] / df["psa9_price"]
    df["log_premium"] = np.log(df["premium_ratio"])
    df["gem_rate"] = df["psa_10"] / df["pop_total"]
    df["log_gem_rate"] = np.log(df["gem_rate"])
    df["log_psa9_price"] = np.log(df["psa9_price"])
    release = pd.to_datetime(df["release_date"])
    df["card_age_months"] = (pd.Timestamp(as_of) - release).dt.days / DAYS_PER_MONTH
    df["log_pop_total"] = np.log(df["pop_total"].astype(float))
    df["rarity_type"] = df["rarity_type"].astype("category")
    df["set_name"] = df["set_name"].astype("category")
    df["as_of"] = as_of.isoformat()
    return df.reset_index(drop=True), dropped.reset_index(drop=True)


def features_from_db(conn: sqlite3.Connection, settings: dict[str, Any],
                     as_of: date | None = None, card_ids: list[str] | None = None,
                     max_snapshot: str | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Convenience wrapper: load tables then build features."""
    return build_features(load_inputs(conn, card_ids, max_snapshot), settings, as_of)
