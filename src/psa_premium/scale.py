"""Phase 2: the premium regression on every collected set (zero API calls).

Differences from the original 45-card analysis (analysis.py / features.py):

* Prices are PokeInvest's own PSA 9 / PSA 10 medians, with the sale count and
  window (days) PokeInvest reports for each. Phase 1 fetched /api/prices only,
  so there are no individual sales to re-clean for most cards; using the
  medians for EVERY card keeps the sample uniform.
* Gem rate enters in percentage points (not logs), so the coefficient reads as
  "per +1 pp of gem rate". The original log-log spec is refit as a robustness
  row for an apples-to-apples comparison.
* Standard errors are clustered by set (cards in one set share hype, print run
  and grading cohort, so their errors are correlated). HC3 is shown alongside.

Filter rules (decided before looking at results, 2026-12-01):
  1. PSA 9 and PSA 10 each have >= 5 sales, AND
  2. both medians come from a window of <= 180 days.
Sets released < 6 months before collection are flagged, and the main model is
run with and without them.
"""

from __future__ import annotations

import logging
import re
import warnings
from dataclasses import dataclass
from typing import Any, Callable

import numpy as np
import pandas as pd
import sqlite3
import statsmodels.formula.api as smf

from . import db
from .analysis import collapse_rare_levels

log = logging.getLogger(__name__)

MAIN_FORMULA = "log_premium ~ gem_rate_pp + C(rarity_type, Treatment(\"UR\")) + C(set_fe)"
TERM = "gem_rate_pp"

# Subsets with poor PokeInvest graded-price coverage (Phase 1 finding).
SUBSET_RE = re.compile(r"^(TG|GG|SV)\d", re.IGNORECASE)
SUBSET_NAMES = {"TG": "Trainer Gallery", "GG": "Galarian Gallery", "SV": "Shiny Vault"}

# Eras by English release date of the set (first set of each era).
ERAS = [("Sun & Moon", "2017-01-01"), ("Sword & Shield", "2020-02-07"),
        ("Scarlet & Violet", "2023-03-31"), ("Mega Evolution", "2025-09-26")]


# --- data --------------------------------------------------------------------------
def load_cards(conn: sqlite3.Connection) -> pd.DataFrame:
    """One row per collected card: metadata, latest PSA 9/10 medians, latest population.

    Only cards PokeInvest resolved during collection (catalog status 'ok').
    """
    cards = db.read_table(conn, """
        SELECT k.pokeinvest_id, cc.tcgplayer_id, k.name, k.set_name, cc.card_number,
               cc.rarity AS tcg_rarity, k.rarity_type, k.release_date
        FROM catalog_cards cc JOIN cards k ON k.pokeinvest_id = cc.pokeinvest_id
        WHERE cc.status = 'ok'""")
    prices = db.latest_prices(conn)
    psa = prices[(prices["grader"] == "PSA") & prices["grade"].isin(["9", "10"])]
    wide = psa.pivot_table(index="pokeinvest_id", columns="grade",
                           values=["median_usd", "sales", "window_days"], aggfunc="first")
    short = {"median_usd": "median", "sales": "sales", "window_days": "window"}
    wide.columns = [f"psa{g}_{short[v]}" for v, g in wide.columns]
    snap = prices.groupby("pokeinvest_id")["snapshot_date"].max().rename("snapshot_date")
    pop = db.latest_population(conn)[["pokeinvest_id", "psa_10", "total"]].rename(
        columns={"total": "pop_total"})
    df = (cards.merge(wide.reset_index(), on="pokeinvest_id", how="left")
               .merge(snap.reset_index(), on="pokeinvest_id", how="left")
               .merge(pop, on="pokeinvest_id", how="left"))
    for col in ["psa9_median", "psa10_median", "psa9_sales", "psa10_sales",
                "psa9_window", "psa10_window", "psa_10", "pop_total"]:
        if col not in df:
            df[col] = np.nan
        df[col] = pd.to_numeric(df[col], errors="coerce")
    return df.drop_duplicates("pokeinvest_id").reset_index(drop=True)


def era_of(release_date: str) -> str:
    era = ERAS[0][0]
    for name, start in ERAS:
        if release_date >= start:
            era = name
    return era


def subset_of(card_number: Any) -> str | None:
    m = SUBSET_RE.match(str(card_number or ""))
    return SUBSET_NAMES[m.group(1).upper()] if m else None


def add_features(df: pd.DataFrame, collection_date: pd.Timestamp, recent_months: int = 6) -> pd.DataFrame:
    """Model variables and flags. Rows must already have both prices and a population."""
    df = df.copy()
    df["premium_ratio"] = df["psa10_median"] / df["psa9_median"]
    df["log_premium"] = np.log(df["premium_ratio"])
    df["gem_rate"] = df["psa_10"] / df["pop_total"]
    df["gem_rate_pp"] = 100 * df["gem_rate"]
    df["log_gem_rate"] = np.log(df["gem_rate"].where(df["gem_rate"] > 0))
    df["log_psa9_price"] = np.log(df["psa9_median"])
    df["era"] = df["release_date"].map(era_of)
    cutoff = collection_date - pd.DateOffset(months=recent_months)
    df["recent_set"] = pd.to_datetime(df["release_date"]) > cutoff
    df["subset"] = df["card_number"].map(subset_of)
    df["is_subset"] = df["subset"].notna()
    return df


# --- filters -----------------------------------------------------------------------
@dataclass(frozen=True)
class FilterRules:
    min_sales: int = 5
    max_window_days: int = 180

    def steps(self) -> list[tuple[str, Callable[[pd.DataFrame], pd.Series]]]:
        """Ordered filter steps. Each drops only cards still in the sample."""
        return [
            ("no PSA 9 or PSA 10 price",
             lambda d: d["psa9_median"].notna() & d["psa10_median"].notna()
                       & (d["psa9_median"] > 0) & (d["psa10_median"] > 0)),
            (f"< {self.min_sales} sales at PSA 9 or PSA 10",
             lambda d: (d["psa9_sales"] >= self.min_sales) & (d["psa10_sales"] >= self.min_sales)),
            (f"price window > {self.max_window_days} days",
             lambda d: (d["psa9_window"] <= self.max_window_days)
                       & (d["psa10_window"] <= self.max_window_days)),
            ("no PSA population",
             lambda d: d["pop_total"].notna() & (d["pop_total"] > 0) & d["psa_10"].notna()),
        ]


def apply_filters(df: pd.DataFrame, rules: FilterRules) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Run the filter steps in order. Returns (kept, dropout table by set).

    The dropout table has one row per set: cards collected, cards dropped at
    each step (first failing step only, so the columns add up), and cards kept.
    """
    remaining = df.copy()
    table = pd.DataFrame({"collected": df.groupby("set_name").size()})
    for label, keep in rules.steps():
        mask = keep(remaining).fillna(False).astype(bool)
        dropped = remaining.loc[~mask]
        table[f"dropped: {label}"] = dropped.groupby("set_name").size()
        log.info("filter '%s': dropped %d, %d left", label, len(dropped), int(mask.sum()))
        remaining = remaining.loc[mask]
    table["usable"] = remaining.groupby("set_name").size()
    table = table.fillna(0).astype(int)
    return remaining.reset_index(drop=True), table


def dropout_report(table: pd.DataFrame, sets_meta: pd.DataFrame | None = None) -> pd.DataFrame:
    """Dropout table sorted by release date, with pre-collection columns and a total row.

    `sets_meta` (reports/collection_plan.csv) supplies release date, cards in
    the set, and cards excluded by rarity before any API call was made.
    """
    out = table.copy()
    if sets_meta is not None:
        meta = sets_meta.set_index("set_name")
        excl = [c for c in meta.columns if c.startswith("excluded_") and c != "excluded_known_404"]
        front = pd.DataFrame({
            "release_date": meta["release_date"],
            "cards_in_set": meta["cards_in_set"],
            "excluded_by_rarity": meta[excl].sum(axis=1),
        })
        out = front.join(out, how="right")
        out["not_on_pokeinvest"] = (out["cards_in_set"] - out["excluded_by_rarity"]
                                    - out["collected"]).clip(lower=0)
        cols = ["release_date", "cards_in_set", "excluded_by_rarity", "not_on_pokeinvest"]
        out = out[cols + [c for c in out.columns if c not in cols]]
        out = out.sort_values("release_date")
    total = out.drop(columns=[c for c in ["release_date"] if c in out]).sum(numeric_only=True)
    total.name = "TOTAL"
    out = pd.concat([out, total.to_frame().T])
    if "release_date" in out:
        out.loc["TOTAL", "release_date"] = ""
    return out


# --- models ------------------------------------------------------------------------
@dataclass
class FitResult:
    label: str
    term: str
    coef: float
    se_cluster: float
    ci_low: float
    ci_high: float
    p_cluster: float
    se_hc3: float
    p_hc3: float
    n_cards: int
    n_sets: int
    r2: float
    note: str = ""
    res: Any = None

    def effect_10pp(self) -> tuple[float, float, float]:
        """% change in the PSA 10/9 ratio for +10 pp of gem rate (point, CI low, CI high)."""
        f = lambda b: (np.exp(10 * b) - 1) * 100
        return f(self.coef), f(self.ci_low), f(self.ci_high)


def prepare_design(df: pd.DataFrame, min_category_count: int) -> pd.DataFrame:
    """Rare rarity levels -> 'Other'. Sets keep their own fixed effect unless tiny.

    `set_fe` is the fixed-effect column (sets with < min_category_count cards
    merged, which avoids leverage-1 points); `set_name` stays untouched and is
    the cluster variable, so clusters are always real sets.
    """
    d = collapse_rare_levels(df, "rarity_type", min_category_count)
    d["set_fe"] = d["set_name"].astype(str)
    d = collapse_rare_levels(d, "set_fe", min_category_count)
    return d


def fit_model(df: pd.DataFrame, formula: str, label: str, term: str = TERM,
              min_category_count: int = 3, note: str = "") -> FitResult:
    """OLS with set-clustered SEs (main) and HC3 SEs (alongside)."""
    d = prepare_design(df, min_category_count)
    needed = [term, "log_premium"] + (["log_psa9_price"] if "log_psa9_price" in formula else [])
    d = d.dropna(subset=needed)
    groups = pd.Categorical(d["set_name"].astype(str)).codes
    model = smf.ols(formula, data=d)
    with warnings.catch_warnings():
        # With set fixed effects AND set clusters, the cluster covariance has
        # rank <= (number of sets - 1), below the number of parameters. That
        # only affects the joint Wald/F test statsmodels runs on all terms;
        # single-coefficient SEs (what we report) are fine.
        warnings.filterwarnings("ignore", message="covariance of constraints does not have full rank")
        cl = model.fit(cov_type="cluster", cov_kwds={"groups": groups}, use_t=True)
    hc3 = model.fit(cov_type="HC3")
    lo, hi = cl.conf_int().loc[term]
    return FitResult(label=label, term=term, coef=float(cl.params[term]),
                     se_cluster=float(cl.bse[term]), ci_low=float(lo), ci_high=float(hi),
                     p_cluster=float(cl.pvalues[term]), se_hc3=float(hc3.bse[term]),
                     p_hc3=float(hc3.pvalues[term]), n_cards=int(cl.nobs),
                     n_sets=int(d["set_name"].nunique()), r2=float(cl.rsquared), note=note, res=cl)


def interpret(r: FitResult) -> str:
    """Plain-English reading of a gem_rate_pp coefficient."""
    e, lo, hi = r.effect_10pp()
    direction = "higher" if e > 0 else "lower"
    return (f"Each +10 percentage points of gem rate goes with a PSA 10/PSA 9 price ratio about "
            f"{abs(e):.1f}% {direction} (95% CI {lo:+.1f}% to {hi:+.1f}%, set-clustered, "
            f"p = {r.p_cluster:.3g}), within sets and after adjusting for rarity "
            f"(additive set and rarity fixed effects, not rarity x set). "
            f"Example: a card at a 2.0x premium vs an otherwise similar card with a gem rate "
            f"10 pp higher, at about {2 * (1 + e / 100):.2f}x. An association, not a causal effect.")


def leave_one_set_out(df: pd.DataFrame, formula: str = MAIN_FORMULA, term: str = TERM,
                      min_category_count: int = 3) -> pd.DataFrame:
    """Refit the main model once per set, dropping that set. One row per fold."""
    rows = []
    for s in sorted(df["set_name"].astype(str).unique()):
        sub = df[df["set_name"].astype(str) != s]
        r = fit_model(sub, formula, f"without {s}", term, min_category_count)
        rows.append({"set_dropped": s, "coef": r.coef, "ci_low": r.ci_low, "ci_high": r.ci_high,
                     "p_cluster": r.p_cluster, "N": r.n_cards, "sets": r.n_sets})
    return pd.DataFrame(rows)


def results_table(rows: list[FitResult]) -> pd.DataFrame:
    """One row per specification for the robustness comparison."""
    out = []
    for r in rows:
        if r.term == TERM and np.isnan(r.coef):
            # Summary row (leave-one-set-out): ci_low/ci_high hold the min/max fold estimate.
            _, lo, hi = r.effect_10pp()
            effect = f"range {lo:+.1f}% to {hi:+.1f}% across folds"
        elif r.term == TERM:
            e, lo, hi = r.effect_10pp()
            effect = f"{e:+.1f}% ({lo:+.1f}% to {hi:+.1f}%)"
        else:
            effect = ""
        out.append({
            "specification": r.label, "term": r.term, "coef": r.coef,
            "se_cluster": r.se_cluster, "ci_low": r.ci_low, "ci_high": r.ci_high,
            "p_cluster": r.p_cluster, "se_hc3": r.se_hc3, "p_hc3": r.p_hc3,
            "effect_of_+10pp": effect, "N": r.n_cards, "sets": r.n_sets, "R2": r.r2, "note": r.note,
        })
    return pd.DataFrame(out)


# --- rarity x set (interacted) fixed effects ---------------------------------------
INTERACTED_FORMULA = "log_premium ~ gem_rate_pp + C(rarity_set)"


def add_rarity_set_cells(df: pd.DataFrame) -> pd.DataFrame:
    """Add `rarity_set` (one level per rarity x set combination) and its card count."""
    d = df.copy()
    d["rarity_set"] = d["rarity_type"].astype(str) + " | " + d["set_name"].astype(str)
    d["cell_size"] = d.groupby("rarity_set")["rarity_set"].transform("size")
    return d


def cell_size_summary(df: pd.DataFrame) -> pd.DataFrame:
    """How many rarity x set cells (and cards in them) have 1, 2, 3-4, 5+ cards."""
    sizes = add_rarity_set_cells(df).groupby("rarity_set").size()
    bins = pd.cut(sizes, [0, 1, 2, 4, np.inf], labels=["1 card", "2 cards", "3-4 cards", "5+ cards"])
    out = pd.DataFrame({"cells": sizes.groupby(bins, observed=False).size(),
                        "cards": sizes.groupby(bins, observed=False).sum()})
    out.loc["total"] = out.sum()
    return out


def fit_interacted(df: pd.DataFrame, label: str) -> FitResult:
    """Main model with rarity x set fixed effects instead of additive ones.

    Cells with a single card are dropped first: such a card is fit exactly
    by its own dummy, so it carries no information about the gem-rate slope
    (the estimate is identical with or without it), and its leverage of 1
    makes HC3 undefined. Cells of 2+ cards identify the slope from gem-rate
    differences between cards that share BOTH set and rarity.
    """
    d = add_rarity_set_cells(df)
    singletons = int((d["cell_size"] == 1).sum())
    kept = d[d["cell_size"] >= 2]
    n_cells = kept["rarity_set"].nunique()
    return fit_model(kept, INTERACTED_FORMULA, label, min_category_count=1,
                     note=f"{n_cells} rarity x set cells; {singletons} singleton-cell cards dropped "
                          f"(no information on the slope)")
