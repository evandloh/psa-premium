"""Q1: what explains the size of the PSA 10 / PSA 9 premium?

Three OLS models, all with HC3 heteroskedasticity-robust standard errors:

  simple : log_premium ~ log_gem_rate
  main   : log_premium ~ log_gem_rate + log_psa9_price + C(rarity_type) + C(set_name)
  age    : log_premium ~ log_gem_rate + log_psa9_price + card_age_months + C(rarity_type)

Why two "full" models instead of one: card_age_months comes from the set's
release date, so every card in a set has the same age. Age is then an exact
linear combination of the set dummies and the two cannot be separated. The
main model uses set fixed effects (soaks up EVERYTHING set-level: age, hype,
print run, pull rates). The age model swaps set dummies for age to ask
specifically whether older sets carry different premiums.

Why HC3: plain OLS standard errors assume every card's error has the same
variance. Cheap, thinly traded cards are noisier than expensive ones, so
that assumption is likely false. HC3 standard errors stay valid without it,
and HC3 specifically behaves best of the "HC" family in small samples like
ours (it inflates the weight of high-leverage points).

Why log-log for gem rate: the coefficient on log_gem_rate is then an
ELASTICITY: a 1% higher gem rate goes with a beta% change in the premium
ratio. That's unit-free and easy to state in words.
"""

from __future__ import annotations

import logging
from typing import Any

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from statsmodels.regression.linear_model import RegressionResultsWrapper

log = logging.getLogger(__name__)

# Note: the column is `set_name`, never `set` - inside a formula, `set` would
# be read as Python's built-in set() function.
FORMULAS: dict[str, str] = {
    "simple": "log_premium ~ log_gem_rate",
    "main": "log_premium ~ log_gem_rate + log_psa9_price + C(rarity_type) + C(set_name)",
    "age": "log_premium ~ log_gem_rate + log_psa9_price + card_age_months + C(rarity_type)",
}


def collapse_rare_levels(df: pd.DataFrame, column: str, min_count: int) -> pd.DataFrame:
    """Merge categories with fewer than `min_count` cards into 'Other'.

    Why: a dummy for a category with a single card fits that card perfectly
    (leverage = 1). HC3 divides by (1 - leverage), so it would blow up, and
    the dummy's estimate would be meaningless anyway.
    """
    df = df.copy()
    counts = df[column].astype(str).value_counts()
    rare = counts[counts < min_count].index
    if len(rare):
        log.info("merging rare %s levels into 'Other': %s", column, list(rare))
    df[column] = df[column].astype(str).where(~df[column].astype(str).isin(rare), "Other")
    return df


def prepare(df: pd.DataFrame, min_category_count: int) -> pd.DataFrame:
    """Apply rare-level collapsing to both categorical columns."""
    df = collapse_rare_levels(df, "rarity_type", min_category_count)
    return collapse_rare_levels(df, "set_name", min_category_count)


def fit(df: pd.DataFrame, formula: str) -> RegressionResultsWrapper:
    """OLS with HC3 robust standard errors; warns if any point has leverage ~1."""
    res = smf.ols(formula, data=df).fit(cov_type="HC3")
    max_lev = float(np.max(res.get_influence().hat_matrix_diag))
    if max_lev > 0.99:
        log.warning("a card has leverage %.3f: HC3 SEs are unreliable (category with 1 card?)", max_lev)
    return res


def fit_all(df: pd.DataFrame, min_category_count: int = 3) -> dict[str, RegressionResultsWrapper]:
    """Fit simple, main and age models on the same prepared data."""
    data = prepare(df, min_category_count)
    return {name: fit(data, f) for name, f in FORMULAS.items()}


def coef_table(results: dict[str, RegressionResultsWrapper], alpha: float = 0.05) -> pd.DataFrame:
    """Tidy table: one row per (model, term) with coef, robust SE, CI, p-value."""
    frames = []
    for name, res in results.items():
        ci = res.conf_int(alpha)
        frames.append(pd.DataFrame({
            "model": name, "term": res.params.index, "coef": res.params.values,
            "se_hc3": res.bse.values, "ci_low": ci[0].values, "ci_high": ci[1].values,
            "p_value": res.pvalues.values,
        }))
    return pd.concat(frames, ignore_index=True)


def comparison_table(results: dict[str, RegressionResultsWrapper]) -> pd.DataFrame:
    """Side-by-side summary: key coefficients as 'coef (se)', plus fit stats."""
    keys = ["log_gem_rate", "log_psa9_price", "card_age_months"]
    out: dict[str, dict[str, Any]] = {}
    for name, res in results.items():
        col: dict[str, Any] = {}
        for k in keys:
            col[k] = f"{res.params[k]:.3f} ({res.bse[k]:.3f})" if k in res.params else ""
        col["R2"] = round(res.rsquared, 3)
        col["adj R2"] = round(res.rsquared_adj, 3)
        col["N"] = int(res.nobs)
        out[name] = col
    return pd.DataFrame(out)


def interpret_gem_elasticity(res: RegressionResultsWrapper, pct_change: float = 10.0) -> str:
    """Plain-English reading of the log_gem_rate coefficient.

    In a log-log model, multiplying gem rate by (1 + x) multiplies the
    premium ratio by (1 + x) ** beta. We report the effect of a gem rate
    that is `pct_change`% LOWER, because the hypothesis is about scarcity.
    """
    b = res.params["log_gem_rate"]
    lo, hi = res.conf_int().loc["log_gem_rate"]
    factor = 1 - pct_change / 100

    def effect(beta: float) -> float:
        return (factor ** beta - 1) * 100

    e, e_lo, e_hi = effect(b), effect(hi), effect(lo)   # beta's CI ends map in reverse order
    direction = "higher" if e > 0 else "lower"
    return (f"Elasticity of the PSA 10/9 premium with respect to gem rate: {b:.3f} "
            f"(95% CI {lo:.3f} to {hi:.3f}, p = {res.pvalues['log_gem_rate']:.3g}). "
            f"Holding the other variables fixed, a card whose gem rate is {pct_change:.0f}% lower "
            f"is associated with a premium ratio about {abs(e):.1f}% {direction} "
            f"(95% CI {min(e_lo, e_hi):+.1f}% to {max(e_lo, e_hi):+.1f}%). "
            f"This is an association across cards, not a causal effect.")


def top_residuals(res: RegressionResultsWrapper, df: pd.DataFrame, n: int = 10) -> pd.DataFrame:
    """The n cards the model fits worst ('mispriced-looking' cards).

    A positive residual means the card's actual premium is HIGHER than the
    model predicts from its gem rate, price, rarity and set. These are
    candidates for discussion, not trading signals: a big residual can also
    mean bad data (few sales, a stale median).
    """
    data = df.loc[res.resid.index].copy()
    data["fitted_log_premium"] = res.fittedvalues
    data["residual"] = res.resid
    data["actual_ratio"] = np.exp(data["log_premium"])
    data["predicted_ratio"] = np.exp(data["fitted_log_premium"])
    cols = ["pokeinvest_id", "name", "set_name", "rarity_type", "gem_rate", "psa9_price",
            "psa10_price", "actual_ratio", "predicted_ratio", "residual"]
    order = data["residual"].abs().sort_values(ascending=False).index
    return data.loc[order, cols].head(n).reset_index(drop=True)


def leave_one_set_out(df: pd.DataFrame, formula: str = FORMULAS["main"],
                      term: str = "log_gem_rate", min_category_count: int = 3) -> pd.DataFrame:
    """Refit the model once per set, each time leaving that set out.

    Why: with only a handful of sets, one unusual set (say, a hyped one like
    Prismatic Evolutions) could drive the whole result. If the coefficient
    barely moves when any single set is removed, the finding is not hostage
    to one set.
    """
    rows = []
    full = fit(prepare(df, min_category_count), formula)
    rows.append(("(none - full sample)", full.params[term], *full.conf_int().loc[term], int(full.nobs)))
    for s in sorted(df["set_name"].astype(str).unique()):
        sub = df[df["set_name"].astype(str) != s]
        sub = prepare(sub, min_category_count)
        res = fit(sub, formula)
        rows.append((s, res.params[term], *res.conf_int().loc[term], int(res.nobs)))
    return pd.DataFrame(rows, columns=["set_dropped", "coef", "ci_low", "ci_high", "N"])
