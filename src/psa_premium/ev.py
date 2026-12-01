"""Q2: is it worth grading this raw card? An expected-value calculator.

Model
-----
Send one raw copy to PSA. It comes back as grade g with probability P(g).
If you then sell the slab:

    profit(g) = price(g) * (1 - selling_fee_pct) - raw_price - grading_fee - shipping
    EV        = sum_g P(g) * profit(g)

which equals the textbook form
    sum_g P(g) * price(g) * (1 - fee) - raw_price - grading_fee - shipping
because the P(g) sum to 1.

Where P(g) comes from, and its BIAS
-----------------------------------
P(g) is estimated from the card's PSA population report: the share of all
graded copies that received each grade. That overstates the gem rate for a
random raw copy, because the pop report is a SELECTED sample. People
inspect cards first and only pay to grade the ones that look clean;
off-center, scratched or whitened copies are never submitted. Your raw copy,
bought unseen or pulled from a pack, is closer to a random draw than to
the curated submissions. So by default P(10) is multiplied by a haircut
(config: gem_rate_haircut, default 0.8) and the removed probability is spread
over grades 1-9 in proportion to their population shares. 0.8 is a judgment
call, not an estimate; the sensitivity chart shows how much it matters.

Outputs
-------
  expected profit, probability of losing money (P of grades whose profit < 0),
  break-even raw price (the most you can pay with EV >= 0),
  break-even gem rate (the P(10) at which EV = 0),
  sensitivity of EV to the gem rate (+/-50%), and an "optimistic copy" scenario.

Usage:  python -m psa_premium.ev --id pi_54062 --raw 40
"""

from __future__ import annotations

import argparse
import logging
import sqlite3
from dataclasses import dataclass
from datetime import date
from typing import Any

import numpy as np
import pandas as pd

from . import ATTRIBUTION_TEXT, ATTRIBUTION_URL, db
from .config import find_project_root, load_costs, load_settings, setup_logging
from .features import clean_sales

log = logging.getLogger(__name__)

GRADES = list(range(10, 0, -1))   # 10, 9, ..., 1 (display order)


class PartialPopulationError(ValueError):
    """Population counts are incomplete, so grade probabilities can't be estimated.

    Rows written from /api/prices (collect_sets.py in 'prices' mode) carry only
    the PSA 10 count and the total; PSA 1-9 are NULL. Treating NULL as 0 would
    put every graded copy at PSA 10 and inflate the EV, so we refuse instead.
    """


def _is_missing(value: Any) -> bool:
    """True for None/NaN: a count we don't know (as opposed to a known 0)."""
    return value is None or (isinstance(value, float) and np.isnan(value)) or bool(pd.isna(value))


def missing_grades(pop_row: dict[int, Any]) -> list[int]:
    """Grades 1-10 whose count is NULL in a stored population row."""
    return [g for g in range(1, 11) if _is_missing(pop_row.get(g))]


def is_partial_population(pop_row: dict[int, Any]) -> bool:
    """True for a row with no PSA 1-9 breakdown at all (written from /api/prices).

    Why "all of 1-9" and not "any": the /api/population schema allows null for
    a single grade, and such a row still holds the real distribution. (In the
    47 cached responses, empty grades came back as 0, never null.)
    """
    return all(_is_missing(pop_row.get(g)) for g in range(1, 10))


# --- probabilities ----------------------------------------------------------------
def grade_probabilities(pop_counts: dict[int, int]) -> dict[int, float]:
    """Population counts -> P(grade). Grades left out of the dict count as 0.

    Left out is fine (manual `--pop "10=500,9=1200"` lists only grades that
    exist). A grade present with value None/NaN is NOT: that is an unknown
    count from a partial row, and raises PartialPopulationError.

    We divide by the sum of the PSA 1-10 counts rather than the API's
    `total`, so the probabilities are guaranteed to add up to exactly 1.
    """
    unknown = sorted(g for g, v in pop_counts.items() if _is_missing(v))
    if unknown:
        raise PartialPopulationError(
            f"PSA population counts unknown for grade(s) {unknown}; refusing to treat them as 0. "
            "Fetch the full population (collect_sets.py --mode prices+population --cards ...) "
            "or pass --pop.")
    counts = {g: max(0, int(pop_counts.get(g) or 0)) for g in GRADES}
    total = sum(counts.values())
    if total == 0:
        raise ValueError("Population counts are all zero; can't estimate grade probabilities.")
    return {g: c / total for g, c in counts.items()}


def scale_gem_rate(probs: dict[int, float], multiplier: float) -> dict[int, float]:
    """Multiply P(10) by `multiplier`; rescale grades 1-9 so the total stays 1.

    Grades 1-9 keep their RELATIVE proportions. If P(10) would exceed 1 it is
    capped at 1. Used for the population-bias haircut (multiplier < 1), the
    "my copy is above average" adjustment (multiplier > 1), and sensitivity.
    """
    p10 = probs[10]
    new_p10 = min(1.0, max(0.0, p10 * multiplier))
    rest = 1.0 - p10
    out = {}
    for g, p in probs.items():
        if g == 10:
            out[g] = new_p10
        else:
            # If nothing was below 10 before, there is no shape to rescale; put the mass on 9.
            out[g] = p * (1 - new_p10) / rest if rest > 0 else (1 - new_p10 if g == 9 else 0.0)
    return out


# --- prices -----------------------------------------------------------------------
@dataclass
class GradePrice:
    """Sale price assumed for one grade, and where it came from."""
    price: float
    n_sales: int
    source: str          # 'sales', 'api_median', 'manual', or 'FALLBACK: ...'


def resolve_prices(observed: dict[int, tuple[float, int]], raw_market_price: float,
                   costs: dict[str, Any]) -> dict[int, GradePrice]:
    """Pick a price for every grade, applying the fallback rule where data is thin.

    `observed` maps grade -> (median price, number of sales). A grade counts
    as priced if it has at least `min_sales_for_price` sales. Unpriced grades
    at or below `fallback_max_grade` are assumed to sell for
    raw_market_price * low_grade_price_factor (a low-grade slab of a modern
    card usually trades near raw) and are FLAGGED. PSA 9 and 10 have no
    fallback: they drive the answer, so guessing them would be misleading.
    """
    min_n = int(costs["min_sales_for_price"])
    out: dict[int, GradePrice] = {}
    for g in GRADES:
        price, n = observed.get(g, (np.nan, 0))
        if price is not None and not np.isnan(price) and n >= min_n:
            out[g] = GradePrice(float(price), int(n), "observed")
        elif g <= int(costs["fallback_max_grade"]):
            out[g] = GradePrice(raw_market_price * float(costs["low_grade_price_factor"]), int(n),
                                f"FALLBACK: raw x {costs['low_grade_price_factor']}")
        else:
            raise ValueError(f"PSA {g} has only {n} sale(s) (< {min_n}); can't value this card. "
                             f"Enter prices manually with --prices.")
    return out


# --- the EV calculation ----------------------------------------------------------
@dataclass
class EVResult:
    """Everything the calculator reports for one scenario."""
    table: pd.DataFrame          # per-grade P, price, net proceeds, profit, source
    expected_profit: float
    expected_net_proceeds: float
    prob_loss: float
    breakeven_raw_price: float
    breakeven_gem_rate: float | None
    ev_if_no_tens: float         # EV(q=0); its sign explains a missing break-even gem rate


def expected_value(probs: dict[int, float], prices: dict[int, GradePrice], raw_price: float,
                   costs: dict[str, Any]) -> EVResult:
    """Compute EV and break-evens for one set of grade probabilities."""
    fee = float(costs["selling_fee_pct"])
    fixed = float(costs["grading_fee_usd"]) + float(costs["shipping_insurance_usd"])
    rows = []
    for g in GRADES:
        net = prices[g].price * (1 - fee)              # what you keep after selling fees
        rows.append({"grade": g, "p": probs[g], "price": prices[g].price, "net_proceeds": net,
                     "profit": net - raw_price - fixed, "source": prices[g].source})
    t = pd.DataFrame(rows)

    exp_net = float((t["p"] * t["net_proceeds"]).sum())
    exp_profit = float((t["p"] * t["profit"]).sum())
    prob_loss = float(t.loc[t["profit"] < 0, "p"].sum())

    # Break-even raw price: EV = exp_net - raw - fixed = 0  =>  raw = exp_net - fixed.
    breakeven_raw = exp_net - fixed

    # Break-even gem rate. With grades 1-9 kept in proportion (scale_gem_rate),
    # EV is a straight line in q = P(10):
    #     EV(q) = q * profit_10 + (1 - q) * avg_profit_below_10
    # Setting EV(q) = 0 gives q* = -avg_below / (profit_10 - avg_below).
    p10 = probs[10]
    profit_10 = float(t.loc[t["grade"] == 10, "profit"].iloc[0])
    below = t[t["grade"] < 10]
    avg_below = float((below["p"] * below["profit"]).sum() / (1 - p10)) if p10 < 1 else 0.0
    if profit_10 == avg_below:
        q_star = None
    else:
        q = -avg_below / (profit_10 - avg_below)
        q_star = q if 0 <= q <= 1 else None   # None: profitable (or not) at every gem rate
    return EVResult(t, exp_profit, exp_net, prob_loss, breakeven_raw, q_star, avg_below)


def sensitivity(base_probs: dict[int, float], prices: dict[int, GradePrice], raw_price: float,
                costs: dict[str, Any], lo: float = 0.5, hi: float = 1.5, steps: int = 21) -> pd.DataFrame:
    """EV as P(10) is scaled from lo x to hi x the base estimate (default +/-50%)."""
    rows = []
    for m in np.linspace(lo, hi, steps):
        probs = scale_gem_rate(base_probs, m)
        r = expected_value(probs, prices, raw_price, costs)
        rows.append({"multiplier": m, "gem_rate": probs[10], "expected_profit": r.expected_profit,
                     "prob_loss": r.prob_loss})
    return pd.DataFrame(rows)


def scenarios(pop_probs: dict[int, float], prices: dict[int, GradePrice], raw_price: float,
              costs: dict[str, Any], condition_multiplier: float = 1.0) -> dict[str, EVResult]:
    """The three scenarios the CLI reports.

    pop report as-is : P(g) straight from the population (biased upward on 10s)
    base             : pop report * haircut * your condition adjustment  <- headline
    optimistic copy  : base * optimistic_gem_multiplier (you believe your copy is above average)
    """
    haircut = float(costs["gem_rate_haircut"])
    base = scale_gem_rate(pop_probs, haircut * condition_multiplier)
    opt = scale_gem_rate(base, float(costs["optimistic_gem_multiplier"]))
    return {
        "pop report as-is": expected_value(pop_probs, prices, raw_price, costs),
        "base (haircut)": expected_value(base, prices, raw_price, costs),
        "optimistic copy": expected_value(opt, prices, raw_price, costs),
    }


# --- loading a card's inputs from the database -------------------------------------
@dataclass
class CardInputs:
    name: str
    pop_counts: dict[int, int]
    observed_prices: dict[int, tuple[float, int]]
    raw_market_price: float | None


def load_card_inputs(conn: sqlite3.Connection, card_id: str, settings: dict[str, Any]) -> CardInputs:
    """Population + per-grade prices for one card from data/cards.db.

    PSA 9/10 prices: median of cleaned individual sales (same cleaning as the
    regression), else the /api/prices median. Grades 1-8: /api/prices medians.
    """
    cards = db.read_table(conn, "SELECT * FROM cards WHERE pokeinvest_id = ?", (card_id,))
    if cards.empty:
        raise ValueError(f"{card_id} is not in the database. Add it to the universe and run scripts/fetch.py.")
    pops = db.read_table(conn, "SELECT * FROM population_snapshots WHERE pokeinvest_id = ? "
                               "ORDER BY snapshot_date DESC", (card_id,))
    if pops.empty:
        raise ValueError(f"No population data for {card_id}; run scripts/fetch.py.")
    # Newest COMPLETE row. Partial rows (from /api/prices) only have PSA 10 + total.
    complete = [r for _, r in pops.iterrows()
                if not is_partial_population({g: r[f"psa_{g}"] for g in range(1, 11)})]
    if complete:
        pop = complete[0].to_frame().T
        if pop["snapshot_date"].iloc[0] != pops["snapshot_date"].iloc[0]:
            log.warning("%s: newest population row (%s) is partial; using the full row from %s",
                        card_id, pops["snapshot_date"].iloc[0], pop["snapshot_date"].iloc[0])
        raw_counts = {g: pop[f"psa_{g}"].iloc[0] for g in range(1, 11)}
        stray = missing_grades(raw_counts)
        if stray:
            known = sum(int(v) for v in raw_counts.values() if not _is_missing(v))
            log.warning("%s: API gave null for PSA %s in a full population row; treated as 0 "
                        "(known grades sum to %d, API total %s).", card_id, stray, known,
                        pop["total"].iloc[0])
        pop_counts = {g: 0 if _is_missing(v) else int(v) for g, v in raw_counts.items()}
    else:
        # Keep the NULLs: grade_probabilities refuses them, unless --pop replaces them.
        pop = pops.head(1)
        pop_counts = {g: pop[f"psa_{g}"].iloc[0] for g in range(1, 11)}
        log.warning("%s has only partial population data (PSA 10 + total, no PSA 1-9 breakdown).",
                    card_id)

    snap = db.read_table(conn, "SELECT * FROM price_snapshots WHERE pokeinvest_id = ? AND snapshot_date = "
                               "(SELECT MAX(snapshot_date) FROM price_snapshots WHERE pokeinvest_id = ?)",
                         (card_id, card_id))
    observed: dict[int, tuple[float, int]] = {}
    for r in snap[snap["grader"] == "PSA"].itertuples():
        try:
            g = int(float(r.grade))
        except ValueError:
            continue
        if 1 <= g <= 10 and float(r.grade) == g:          # skip half grades like 8.5
            observed[g] = (r.median_usd, int(r.sales or 0))

    as_of = date.fromisoformat(pop["snapshot_date"].iloc[0])
    sales = db.read_table(conn, "SELECT * FROM sales WHERE pokeinvest_id = ? AND grader = 'PSA' "
                                "AND grade IN ('9', '10')", (card_id,))
    if len(sales):
        clean, _ = clean_sales(sales, settings, as_of)
        for g in (9, 10):
            s = clean.loc[clean["grade"] == str(g), "price_usd"]
            if len(s) >= settings["features"]["min_sales_per_grade"]:
                observed[g] = (float(s.median()), len(s))

    raw = snap.loc[snap["grader"] == "RAW", "median_usd"]
    return CardInputs(cards["name"].iloc[0], pop_counts, observed,
                      float(raw.iloc[0]) if len(raw) and pd.notna(raw.iloc[0]) else None)


# --- CLI ------------------------------------------------------------------------------
def _parse_pairs(text: str) -> dict[int, float]:
    """'10=300,9=120' -> {10: 300.0, 9: 120.0}"""
    out = {}
    for part in text.split(","):
        g, v = part.split("=")
        out[int(g.strip())] = float(v)
    return out


def format_report(label: str, raw_price: float, results: dict[str, EVResult], costs: dict[str, Any]) -> str:
    """The text table the CLI prints."""
    base = results["base (haircut)"]
    lines = [f"\nGrading EV: {label}   (raw purchase price ${raw_price:,.2f})",
             f"Costs: grading ${costs['grading_fee_usd']}, shipping/ins ${costs['shipping_insurance_usd']}, "
             f"selling fee {float(costs['selling_fee_pct']):.1%}   [config/costs.yaml]",
             "",
             f"{'grade':>5} {'P(pop)':>8} {'P(base)':>8} {'price':>10} {'net':>10} {'profit':>10}  source",
             "-" * 72]
    pop_t = results["pop report as-is"].table.set_index("grade")
    for r in base.table.itertuples():
        lines.append(f"{'PSA ' + str(r.grade):>6}{pop_t.loc[r.grade, 'p']:>8.1%} {r.p:>8.1%} "
                     f"{r.price:>10,.2f} {r.net_proceeds:>10,.2f} {r.profit:>10,.2f}  {r.source}")
    lines += ["", f"{'scenario':<18} {'P(10)':>7} {'E[profit]':>11} {'P(loss)':>8} {'BE raw $':>10} {'BE gem rate':>12}",
              "-" * 72]
    for name, r in results.items():
        p10 = float(r.table.loc[r.table['grade'] == 10, 'p'].iloc[0])
        if r.breakeven_gem_rate is not None:
            be = f"{r.breakeven_gem_rate:.1%}"
        else:
            be = "always +" if r.ev_if_no_tens > 0 else "never +"
        lines.append(f"{name:<18} {p10:>7.1%} {r.expected_profit:>11,.2f} {r.prob_loss:>8.1%} "
                     f"{r.breakeven_raw_price:>10,.2f} {be:>12}")
    lines += ["",
              "BE raw $ = the most you could pay for the raw card and still break even on average.",
              "BE gem rate = the P(PSA 10) at which expected profit is zero. 'always +' = EV > 0 even",
              "  with zero chance of a 10; 'never +' = EV < 0 even if every copy got a 10.",
              "Population reports overstate a random raw copy's gem rate (people submit their best copies);",
              f"'base' haircuts P(10) by {costs['gem_rate_haircut']}. Treat FALLBACK prices as rough.",
              f"{ATTRIBUTION_TEXT} ({ATTRIBUTION_URL})"]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Expected value of grading a raw card with PSA.")
    parser.add_argument("--id", help="pokeinvest_id, e.g. pi_54062 (data must already be fetched)")
    parser.add_argument("--raw", type=float, required=True, help="what you pay for the raw card, USD")
    parser.add_argument("--prices", help="manual prices by grade, e.g. '10=300,9=120,8=70' (overrides DB)")
    parser.add_argument("--pop", help="manual PSA population counts, e.g. '10=500,9=1200,8=300,7=50'")
    parser.add_argument("--raw-market", type=float, help="raw market value for the low-grade fallback "
                                                        "(default: API ungraded median, else --raw)")
    parser.add_argument("--condition", type=float, default=1.0,
                        help="multiplier on P(10) for your copy's condition (1 = average, 1.3 = looks great)")
    parser.add_argument("--plot", action="store_true", help="save a sensitivity chart to reports/figures/")
    args = parser.parse_args(argv)

    setup_logging(logging.WARNING)
    root = find_project_root()
    settings, costs = load_settings(root), load_costs(root)

    label, pop_counts, observed, raw_market = "manual input", {}, {}, None
    if args.id:
        conn = db.connect(root / "data" / "cards.db")
        ci = load_card_inputs(conn, args.id, settings)
        conn.close()
        label, pop_counts, observed, raw_market = f"{ci.name} ({args.id})", ci.pop_counts, ci.observed_prices, ci.raw_market_price
    if args.pop:
        pop_counts = {g: int(v) for g, v in _parse_pairs(args.pop).items()}
    if args.prices:
        # Manual prices are trusted outright: give them enough "sales" to pass the threshold.
        for g, v in _parse_pairs(args.prices).items():
            observed[g] = (v, int(costs["min_sales_for_price"]))
    if not pop_counts:
        parser.error("need population data: use --id (after fetching) or --pop")

    raw_market = args.raw_market or raw_market or args.raw
    prices = resolve_prices(observed, raw_market, costs)
    try:
        pop_probs = grade_probabilities(pop_counts)
    except PartialPopulationError as exc:
        parser.error(f"{label}: {exc}")
    results = scenarios(pop_probs, prices, args.raw, costs, args.condition)
    print(format_report(label, args.raw, results, costs))

    if args.plot:
        from .plots import ev_sensitivity_plot
        base_probs = scale_gem_rate(pop_probs, float(costs["gem_rate_haircut"]) * args.condition)
        sens = sensitivity(base_probs, prices, args.raw, costs)
        path = ev_sensitivity_plot(sens, label, root / "reports" / "figures",
                                   name=f"ev_sensitivity_{args.id or 'manual'}")
        print(f"\nSensitivity chart: {path}")


if __name__ == "__main__":
    main()
