"""v1 analysis (45 cards, 5 sets): the original Q1 results, pinned so they stay reproducible.

Usage:
    python scripts/run_analysis.py               # rewrites reports/ (v1)
    python scripts/run_analysis.py --out DIR     # write somewhere else (e.g. to compare)

Pinned to the v1 universe and date: only the 47 cards in data/universe.csv,
and only snapshots and sales dated on or before 2026-11-29. data/cards.db now
also holds the Phase 1 collection (5,440 cards) and may get newer snapshots;
neither can change these results. The all-sets analysis is scripts/run_phase2.py.

Writes:
    reports/features.csv            modelling table (one row per card)
    reports/dropped_cards.csv       cards excluded, with the reason
    reports/coefficients.csv        tidy coefficients for all models
    reports/model_comparison.csv    side-by-side key coefficients, R^2, N
    reports/top_residuals.csv       the 10 worst-fit ("mispriced-looking") cards
    reports/leave_one_set_out.csv   gem-rate coefficient dropping each set
    reports/figures/*.png           charts (each with PokeInvest attribution)

Uses only the local database: zero API calls.
Prices by PokeInvest (https://www.pokeinvest.io).
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

import pandas as pd

from psa_premium import analysis, db, plots
from psa_premium.config import find_project_root, load_settings, setup_logging
from psa_premium.features import features_from_db
from psa_premium.universe import read_universe

log = logging.getLogger("run_analysis")

# v1 = the snapshot the original README results describe.
V1_AS_OF = "2026-11-29"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, default=None, help="output folder (default: reports/)")
    args = parser.parse_args()

    setup_logging()
    root = find_project_root()
    settings = load_settings(root)
    reports = args.out or root / "reports"
    figs = reports / "figures"
    reports.mkdir(parents=True, exist_ok=True)

    v1_ids = [r["pokeinvest_id"] for r in read_universe(root / "data" / "universe.csv")]
    log.info("v1: pinned to %d cards from data/universe.csv, snapshots <= %s", len(v1_ids), V1_AS_OF)
    conn = db.connect(root / "data" / "cards.db")
    df, dropped = features_from_db(conn, settings, card_ids=v1_ids, max_snapshot=V1_AS_OF)
    conn.close()
    df.to_csv(reports / "features.csv", index=False)
    dropped.to_csv(reports / "dropped_cards.csv", index=False)
    if len(df) < 10:
        log.error("only %d usable cards; too few for a regression. Fetch more data first.", len(df))
        return

    min_count = settings["analysis"]["min_category_count"]
    results = analysis.fit_all(df, min_count)
    coefs = analysis.coef_table(results)
    comparison = analysis.comparison_table(results)
    data = analysis.prepare(df, min_count)
    top = analysis.top_residuals(results["main"], data)
    loso = analysis.leave_one_set_out(df, min_category_count=min_count)

    coefs.to_csv(reports / "coefficients.csv", index=False)
    comparison.to_csv(reports / "model_comparison.csv")
    top.to_csv(reports / "top_residuals.csv", index=False)
    loso.to_csv(reports / "leave_one_set_out.csv", index=False)

    with pd.option_context("display.width", 140, "display.max_columns", 20):
        print("\n=== Model comparison: coef (HC3 SE) ===")
        print(comparison)
        print("\n" + analysis.interpret_gem_elasticity(results["main"]))
        print("\n=== Leave-one-set-out (main model, log_gem_rate) ===")
        print(loso.round(3).to_string(index=False))
        print("\n=== Top 10 residuals (main model) ===")
        print(top.round(3).to_string(index=False))

    paths = [
        plots.premium_histogram(df, figs),
        plots.gem_rate_scatter(df, results["simple"], figs),
        plots.premium_by_rarity(df, figs),
        plots.coefficient_plot(coefs, figs, "main"),
        plots.coefficient_plot(coefs, figs, "age"),
        plots.residual_plots(results["main"], figs, "main"),
        plots.loso_plot(loso, figs),
    ]
    log.info("saved %d figures to %s", len(paths), figs)


if __name__ == "__main__":
    main()
