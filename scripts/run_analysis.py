"""Run the full Q1 analysis from data/cards.db and save tables + figures.

Usage:
    python scripts/run_analysis.py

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

import logging

import pandas as pd

from psa_premium import analysis, db, plots
from psa_premium.config import find_project_root, load_settings, setup_logging
from psa_premium.features import features_from_db

log = logging.getLogger("run_analysis")


def main() -> None:
    setup_logging()
    root = find_project_root()
    settings = load_settings(root)
    reports, figs = root / "reports", root / "reports" / "figures"
    reports.mkdir(exist_ok=True)

    conn = db.connect(root / "data" / "cards.db")
    df, dropped = features_from_db(conn, settings)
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
