"""Phase 2: the premium regression on every collected set. Zero API calls.

Usage:
    python scripts/run_phase2.py

Reads data/cards.db (Phase 1 collection) and reports/collection_plan.csv.
Writes only under reports/phase2/, so the original 45-card results in
reports/ stay untouched:
    dropout_by_set.csv          cards dropped at each filter step, by set
    sample.csv                  the modelling table (one row per usable card)
    robustness.csv              every specification side by side
    rarity_set_cells.csv        how many rarity x set cells have 1, 2, 3-4, 5+ cards
    leave_one_set_out.csv       main-model coefficient with each set left out
    main_model_coefficients.csv all terms of the main model (set-clustered SEs)
    figures/*.png
Prices by PokeInvest (https://www.pokeinvest.io).
"""

from __future__ import annotations

import logging

import pandas as pd

from psa_premium import db, plots
from psa_premium.config import find_project_root, load_settings, setup_logging
from psa_premium.scale import (MAIN_FORMULA, TERM, FitResult, FilterRules, add_features,
                               apply_filters, dropout_report, fit_model, interpret,
                               leave_one_set_out, load_cards, results_table, cell_size_summary,
                               fit_interacted)

log = logging.getLogger("run_phase2")

STRICT = FilterRules(min_sales=5, max_window_days=180)
LOOSE = FilterRules(min_sales=3, max_window_days=365)


def original_45_card_row(root) -> FitResult | None:
    """The committed 45-card main-model result, read from reports/ (not refit)."""
    path = root / "reports" / "coefficients.csv"
    if not path.exists():
        return None
    c = pd.read_csv(path)
    r = c[(c["model"] == "main") & (c["term"] == "log_gem_rate")].iloc[0]
    n = pd.read_csv(root / "reports" / "model_comparison.csv", index_col=0).loc["N", "main"]
    return FitResult(label="Original 45 cards / 5 sets (2026-11-29, log-log + ln PSA 9 price)",
                     term="log_gem_rate", coef=r["coef"], se_cluster=float("nan"),
                     ci_low=r["ci_low"], ci_high=r["ci_high"], p_cluster=float("nan"),
                     se_hc3=r["se_hc3"], p_hc3=r["p_value"], n_cards=int(float(n)), n_sets=5,
                     r2=float("nan"), note="from reports/coefficients.csv; HC3 only; elasticity")


def main() -> None:
    setup_logging()
    root = find_project_root()
    settings = load_settings(root)
    min_count = settings["analysis"]["min_category_count"]
    out = root / "reports" / "phase2"
    figs = out / "figures"
    out.mkdir(parents=True, exist_ok=True)

    conn = db.connect(root / "data" / "cards.db")
    cards = load_cards(conn)
    conn.close()
    collection_date = pd.Timestamp(cards["snapshot_date"].max())
    plan_path = root / "reports" / "collection_plan.csv"
    sets_meta = pd.read_csv(plan_path) if plan_path.exists() else None
    log.info("%d collected cards, collection date %s", len(cards), collection_date.date())

    # 1. Filters, with dropouts by set.
    kept, table = apply_filters(cards, STRICT)
    dropout = dropout_report(table, sets_meta)
    dropout.to_csv(out / "dropout_by_set.csv", index_label="set_name")
    df = add_features(kept, collection_date)
    df.to_csv(out / "sample.csv", index=False)
    loose_kept, _ = apply_filters(cards, LOOSE)
    loose = add_features(loose_kept, collection_date)

    # 2. Main model.
    main_fit = fit_model(df, MAIN_FORMULA, "MAIN: ln premium ~ gem rate (pp) + rarity FE + set FE",
                         min_category_count=min_count)
    coefs = pd.DataFrame({"coef": main_fit.res.params, "se_cluster": main_fit.res.bse,
                          "p_cluster": main_fit.res.pvalues})
    coefs.to_csv(out / "main_model_coefficients.csv", index_label="term")

    # 3. Robustness.
    loso = leave_one_set_out(df, min_category_count=min_count)
    loso.to_csv(out / "leave_one_set_out.csv", index=False)
    sig = (loso["p_cluster"] < 0.05).sum()
    same_sign = (loso["coef"] * main_fit.coef > 0).sum()
    lo_row, hi_row = loso.loc[loso["coef"].idxmin()], loso.loc[loso["coef"].idxmax()]
    loso_row = FitResult(
        label=f"Leave-one-set-out ({len(loso)} folds): range of coefficients",
        term=TERM, coef=float("nan"), se_cluster=float("nan"), ci_low=lo_row["coef"],
        ci_high=hi_row["coef"], p_cluster=float("nan"), se_hc3=float("nan"), p_hc3=float("nan"),
        n_cards=int(loso["N"].min()), n_sets=int(loso["sets"].min()), r2=float("nan"),
        note=(f"min {lo_row['coef']:+.4f} (drop {lo_row['set_dropped']}), max {hi_row['coef']:+.4f} "
              f"(drop {hi_row['set_dropped']}); same sign as main in {same_sign}/{len(loso)}; "
              f"p<0.05 in {sig}/{len(loso)}"))

    recent_sets = sorted(df.loc[df["recent_set"], "set_name"].unique())
    rows = [
        main_fit,
        fit_model(df[~df["recent_set"]], MAIN_FORMULA,
                  "Without sets released < 6 months before collection", min_category_count=min_count,
                  note="dropped: " + ", ".join(recent_sets)),
        fit_model(df[~df["is_subset"]], MAIN_FORMULA,
                  "Without subset cards (Shiny Vault, Trainer/Galarian Gallery)",
                  min_category_count=min_count, note=f"{int(df['is_subset'].sum())} subset cards dropped"),
        fit_model(loose, MAIN_FORMULA, "Looser filters (>= 3 sales, windows <= 365 days)",
                  min_category_count=min_count),
        fit_model(df, MAIN_FORMULA.replace("gem_rate_pp", "gem_rate_pp + log_psa9_price"),
                  "Main + ln(PSA 9 price) control", min_category_count=min_count,
                  note="caution: ln(PSA 9) is also in the outcome ln(P10/P9); mechanically related"),
        fit_interacted(df, "Rarity x set (interacted) fixed effects"),
        fit_model(df, "log_premium ~ gem_rate_pp", "No fixed effects (gem rate only)",
                  min_category_count=min_count, note="pooled across sets and rarities"),
        fit_model(df, "log_premium ~ gem_rate_pp + C(rarity_type)",
                  "Rarity FE only (no set FE)", min_category_count=min_count),
        loso_row,
        fit_model(df, "log_premium ~ log_gem_rate + log_psa9_price + C(rarity_type) + C(set_fe)",
                  "Original spec (log-log + ln PSA 9 price) on Phase 2 sample", term="log_gem_rate",
                  min_category_count=min_count,
                  note="elasticity; comparable to the next row; ln(PSA 9) on both sides (caution)"),
    ]
    orig = original_45_card_row(root)
    if orig:
        rows.append(orig)
    cells = cell_size_summary(df)
    cells.to_csv(out / "rarity_set_cells.csv", index_label="cell_size")
    robust = results_table(rows)
    robust.to_csv(out / "robustness.csv", index=False)

    # 4. Charts.
    paths = [
        plots.era_scatter(df, figs, slope=main_fit.coef),
        plots.loso_plot_all(loso, main_fit.coef, (main_fit.ci_low, main_fit.ci_high), figs),
        plots.premium_histogram_all(df, figs),
    ]

    with pd.option_context("display.width", 200, "display.max_columns", 30, "display.max_rows", 100):
        print("\n=== Dropout by set ===")
        print(dropout.to_string())
        print("\n=== Main model ===")
        print(f"gem_rate_pp: coef {main_fit.coef:+.5f}, set-clustered SE {main_fit.se_cluster:.5f} "
              f"(p={main_fit.p_cluster:.3g}), HC3 SE {main_fit.se_hc3:.5f} (p={main_fit.p_hc3:.3g}), "
              f"N={main_fit.n_cards}, sets={main_fit.n_sets}, R2={main_fit.r2:.3f}")
        print(interpret(main_fit))
        print("\n=== Rarity x set cells (main sample) ===")
        print(cells.to_string())
        print("\n=== Robustness ===")
        print(robust.drop(columns=["term"]).round(5).to_string(index=False))
    log.info("wrote tables to %s and %d figures to %s", out.relative_to(root), len(paths),
             figs.relative_to(root))


if __name__ == "__main__":
    main()
