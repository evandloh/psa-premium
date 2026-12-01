"""Matplotlib charts for the report. Every saved figure carries the
required "Prices by PokeInvest" attribution in a small footer.

Style choices: thin marks, light grid, gray axis text, and a fixed color
order so a set keeps the same color in every chart. Sets also get distinct
marker shapes so the scatter still reads in grayscale or for colorblind
readers (color is never the only cue).
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Sequence

import matplotlib

matplotlib.use("Agg")   # draw to files, no window needed (works on servers and in tests)
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from statsmodels.graphics.gofplots import ProbPlot
from statsmodels.regression.linear_model import RegressionResultsWrapper

from . import ATTRIBUTION_TEXT, ATTRIBUTION_URL

# Fixed categorical order (validated colorblind-friendly palette).
PALETTE = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
MARKERS = ["o", "s", "^", "D", "v", "P", "X", "*"]
TEXT = "#191919"
MUTED = "#666666"
GRID = "#e6e6e6"

plt.rcParams.update({
    "figure.dpi": 110, "savefig.dpi": 150, "font.size": 10,
    "axes.edgecolor": MUTED, "axes.labelcolor": TEXT, "axes.titlesize": 12,
    "axes.titleweight": "bold", "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8,
    "xtick.color": MUTED, "ytick.color": MUTED, "legend.frameon": False,
})


def add_attribution(fig: plt.Figure) -> None:
    """Small footer text, required by PokeInvest's free tier on every chart.

    A static PNG can't hold a clickable link, so the URL is written out.
    """
    # Placed just BELOW the figure (y < 0); bbox_inches="tight" grows the
    # canvas to include it, so it can never collide with axis labels.
    fig.text(0.99, -0.01, f"{ATTRIBUTION_TEXT} · {ATTRIBUTION_URL}",
             ha="right", va="top", fontsize=7, color=MUTED)


def save(fig: plt.Figure, out_dir: Path, name: str) -> Path:
    """Add attribution, save as PNG, close the figure, return the path."""
    add_attribution(fig)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"{name}.png"
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    return path


def _color_map(levels: Sequence[str]) -> dict[str, tuple[str, str]]:
    """Level -> (color, marker), in sorted order so colors are stable across charts."""
    return {lvl: (PALETTE[i % len(PALETTE)], MARKERS[i % len(MARKERS)])
            for i, lvl in enumerate(sorted(map(str, levels)))}


def premium_histogram(df: pd.DataFrame, out_dir: Path) -> Path:
    """Distribution of the PSA 10 / PSA 9 price ratio across cards."""
    fig, ax = plt.subplots(figsize=(7, 4.2))
    ax.hist(df["premium_ratio"], bins=min(25, max(8, len(df) // 3)),
            color=PALETTE[0], edgecolor="white", linewidth=1.5)
    med = df["premium_ratio"].median()
    ax.axvline(med, color=TEXT, linewidth=1.2, linestyle="--")
    ax.annotate(f"median {med:.2f}x", (med, ax.get_ylim()[1] * 0.95), xytext=(5, 0),
                textcoords="offset points", color=TEXT, fontsize=9, va="top")
    ax.set(title="How big is the PSA 10 premium?", xlabel="PSA 10 price / PSA 9 price",
           ylabel="Number of cards")
    return save(fig, out_dir, "premium_ratio_hist")


def gem_rate_scatter(df: pd.DataFrame, simple_res: RegressionResultsWrapper, out_dir: Path) -> Path:
    """log premium vs log gem rate, one color+marker per set, with the simple-model fit line."""
    fig, ax = plt.subplots(figsize=(7.5, 5))
    cmap = _color_map(df["set_name"].unique())
    for s, (color, marker) in cmap.items():
        sub = df[df["set_name"].astype(str) == s]
        ax.scatter(sub["log_gem_rate"], sub["log_premium"], s=40, color=color, marker=marker,
                   edgecolor="white", linewidth=1, label=s, zorder=3)
    x = np.linspace(df["log_gem_rate"].min(), df["log_gem_rate"].max(), 100)
    b0, b1 = simple_res.params["Intercept"], simple_res.params["log_gem_rate"]
    ax.plot(x, b0 + b1 * x, color=TEXT, linewidth=2, zorder=2,
            label=f"OLS fit: slope {b1:.2f}")
    ax.set(title="Scarcer 10s, bigger premium?",
           xlabel="ln(gem rate)   [gem rate = PSA 10 count / total graded]",
           ylabel="ln(PSA 10 price / PSA 9 price)")
    ax.legend(loc="best", fontsize=8)
    return save(fig, out_dir, "log_premium_vs_log_gem_rate")


def premium_by_rarity(df: pd.DataFrame, out_dir: Path) -> Path:
    """Box plot of the premium ratio for each rarity type, with the cards overlaid."""
    fig, ax = plt.subplots(figsize=(7, 4.2))
    levels = sorted(df["rarity_type"].astype(str).unique())
    data = [df.loc[df["rarity_type"].astype(str) == r, "premium_ratio"] for r in levels]
    ax.boxplot(data, tick_labels=[f"{r}\n(n={len(d)})" for r, d in zip(levels, data)],
               widths=0.5, medianprops={"color": TEXT, "linewidth": 2},
               boxprops={"color": MUTED}, whiskerprops={"color": MUTED},
               capprops={"color": MUTED}, showfliers=False)
    rng = np.random.default_rng(0)   # fixed jitter so the chart is reproducible
    for i, d in enumerate(data, start=1):
        ax.scatter(i + rng.uniform(-0.12, 0.12, len(d)), d, s=16, color=PALETTE[0], alpha=0.7, zorder=3)
    ax.set(title="PSA 10 premium by rarity type", ylabel="PSA 10 price / PSA 9 price")
    return save(fig, out_dir, "premium_by_rarity")


def pretty_term(term: str) -> str:
    """'C(set_name)[T.Surging Sparks]' -> 'set_name = Surging Sparks (vs baseline)'."""
    m = re.match(r"C\((\w+)\)\[T\.(.+)\]", term)
    return f"{m.group(1)} = {m.group(2)}" if m else term


def coefficient_plot(coefs: pd.DataFrame, out_dir: Path, model: str = "main") -> Path:
    """Point estimates with 95% CIs (HC3) for one model, intercept omitted."""
    c = coefs[(coefs["model"] == model) & (coefs["term"] != "Intercept")].iloc[::-1]
    fig, ax = plt.subplots(figsize=(7.5, 0.42 * len(c) + 1.4))
    y = np.arange(len(c))
    ax.hlines(y, c["ci_low"], c["ci_high"], color=PALETTE[0], linewidth=2)
    ax.scatter(c["coef"], y, s=40, color=PALETTE[0], edgecolor="white", linewidth=1, zorder=3)
    ax.axvline(0, color=MUTED, linewidth=1)
    ax.set_yticks(y, [pretty_term(t) for t in c["term"]])
    ax.grid(axis="y", visible=False)
    ax.set(title=f"Coefficients, {model} model (95% CI, HC3)", xlabel="Effect on ln(premium ratio)")
    return save(fig, out_dir, f"coefficients_{model}")


def residual_plots(res: RegressionResultsWrapper, out_dir: Path, model: str = "main") -> Path:
    """Residuals vs fitted (checks non-linearity / fanning) and a normal Q-Q plot (checks tails)."""
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(10, 4.2))
    a1.scatter(res.fittedvalues, res.resid, s=20, color=PALETTE[0], alpha=0.8)
    a1.axhline(0, color=MUTED, linewidth=1)
    a1.set(title="Residuals vs fitted", xlabel="Fitted ln(premium)", ylabel="Residual")
    # Q-Q: sorted residuals against normal quantiles. Points on a straight
    # line = normal-looking errors; curling ends = fat tails.
    pp = ProbPlot(np.asarray(res.resid))
    osm, osr = pp.theoretical_quantiles, pp.sample_quantiles
    slope, intercept = np.polyfit(osm, osr, 1)
    a2.scatter(osm, osr, s=20, color=PALETTE[0], alpha=0.8)
    a2.plot(osm, slope * osm + intercept, color=TEXT, linewidth=1.5)
    a2.set(title="Normal Q-Q", xlabel="Theoretical quantile", ylabel="Residual quantile")
    fig.tight_layout()
    return save(fig, out_dir, f"diagnostics_{model}")


def loso_plot(loso: pd.DataFrame, out_dir: Path) -> Path:
    """Gem-rate coefficient (with 95% CI) after dropping each set in turn."""
    d = loso.iloc[::-1]
    fig, ax = plt.subplots(figsize=(7, 0.45 * len(d) + 1.4))
    y = np.arange(len(d))
    ax.hlines(y, d["ci_low"], d["ci_high"], color=PALETTE[0], linewidth=2)
    ax.scatter(d["coef"], y, s=40, color=PALETTE[0], edgecolor="white", zorder=3)
    ax.axvline(loso["coef"].iloc[0], color=MUTED, linestyle="--", linewidth=1)
    ax.axvline(0, color=MUTED, linewidth=1)
    ax.set_yticks(y, [f"drop {s}  (N={n})" if not s.startswith("(") else f"{s}  (N={n})"
                      for s, n in zip(d["set_dropped"], d["N"])])
    ax.grid(axis="y", visible=False)
    ax.set(title="Leave-one-set-out: gem-rate elasticity", xlabel="Coefficient on ln(gem rate)")
    return save(fig, out_dir, "leave_one_set_out")


def ev_sensitivity_plot(sens: pd.DataFrame, card_label: str, out_dir: Path, name: str = "ev_sensitivity") -> Path:
    """Expected profit as the assumed gem rate moves around the population estimate."""
    fig, ax = plt.subplots(figsize=(7, 4.2))
    ax.plot(sens["gem_rate"] * 100, sens["expected_profit"], color=PALETTE[0], linewidth=2)
    ax.axhline(0, color=MUTED, linewidth=1)
    base = sens.loc[sens["multiplier"].sub(1).abs().idxmin()]
    ax.scatter([base["gem_rate"] * 100], [base["expected_profit"]], s=50, color=PALETTE[1],
               edgecolor="white", zorder=3)
    ax.annotate("base case", (base["gem_rate"] * 100, base["expected_profit"]),
                xytext=(6, -12), textcoords="offset points", fontsize=9, color=TEXT)
    ax.set(title=f"Grading EV vs gem rate: {card_label}", xlabel="Assumed P(PSA 10), %",
           ylabel="Expected profit per card, $")
    return save(fig, out_dir, name)


# --- Phase 2 (all sets) ------------------------------------------------------------
ERA_ORDER = ["Sun & Moon", "Sword & Shield", "Scarlet & Violet", "Mega Evolution"]


def era_scatter(df: pd.DataFrame, out_dir: Path, slope: float | None = None,
                name: str = "phase2_log_premium_vs_gem_rate") -> Path:
    """ln(premium) vs gem rate (pp), colored + shaped by era, with a pooled OLS line.

    The line is a plain pooled fit for orientation only; the main model's
    within-set slope is reported in the text (`slope`).
    """
    fig, ax = plt.subplots(figsize=(8, 5.2))
    eras = [e for e in ERA_ORDER if e in set(df["era"])]
    for i, era in enumerate(eras):
        sub = df[df["era"] == era]
        ax.scatter(sub["gem_rate_pp"], sub["log_premium"], s=14, alpha=0.55,
                   color=PALETTE[i], marker=MARKERS[i], linewidth=0,
                   label=f"{era} (n={len(sub)})", zorder=3)
    b1, b0 = np.polyfit(df["gem_rate_pp"], df["log_premium"], 1)
    x = np.linspace(df["gem_rate_pp"].min(), df["gem_rate_pp"].max(), 100)
    ax.plot(x, b0 + b1 * x, color=TEXT, linewidth=2, zorder=4,
            label=f"pooled OLS: {b1:+.4f} per pp")
    yt = np.log([1, 1.5, 2, 3, 5, 10, 20, 35])
    ax.set_yticks(yt, [f"{v:g}x" for v in np.exp(yt).round(1)])
    title = "PSA 10 premium vs gem rate, all sets"
    if slope is not None:
        title += f"\nwithin-set slope (main model): {slope:+.4f} per pp"
    ax.set(title=title, xlabel="Gem rate (% of PSA-graded copies that got a 10)",
           ylabel="PSA 10 price / PSA 9 price (log scale)")
    ax.legend(loc="upper right", fontsize=8, markerscale=1.6)
    return save(fig, out_dir, name)


def loso_plot_all(loso: pd.DataFrame, full_coef: float, full_ci: tuple[float, float], out_dir: Path,
                  name: str = "phase2_leave_one_set_out") -> Path:
    """Main-model gem-rate coefficient with each set left out, one row per fold.

    Shaded band: the full-sample 95% CI. Folds are sorted by coefficient so
    the influential sets sit at the ends.
    """
    d = loso.sort_values("coef").reset_index(drop=True)
    fig, ax = plt.subplots(figsize=(7.5, 0.19 * len(d) + 1.6))
    y = np.arange(len(d))
    ax.axvspan(*full_ci, color=PALETTE[0], alpha=0.10, linewidth=0, label="full-sample 95% CI")
    ax.axvline(full_coef, color=PALETTE[0], linestyle="--", linewidth=1.2, label=f"full sample {full_coef:+.4f}")
    ax.axvline(0, color=MUTED, linewidth=1)
    ax.hlines(y, d["ci_low"], d["ci_high"], color=MUTED, linewidth=1)
    ax.scatter(d["coef"], y, s=16, color=TEXT, zorder=3)
    ax.set_yticks(y, [f"drop {s}" for s in d["set_dropped"]], fontsize=7)
    ax.set_ylim(-1, len(d))
    ax.grid(axis="y", visible=False)
    ax.set(title=f"Leave-one-set-out ({len(d)} folds): coefficient on gem rate (pp)",
           xlabel="Effect of +1 pp gem rate on ln(PSA 10/PSA 9), 95% CI clustered by set")
    ax.legend(loc="lower right", fontsize=8)
    return save(fig, out_dir, name)


def premium_histogram_all(df: pd.DataFrame, out_dir: Path, name: str = "phase2_premium_hist") -> Path:
    """Distribution of the PSA 10/PSA 9 ratio, log-spaced bins (it is right-skewed)."""
    fig, ax = plt.subplots(figsize=(7.5, 4.3))
    bins = np.geomspace(df["premium_ratio"].min(), df["premium_ratio"].max(), 40)
    ax.hist(df["premium_ratio"], bins=bins, color=PALETTE[0], edgecolor="white", linewidth=0.8)
    ax.set_xscale("log")
    ticks = [1, 1.5, 2, 3, 5, 10, 20, 30]
    ax.set_xticks(ticks, [f"{t:g}x" for t in ticks])
    med = df["premium_ratio"].median()
    ax.axvline(med, color=TEXT, linewidth=1.2, linestyle="--")
    ax.annotate(f"median {med:.2f}x", (med, ax.get_ylim()[1] * 0.95), xytext=(5, 0),
                textcoords="offset points", color=TEXT, fontsize=9, va="top")
    ax.set(title=f"PSA 10 premium across {len(df):,} cards",
           xlabel="PSA 10 price / PSA 9 price (log scale)", ylabel="Number of cards")
    return save(fig, out_dir, name)
