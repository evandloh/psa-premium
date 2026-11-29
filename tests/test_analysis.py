"""Regression machinery on synthetic data where the true coefficients are known."""

import numpy as np
import pandas as pd

from psa_premium import analysis
from synthetic import TRUE_BETA_GEM, TRUE_BETA_PSA9, synthetic_features


def test_recovers_true_gem_elasticity():
    df = synthetic_features(n=400, seed=3)
    res = analysis.fit_all(df)["main"]
    lo, hi = res.conf_int().loc["log_gem_rate"]
    assert lo < TRUE_BETA_GEM < hi
    assert abs(res.params["log_gem_rate"] - TRUE_BETA_GEM) < 0.05
    assert abs(res.params["log_psa9_price"] - TRUE_BETA_PSA9) < 0.05
    assert res.cov_type == "HC3"


def test_comparison_table_shape():
    tbl = analysis.comparison_table(analysis.fit_all(synthetic_features(n=100, seed=1)))
    assert list(tbl.columns) == ["simple", "main", "age"]
    assert tbl.loc["N", "main"] == 100
    assert tbl.loc["card_age_months", "main"] == ""          # age is not in the main model


def test_collapse_rare_levels():
    df = pd.DataFrame({"rarity_type": ["SIR"] * 5 + ["IR"] * 3 + ["HR"]})
    out = analysis.collapse_rare_levels(df, "rarity_type", 3)
    assert out["rarity_type"].value_counts().to_dict() == {"SIR": 5, "IR": 3, "Other": 1}


def test_leave_one_set_out_rows():
    df = synthetic_features(n=200, seed=2)
    loso = analysis.leave_one_set_out(df)
    assert len(loso) == df["set_name"].nunique() + 1
    assert (loso["coef"] < 0).all()


def test_interpretation_direction():
    res = analysis.fit_all(synthetic_features(n=200, seed=4))["main"]
    text = analysis.interpret_gem_elasticity(res)
    assert "higher" in text and "not a causal effect" in text


def test_top_residuals_sorted():
    df = synthetic_features(n=120, seed=5)
    res = analysis.fit_all(df)["main"]
    top = analysis.top_residuals(res, analysis.prepare(df, 3), n=10)
    assert len(top) == 10
    assert np.all(np.diff(top["residual"].abs().values) <= 1e-12)
