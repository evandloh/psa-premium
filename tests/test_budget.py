"""Monthly call counter: persistence, refusal at the limit, reset each month."""

from datetime import date

import pytest

from psa_premium.budget import BudgetExceeded, BudgetTracker


def test_counts_persist_across_instances(tmp_path):
    path = tmp_path / "usage.json"
    nov = lambda: date(2026, 11, 15)
    b = BudgetTracker(path, monthly_budget=5, today=nov)
    b.record("prices")
    b.record("sales")
    b2 = BudgetTracker(path, monthly_budget=5, today=nov)   # a later run
    assert b2.used() == 2 and b2.remaining() == 3


def test_refuses_past_budget(tmp_path):
    b = BudgetTracker(tmp_path / "u.json", monthly_budget=2, today=lambda: date(2026, 11, 1))
    b.check(); b.record("prices")
    b.check(); b.record("prices")
    with pytest.raises(BudgetExceeded):
        b.check()
    assert b.remaining() == 0


def test_new_month_resets(tmp_path):
    path = tmp_path / "u.json"
    BudgetTracker(path, 2, today=lambda: date(2026, 11, 30)).record("prices")
    dec = BudgetTracker(path, 2, today=lambda: date(2026, 12, 1))
    assert dec.used() == 0 and dec.remaining() == 2
