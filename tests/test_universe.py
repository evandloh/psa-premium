"""Search-result matching for the card universe."""

from conftest import ROOT, load_fixture
from psa_premium.universe import CardSpec, bulk_reason, load_card_specs, rank_matches, score_match

SPEC = CardSpec("Prismatic Evolutions", "2025-01-17", "Umbreon ex", "161", "SIR", "Umbreon ex 161")


def test_score_full_and_partial():
    assert score_match(SPEC, "Umbreon ex #161", "Prismatic Evolutions") == 1.0
    assert score_match(SPEC, "Umbreon ex #60", "Prismatic Evolutions") == 0.5   # wrong number
    assert score_match(SPEC, "Umbreon EX #161", "Some Other Set") == 0.7        # wrong set


def test_rank_search_fixture(settings):
    """Made-up search response: the exact card must outrank the same name in another
    set and the same name with the wrong number, even though it isn't listed first."""
    spec = CardSpec("Test Set", "2026-01-02", "Testmon ex", "200", "SIR", "Testmon ex 200")
    matches = rank_matches(spec, load_fixture("search_testmon.json"), settings)
    assert [m.pokeinvest_id for m in matches] == ["pi_test", "pi_test_other_set", "pi_test_wrong_number"]
    assert [m.score for m in matches] == [1.0, 0.7, 0.5]
    assert matches[0].bulk_reason is None and matches[1].bulk_reason is not None


def test_bulk_reason(settings):
    assert bulk_reason(10.0, 5000, settings) is not None
    assert bulk_reason(100.0, 10, settings) is not None
    assert bulk_reason(100.0, 5000, settings) is None


def test_sets_yaml_parses():
    specs = load_card_specs(ROOT / "config" / "sets.yaml")
    assert len(specs) > 0 and all(s.rarity_type in {"SIR", "IR", "HR", "UR"} for s in specs)
