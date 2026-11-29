"""Search-result matching for the card universe."""

from conftest import ROOT, load_fixture
from psa_premium.universe import CardSpec, bulk_reason, load_card_specs, rank_matches, score_match

SPEC = CardSpec("Prismatic Evolutions", "2025-01-17", "Umbreon ex", "161", "SIR", "Umbreon ex 161")


def test_score_full_and_partial():
    assert score_match(SPEC, "Umbreon ex #161", "Prismatic Evolutions") == 1.0
    assert score_match(SPEC, "Umbreon ex #60", "Prismatic Evolutions") == 0.5   # wrong number
    assert score_match(SPEC, "Umbreon EX #161", "Some Other Set") == 0.7        # wrong set


def test_rank_real_search_fixture(settings):
    matches = rank_matches(SPEC, load_fixture("search_umbreon.json"), settings)
    assert matches[0].pokeinvest_id == "pi_54062" and matches[0].score == 1.0


def test_bulk_reason(settings):
    assert bulk_reason(10.0, 5000, settings) is not None
    assert bulk_reason(100.0, 10, settings) is not None
    assert bulk_reason(100.0, 5000, settings) is None


def test_sets_yaml_parses():
    specs = load_card_specs(ROOT / "config" / "sets.yaml")
    assert len(specs) > 0 and all(s.rarity_type in {"SIR", "IR", "HR", "UR"} for s in specs)
