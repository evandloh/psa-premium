"""TCGCSV catalog parsing and caching, with a made-up products fixture (no network)."""

from datetime import date

import pytest

from conftest import load_fixture
from psa_premium.cache import ResponseCache
from psa_premium.catalog import (SetSpec, TcgCsvCatalog, is_variant_name, load_set_specs,
                                 merge_set, normalize_number, parse_products)

SPEC = SetSpec(name="Test Set", release_date="2026-01-02", code="TST", tcgplayer_groups=(1,))
TODAY = date(2026, 12, 1)


def test_normalize_number():
    assert normalize_number("001/100") == "1"
    assert normalize_number("120/100") == "120"
    assert normalize_number("TG05/TG30") == "TG05"
    assert normalize_number("SV049") == "SV049"
    assert normalize_number("000") == "0"


def test_variant_names():
    assert is_variant_name("Testmon (Poke Ball Pattern)")
    assert not is_variant_name("Testmon")


def test_parse_keeps_one_card_per_printed_number():
    cards = parse_products(load_fixture("tcgcsv_products_testset.json"), SPEC)
    by_id = {c.tcgplayer_id: c for c in cards}
    # booster box + code card dropped; 3 Testmon printings -> 1; both "15"s kept.
    assert set(by_id) == {"900010", "900020", "900030", "900031", "900040"}
    assert by_id["900010"].name == "Testmon" and by_id["900010"].number == "1"
    assert by_id["900020"].rarity_type == "SIR"
    assert by_id["900040"].number == "TG05" and by_id["900040"].rarity_type == "UR"
    assert by_id["900030"].rarity_type == "Classic Collection"   # unmapped names pass through
    assert all(c.set_name == "Test Set" and c.release_date == "2026-01-02" for c in cards)


def test_merge_set_dedupes_product_ids_across_groups():
    payload = load_fixture("tcgcsv_products_testset.json")
    assert len(merge_set(SPEC, [payload, payload])) == 5


def test_load_set_specs(tmp_path):
    path = tmp_path / "collection.yaml"
    path.write_text('sets:\n  - {name: "A", release_date: "2020-01-01", code: AA, tcgplayer_groups: [5, 6]}\n')
    assert load_set_specs(path) == [SetSpec("A", "2020-01-01", "AA", (5, 6))]


class FakeResponse:
    def __init__(self, status, payload):
        self.status_code, self._payload = status, payload

    def json(self):
        return self._payload


class FakeSession:
    def __init__(self, responses):
        self.responses, self.urls, self.headers = list(responses), [], {}

    def get(self, url, timeout=None):
        self.urls.append(url)
        return self.responses.pop(0)


def make_catalog(tmp_path, settings, responses, offline=False):
    session = FakeSession(responses)
    sleeps = []
    cat = TcgCsvCatalog(settings, ResponseCache(tmp_path / "raw"), session=session,
                        sleep=sleeps.append, today=lambda: TODAY, offline=offline)
    return cat, session, sleeps


def test_catalog_downloads_once_then_uses_cache(tmp_path, settings):
    payload = load_fixture("tcgcsv_products_testset.json")
    cat, session, _ = make_catalog(tmp_path, settings, [FakeResponse(200, payload)])
    first = cat.cards(SPEC)
    second = cat.cards(SPEC)
    assert first == second and len(first) == 5
    assert session.urls == ["https://tcgcsv.com/tcgplayer/3/1/products"]
    assert (tmp_path / "raw" / "tcgcsv" / "group-1_2026-12-01.json").exists()


def test_catalog_spaces_out_downloads(tmp_path, settings):
    payload = load_fixture("tcgcsv_products_testset.json")
    cat, _, sleeps = make_catalog(tmp_path, settings, [FakeResponse(200, payload)] * 2)
    cat.products(1)
    cat.products(2)
    assert sleeps == [settings["catalog"]["min_seconds_between_calls"]]


def test_catalog_http_error_raises(tmp_path, settings):
    cat, _, _ = make_catalog(tmp_path, settings, [FakeResponse(503, {})])
    with pytest.raises(RuntimeError):
        cat.products(1)


def test_catalog_offline_never_downloads(tmp_path, settings):
    cat, session, _ = make_catalog(tmp_path, settings, [], offline=True)
    with pytest.raises(FileNotFoundError):
        cat.products(1)
    assert session.urls == []
