"""Shared pytest fixtures. No test touches the network or the real data/ folder."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

TESTS = Path(__file__).parent
FIXTURES = TESTS / "fixtures"
ROOT = TESTS.parent
sys.path.insert(0, str(TESTS))   # so tests can `import synthetic`


def load_fixture(name: str) -> dict:
    with open(FIXTURES / name, encoding="utf-8") as f:
        return json.load(f)


@pytest.fixture
def settings() -> dict:
    from psa_premium.config import load_settings
    return load_settings(ROOT)
