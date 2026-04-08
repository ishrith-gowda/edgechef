"""pytest configuration and shared fixtures."""

import sys
from pathlib import Path

# make venv packages (jinja2, etc.) available when running with system pytest
_venv_site = Path(__file__).parents[1] / ".venv" / "lib" / "python3.10" / "site-packages"
if _venv_site.exists() and str(_venv_site) not in sys.path:
    sys.path.insert(0, str(_venv_site))

import pytest


@pytest.fixture
def sample_caption() -> str:
    """sample caption for testing."""
    return "pan with onions, light browning visible"


@pytest.fixture
def sample_recipe() -> dict:
    """sample recipe for testing."""
    return {
        "id": "test_recipe",
        "name": "test pasta",
        "steps": [
            {"number": 1, "instruction": "boil water"},
            {"number": 2, "instruction": "add pasta"},
            {"number": 3, "instruction": "drain and serve"},
        ],
    }
