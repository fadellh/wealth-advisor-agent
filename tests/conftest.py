"""Shared pytest fixtures."""
from pathlib import Path

import pytest


@pytest.fixture
def project_root() -> Path:
    return Path(__file__).parent.parent


@pytest.fixture
def data_dir(project_root) -> Path:
    return project_root / "data"
