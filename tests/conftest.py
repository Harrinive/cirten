"""Shared pytest fixtures for ``cirten``."""

from __future__ import annotations

import numpy as np
import pytest


@pytest.fixture
def rng() -> np.random.Generator:
    """Deterministic NumPy random generator for unit tests."""
    return np.random.default_rng(42)
