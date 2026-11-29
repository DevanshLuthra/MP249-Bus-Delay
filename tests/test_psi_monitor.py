import math
import numpy as np
import pytest

from src.psi_monitor import calculate_psi
from src.config import load_config


def test_identical_distribution():
    reference = np.arange(1, 101)
    assert calculate_psi(reference, reference) == pytest.approx(0.0)


def test_significant_distribution_shift():
    reference = np.arange(1, 101)
    current = reference + 100
    assert calculate_psi(reference, current) > 0.25


def test_psi_non_negative():
    reference = np.arange(1, 101)
    current = reference + 5
    assert calculate_psi(reference, current) >= 0


def test_empty_histogram_bins():
    reference = np.arange(1, 101)
    current = np.full(100, 200)
    result = calculate_psi(reference, current)
    assert math.isfinite(result)


def test_different_sample_sizes():
    reference = np.arange(1, 101)
    current = np.tile(reference, 2)
    assert calculate_psi(reference, current) == pytest.approx(0.0)


def test_custom_bin_count():
    reference = np.arange(1, 101)
    current = reference + 50
    result = calculate_psi(reference, current, bins=5)
    assert math.isfinite(result)
    assert result > 0


def test_configured_monitoring_threshold():
    config = load_config()
    threshold = config["monitoring"]["psi_threshold"]

    reference = np.arange(1, 101)

    assert calculate_psi(reference, reference) < threshold
    assert calculate_psi(reference, reference + 100) >= threshold
