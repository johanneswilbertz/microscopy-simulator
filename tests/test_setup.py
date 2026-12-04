"""Smoke tests confirming the package and its core dependencies import correctly."""

import numpy as np
import scipy

import microscope_sim


def test_package_imports():
    assert microscope_sim.__version__ == "0.1.0"


def test_numpy_and_scipy_available():
    rng = np.random.default_rng(seed=0)
    image = rng.random((512, 512))
    assert image.shape == (512, 512)
    assert scipy.__version__
