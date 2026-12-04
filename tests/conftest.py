"""pytest configuration for the FEniCSx diffusion-solver tests.

If your repository is laid out differently, edit the three settings below;
nothing else in the test suite refers to file locations.
"""
import importlib
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]

# ---------------------------------------------------------------------------
# Repository layout  (edit these if needed)
# ---------------------------------------------------------------------------
# Folder that contains the solver script *and* the ``utilities`` package
SRC_DIR = REPO_ROOT / "src"
# File name of the solver script, without ``.py``
SOLVER_MODULE = "diffusion"
# Real mesh used by the ``slow`` test (that test is skipped if the file is missing)
VENTRICLE_MESH = REPO_ROOT / "geometries" / "standard" / "original_ventricles.xdmf"
# ---------------------------------------------------------------------------

sys.path.insert(0, str(SRC_DIR))


@pytest.fixture(scope="session")
def solver():
    """The solver script, imported as a Python module."""
    print("\nImporting solver module from:", SRC_DIR / f"{SOLVER_MODULE}.py")
    return importlib.import_module(SOLVER_MODULE)


@pytest.fixture(scope="session")
def ventricle_mesh_path() -> Path:
    return VENTRICLE_MESH
