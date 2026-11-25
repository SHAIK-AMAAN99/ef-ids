"""Import smoke tests for the initial package and its pinned dependencies."""

import importlib

import pytest


@pytest.mark.parametrize(
    "module_name",
    ["efids", "efids.data", "efids.federated", "efids.web"],
)
def test_package_imports(module_name):
    """Each required package must import before its implementation is added."""
    module = importlib.import_module(module_name)
    assert module.__path__


@pytest.mark.parametrize(
    "module_name",
    [
        "flask",
        "flwr",
        "matplotlib",
        "numpy",
        "pandas",
        "psutil",
        "sklearn",
        "shap",
        "torch",
        "yaml",
    ],
)
def test_dependency_imports(module_name):
    """Catch missing wheels or import incompatibilities in the chosen versions."""
    assert importlib.import_module(module_name) is not None
