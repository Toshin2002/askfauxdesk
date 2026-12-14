"""Smoke test: every module in the package can be imported."""

import importlib

import pytest

MODULES = [
    "ingest",
    "chunking",
    "embeddings",
    "store",
    "retrieval",
    "generation",
    "evaluation",
    "api",
]


@pytest.mark.parametrize("name", MODULES)
def test_module_imports(name: str) -> None:
    importlib.import_module(f"askfauxdesk.{name}")
