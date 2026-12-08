from pathlib import Path

import pytest

INTEGRATION_TESTS_DIR = Path(__file__).parent / "integration"


def pytest_collection_modifyitems(config: pytest.Config, items: list[pytest.Item]) -> None:
    for item in items:
        suite = "integration" if INTEGRATION_TESTS_DIR in item.path.parents else "unit"
        item.add_marker(suite)
        item.add_marker("all")
