"""Root pytest plugin hook so tests/conftest.py fixtures are visible to every service test suite."""

pytest_plugins = ["tests.conftest"]
