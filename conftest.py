"""Root pytest plugin hook so shared fixtures in tests/conftest.py are visible across all service test suites."""

pytest_plugins = ["tests.conftest"]
