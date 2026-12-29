rm -rf .pytest_cache .coverage coverage.xml junit.xml .mypy_cache .ruff_cache
find . -type d -name "__pycache__" -exec rm -rf {} + 2>/dev/null || true