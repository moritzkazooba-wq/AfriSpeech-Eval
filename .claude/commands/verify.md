Run full verification:
1. uv run ruff check src/ tests/
2. uv run mypy --strict src/
3. uv run pytest -m unit -v --tb=short
All pass → "All checks pass ✓". Otherwise: error count per category.