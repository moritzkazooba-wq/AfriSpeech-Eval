.PHONY: install lint typecheck test test-integration test-gpu check serve
.PHONY: docker-build docker-up docker-down schemas

install:
	uv sync --all-extras

install-minimal:
	uv sync --extra ml-core --extra api --extra vis

lint:
	uv run ruff check src/ tests/

typecheck:
	uv run mypy --strict src/

test:
	uv run pytest -m unit -v

test-integration:
	uv run pytest -m integration -v

test-gpu:
	uv run pytest -m gpu -v

check: lint typecheck test

serve:
	uv run uvicorn afrispeech_eval.api.app:app --reload

docker-build:
	docker build -t afrispeech-eval .

docker-up:
	docker compose up --build -d

docker-down:
	docker compose down

schemas:
	uv run python -m afrispeech_eval.artifacts.schemas
