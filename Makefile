.DEFAULT_GOAL := help
.PHONY: help setup lint format test check web parse-papers normalize-json index-papers ask extract-results validate-manifest clean

help: ## Show available commands
	@grep -E '^[a-zA-Z_-]+:.*?## ' $(MAKEFILE_LIST) | awk 'BEGIN {FS = ":.*?## "}; {printf "  %-20s %s\n", $$1, $$2}'

setup: ## Create the virtual environment and install dependencies from uv.lock
	uv sync

lint: ## Check code style and formatting (no changes made)
	uv run ruff check .
	uv run ruff format --check .

format: ## Auto-fix lint issues and format the code
	uv run ruff check --fix .
	uv run ruff format .

test: ## Run the test suite
	uv run pytest

web: ## Start the Django research assistant
	uv run python manage.py runserver

parse-papers: ## Parse manifest papers and write citation-aware chunks
	uv run python ingest/parser.py

normalize-json: ## Normalize parsed token JSON into chunker-ready paper JSON
	uv run python ingest/normalize_json.py $(ARGS)

index-papers: ## Embed chunks with Cloudflare Workers AI and index them in PGVector
	uv run python ingest/index.py

ask: ## Ask a question (set QUESTION='your question')
	@test -n "$(QUESTION)" || (echo "Usage: make ask QUESTION='your question'"; exit 2)
	uv run ai-research-assistant ask "$(QUESTION)"

extract-results: ## Extract structured results (optional: ARGS='--paper-id 2311.17245')
	uv run ai-research-assistant extract-results $(ARGS)

check: lint test ## Run lint and tests together (same checks CI will run)

validate-manifest: ## Validate data/manifest.csv (needs scripts/validate_manifest.py)
	uv run python scripts/validate_manifest.py

clean: ## Remove caches and build artifacts (keeps .venv and data)
	rm -rf .pytest_cache .ruff_cache build dist
	find . -type d -name __pycache__ -not -path "./.venv/*" -prune -exec rm -rf {} +

# Added in later weeks:
# parse-eval: ## Compare PDF parsers against the gold data (Week 2-3)
# eval:       ## Run the full evaluation report (Week 5)