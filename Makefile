.PHONY: install run-api run-ui run-cli test eval pull-model index-repo lint help

# Default target
.DEFAULT_GOAL := help

PYTHON := python
PIP := pip
REPO_URL ?= https://github.com/psf/requests

help:  ## Show this help message
	@grep -E '^[a-zA-Z_-]+:.*?## .*$$' $(MAKEFILE_LIST) | awk 'BEGIN {FS = ":.*?## "}; {printf "\033[36m%-20s\033[0m %s\n", $$1, $$2}'

install:  ## Install all Python dependencies
	$(PIP) install -r requirements.txt

run-api:  ## Start the FastAPI server (port 8000)
	uvicorn codesentinel.api.main:app --host 0.0.0.0 --port 8000 --reload

run-ui:  ## Start the Streamlit UI (port 8501)
	streamlit run codesentinel/ui/app.py --server.port 8501

run-cli:  ## Run CLI analysis on REPO_URL (default: psf/requests)
	$(PYTHON) main.py analyze --repo $(REPO_URL) --output pretty

test:  ## Run all pytest tests
	pytest tests/ -v --tb=short

eval:  ## Run evaluation benchmarks
	$(PYTHON) main.py eval --repo-path codesentinel/evaluation/benchmarks/sample_buggy_repo

pull-model:  ## Pull the default LLM via Ollama
	ollama pull llama3.2

index-repo:  ## Build FAISS+BM25 index for a repository (REPO_PATH required)
	$(PYTHON) -c "from codesentinel.retrieval.indexer import build_index; build_index('$(REPO_PATH)')"

lint:  ## Run ruff linter
	ruff check .

docker-up:  ## Start all services with Docker Compose
	docker compose up -d

docker-down:  ## Stop all Docker services
	docker compose down

docker-logs:  ## Tail logs from all containers
	docker compose logs -f

clean:  ## Remove generated data (index, cloned repos)
	rm -rf data/
