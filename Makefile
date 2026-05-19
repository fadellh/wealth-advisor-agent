PYTHON ?= python3.12
VENV := .venv
PY := $(VENV)/bin/python
PIP := $(VENV)/bin/pip

.PHONY: install run-cli run-cli-c002 run-cli-c003 run-cli-interactive run-ui test clean

install:
	$(PYTHON) -m venv $(VENV)
	$(PIP) install --upgrade pip
	$(PIP) install -e ".[dev,llm]"

run-cli:
	$(PY) -m wealth_advisor run --client C001

run-cli-c002:
	$(PY) -m wealth_advisor run --client C002

run-cli-c003:
	$(PY) -m wealth_advisor run --client C003

run-cli-interactive:
	$(PY) -m wealth_advisor run --client C001 --reviewer cli

run-ui:
	$(VENV)/bin/streamlit run app/streamlit_app.py

test:
	$(VENV)/bin/pytest

clean:
	rm -rf build dist *.egg-info .pytest_cache
	find . -type d -name __pycache__ -exec rm -rf {} +
