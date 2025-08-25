.PHONY: setup install clean ingest test eval

setup: install
	python -m src.setup.initialize

install:
	pip install -r requirements.txt

clean:
	rm -rf storage/*
	rm -rf output/*
	find . -type f -name "*.pyc" -delete
	find . -type d -name "__pycache__" -delete

ingest:
	@if [ -z "$(PATIENT_DIR)" ]; then \
		echo "Usage: make ingest PATIENT_DIR=data/P001/"; \
		exit 1; \
	fi
	python -m src.cli.ingest --patient-dir $(PATIENT_DIR)

test:
	python -m pytest tests/ -v

eval:
	python eval/runner.py --test-file eval/test_queries.jsonl --output eval/results.json

lint:
	black src/ tests/ eval/
	flake8 src/ tests/ eval/

format:
	black src/ tests/ eval/
	isort src/ tests/ eval/

