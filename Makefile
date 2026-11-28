# MedDriftGuard Makefile

.PHONY: setup test lint eval clean run-api demo

setup:
	python -m pip install --upgrade pip
	python -m pip install -e ".[dev,retrieval,ui]"

test:
	python -m pytest tests/unit -v

test-all:
	python -m pytest tests -v

lint:
	python -m ruff check src/ tests/
	python -m black --check src/ tests/

format:
	python -m ruff check --fix src/ tests/
	python -m black src/ tests/

eval:
	python eval/run_eval.py --config configs/eval.yaml

drift-eval:
	python3 eval/run_drift_eval.py --exp_id drift_mini_001

train-data:
	python3 training/prepare_m1_data.py --output-dir data/synthetic
	python3 training/prepare_m2_data.py --output-dir data/synthetic --redteam-dir data/redteam

train-m1-dry:
	python3 training/train_m1_qlora.py --dry-run

train-m2-dry:
	python3 training/train_m2_triage.py --dry-run

monitor-kaggle:
	python3 scripts/kaggle_monitor.py --watch

run-api:
	uvicorn src.api.main:app --reload --host 127.0.0.1 --port 8000

demo:
	python demo.py

clean:
	rm -rf __pycache__ .pytest_cache .ruff_cache build dist *.egg-info
