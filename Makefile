.PHONY: install splits baseline test serve clean

install:
	pip install -e .

splits:
	python scripts/make_splits.py --config configs/classifier_baseline.yaml

baseline:
	python -m anemia.training.train_cls --config configs/classifier_baseline.yaml --mode baseline

test:
	pytest -v

serve:
	uvicorn app.api.main:app --reload --host 0.0.0.0 --port 8000
