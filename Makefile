PYTHON := $(if $(wildcard .venv/bin/python),.venv/bin/python,python3)
POLICY ?= policies/default_policy.yaml
IMAGE_NAME ?= voice-audit:dev

.PHONY: run test bench docker-build docker-run docker-test

run:
	PYTHONPATH=src $(PYTHON) -m voice_audit run --policy $(POLICY) --calls 10000 --out out/report.html

test:
	PYTHONPATH=src $(PYTHON) -m pytest

bench:
	PYTHONPATH=src $(PYTHON) -m voice_audit bench --policy $(POLICY) --calls 100000

check:
	bash scripts/final_check.sh

docker-build:
	docker build -t $(IMAGE_NAME) .

docker-run:
	docker run --rm --network=none $(IMAGE_NAME)

docker-test:
	docker run --rm --network=none $(IMAGE_NAME) python -m pytest
