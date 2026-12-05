PYTHON := $(if $(wildcard .venv/bin/python),.venv/bin/python,python3)
POLICY ?= policies/default_policy.yaml
IMAGE_NAME ?= voice-audit:dev

.PHONY: run run-local test bench check docker-build docker-run docker-test

run: docker-build docker-run

run-local:
	mkdir -p out
	rm -f out/report.html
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
	mkdir -p out && chmod 0777 out
	rm -f out/report.html
	docker run --rm --network=none -v "$(CURDIR)/out:/app/out" $(IMAGE_NAME) python -m voice_audit run --policy $(POLICY) --calls 10000 --out out/report.html

docker-test:
	docker run --rm --network=none $(IMAGE_NAME) python -m pytest
