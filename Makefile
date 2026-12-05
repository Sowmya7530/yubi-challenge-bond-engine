PY ?= python3
export PYTHONPATH := src

.PHONY: run test bench docker docker-test install

install:            ## pinned dependencies
	$(PY) -m pip install -r requirements.lock

run:                ## end-to-end demo on sample data (<3 min)
	$(PY) -m bondengine demo

test:               ## unit + property + invariant (+ QuantLib oracle if installed)
	$(PY) -m pytest

bench:              ## full benchmark (100k bonds; ~1 min)
	$(PY) bench/benchmark.py --n 100000

docker:             ## build + run the demo in a container
	docker build -t yubi-bond-engine . && docker run --rm yubi-bond-engine

docker-test:
	docker build -t yubi-bond-engine . && docker run --rm yubi-bond-engine python -m pytest
