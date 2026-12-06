IMAGE := voiceaudit:v1
PYTHON ?= python

.PHONY: build run test lint typecheck bench lock local-run local-test local-bench clean

build:
	docker build -t $(IMAGE) .

run: build
	@mkdir -p out
	docker run --rm --network none -v "$(CURDIR)/out:/app/out" $(IMAGE)

test: build
	docker run --rm --network none $(IMAGE) pytest

lint:
	$(PYTHON) -m ruff check src tests

typecheck:
	$(PYTHON) -m mypy src

bench: build
	@mkdir -p out
	docker run --rm --network none -v "$(CURDIR)/out:/app/out" $(IMAGE) voiceaudit bench --count 100000 --seed 42 --out-dir /app/out

lock:
	$(PYTHON) -m piptools compile --generate-hashes --extra dev -o requirements.lock pyproject.toml

local-run:
	@mkdir -p out
	PYTHONHASHSEED=0 $(PYTHON) -m voiceaudit.cli run --seed 42 --count 10000 --out-dir out

local-test:
	PYTHONHASHSEED=0 $(PYTHON) -m pytest

local-bench:
	@mkdir -p out
	PYTHONHASHSEED=0 $(PYTHON) -m voiceaudit.cli bench --count 100000 --seed 42 --out-dir out

clean:
	rm -rf out .pytest_cache .hypothesis build dist *.egg-info
