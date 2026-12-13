# `make all` downloads the data, runs the tests and reruns every experiment.
PY ?= python3

.PHONY: all install data test exp-a exp-b exp-c exp-c-bandwidth clean

all: data test exp-a exp-b exp-c exp-c-bandwidth

install:
	$(PY) -m pip install -r requirements.txt

data:
	$(PY) -m strategic.data

test:
	$(PY) -m pytest -q

exp-a:
	$(PY) -m experiments.exp_a_check

exp-b:
	$(PY) -m experiments.exp_b_sample_size

exp-c:
	$(PY) -m experiments.exp_c_landscape

exp-c-bandwidth:
	$(PY) -m experiments.exp_c_bandwidth

clean:
	rm -rf .pytest_cache strategic/__pycache__ experiments/__pycache__ tests/__pycache__
