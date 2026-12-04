
.PHONY: help testenv test testmpi env

MAMBA ?= $(or $(MAMBA_EXE),micromamba)


help:  ## This help message.
	@grep -E '^[a-zA-Z_-]+:.*?## .*$$' $(MAKEFILE_LIST) | \
	awk 'BEGIN {FS = ":.*?## "}; \
	{printf "\033[36m%-20s\033[0m %s\n", $$1, $$2}'

env:  ## Create a conda environment
	$(MAMBA) env create -f environment.yml

testenv:  ## Create a test environment
	$(MAMBA) env create -f environment_test.yml

test:  ## Run all tests
	python -m pytest

testmpi:  ## Run all tests with MPI
	mpirun -n 4 python -m pytest "not slow"
