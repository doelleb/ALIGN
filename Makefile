PYTHON ?= python

.PHONY: all install analysis figures check clean

# Regenerate every number and figure in the paper and compare with the printed values.
all: analysis figures check

install:
	$(PYTHON) -m pip install -r requirements-lock.txt

analysis:
	$(PYTHON) scripts/run_analysis.py

figures:
	$(PYTHON) scripts/make_figures.py

check:
	-$(PYTHON) scripts/check_paper_numbers.py

clean:
	rm -rf __pycache__ align/__pycache__ scripts/__pycache__
