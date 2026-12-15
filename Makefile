PYTHON ?= python3

.PHONY: test eval doctor dist clean

test:
	PYTHONPATH=src $(PYTHON) -m unittest discover -s tests -v

eval:
	PYTHONPATH=src $(PYTHON) -m nrem.cli eval

doctor:
	PYTHONPATH=src $(PYTHON) -m nrem.cli doctor

dist:
	PYTHONPATH=src $(PYTHON) -m nrem.cli bundle

clean:
	rm -rf plugins/*/vendor build dist src/*.egg-info
