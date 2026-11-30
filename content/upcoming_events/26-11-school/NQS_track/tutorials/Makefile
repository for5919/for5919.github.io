# Convenience targets for maintaining the tutorial. Requires `pip install -e ".[dev]"`.
PY ?= .venv/bin/python

.PHONY: student execute test clean

## Regenerate notebooks/ from solutions/ (run after every edit of a solution notebook)
student:
	$(PY) scripts/make_student_notebook.py

## Execute every solution notebook from a clean kernel (fails loudly on any error)
## (the venv is put first on PATH so the "python3" kernelspec resolves to the venv interpreter)
execute:
	for nb in solutions/*.ipynb; do \
	  PATH="$(abspath $(dir $(PY))):$$PATH" $(PY) -m jupyter nbconvert --to notebook --execute --inplace \
	    --ExecutePreprocessor.timeout=1200 "$$nb" || exit 1; \
	done

## Unit tests for the helper package and the notebook tooling
test:
	$(PY) -m pytest -q

clean:
	find . -name "__pycache__" -type d -prune -exec rm -rf {} +
	rm -rf .pytest_cache nqs_tutorial.egg-info
