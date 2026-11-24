# Checks to run before every commit. `make check` runs them all.
#
#   compile  every file byte-compiles (a syntax error anywhere fails)
#   test     the unit tests, the tenstag specification's test vectors among them, and, in a checkout with wip/ (the
#            Gitea one), the work-in-progress examples run
#   version  the version is the same in pyproject.toml and src/tenstag/__init__.py
#
# `make spec` (not part of check: it needs a tenstag specification
# checkout, TENSTAG_SPEC=<path>) checks that every document and rule the code cites exists at the commit in
# spec-pin.toml, and that tests/vectors/ are the specification's test vectors at its commit.

PYTHON ?= python3

.PHONY: check compile test version spec

check: compile test version

compile:
	$(PYTHON) -m compileall -q src tests $(wildcard wip)

test:
	$(PYTHON) -m unittest discover -s tests
	if [ -d wip/tests ]; then $(PYTHON) -m unittest discover -s wip/tests -t wip/tests; fi

version:
	$(PYTHON) tools/check_version.py

spec:
	$(PYTHON) tools/check_spec_citations.py
