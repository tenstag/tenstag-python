#!/usr/bin/env python3
"""Checks that the version in pyproject.toml and src/tenstag/__init__.py is the same."""
import pathlib
import re
import sys
import tomllib

ROOT = pathlib.Path(__file__).resolve().parent.parent
project = tomllib.loads((ROOT / "pyproject.toml").read_text())["project"]["version"]
package = re.search(r'^__version__ = "([^"]+)"', (ROOT / "src/tenstag/__init__.py").read_text(), re.M).group(1)
if project != package:
    print(f"pyproject.toml says {project}, src/tenstag/__init__.py says {package}")
    sys.exit(1)
