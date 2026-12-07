# Python Essentials for Local AI Projects

## Virtual Environments
A Python virtual environment (.venv) isolates a project's installed libraries from the global system Python so different projects do not conflict.
On Windows PowerShell, activate the virtual environment with .\.venv\Scripts\Activate.ps1 before running commands.

## Standard Library Tools
Python's standard library includes sqlite3 for local file-based SQL databases, json for structured data serialization, pathlib for cross-platform file paths, dataclasses for clean typed data structures, and urllib.request for HTTP requests without third-party dependencies.

## Testing with Pytest
Pytest is a free open-source Python testing framework that discovers files named test_*.py and functions starting with test_.
Running pytest -v executes all automated unit and integration tests and displays each test result clearly.
Mocking external or slow dependencies in unit tests allows fast offline verification, while live integration tests validate real end-to-end behavior.

## Packaging with pyproject.toml
The pyproject.toml file defines package metadata, dependencies, and source directory layout such as src/ so the package can be installed in editable mode with pip install -e . and imported cleanly as python -m rafiai.main.
