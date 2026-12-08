# Agent requests

Missing tools/dependencies in the sandbox, for the human to install. Remove entries once resolved.

- **pytest, pytest-cov, pooch** (the `test` extra of `pyproject.toml`) are missing from `/opt/venv`, so the test suite can't run with the default Python. Needed to run `pytest` as CI does. Workaround: a throwaway venv in `/tmp` (`uv venv /tmp/venv-af3io --python 3.13 && VIRTUAL_ENV=/tmp/venv-af3io uv pip install -e ".[test]"`), which is lost when the container exits. Fix: `pip install pytest pytest-cov pooch` into `/opt/venv` (or add them to the image's `.def`).
