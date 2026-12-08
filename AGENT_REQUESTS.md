# Agent requests

Missing tools/dependencies in the sandbox, for the human to install. Remove entries once resolved.

- **af3io runtime and test dependencies** (click, humanfriendly, imagecodecs, backports.zstd, pytest, pytest-cov, pooch) are missing from `/opt/venv`, so the test suite can't run with the default Python. Needed to run `pytest` as CI does. Workaround: a throwaway venv in `/tmp` (`uv venv /tmp/venv-af3io --python 3.13 && VIRTUAL_ENV=/tmp/venv-af3io uv pip install -e ".[test]"`), which is lost when the container exits. Cause: they are in the project's `.def`, but it was in `.euler-vibe/sandboxes/`, where euler-claude no longer looks since euler-vibe de1d3dc, so the default image was used. Fix: moved it to `.euler-vibe/euler-claude.def`; restart euler-claude to build the project image.
