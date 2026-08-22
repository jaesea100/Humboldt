"""
conftest.py — put the repository root on sys.path for the test suite.

v1.0 (2026-08-22)

Why this exists
---------------
The runnable modules (server.py, pass1.py, terminology.py, ...) live at the
repository root, mirroring the pipeline stages one-for-one. The tests live in
tests/. Without this file, `import server` inside tests/ fails, because pytest
puts the *test file's* directory on sys.path, not the repo root.

Inserting the parent directory at position 0 keeps the tests runnable with a
plain `pytest` from the repo root and with `pytest tests/test_terminology.py`
from anywhere, without needing an editable install or a PYTHONPATH export.
"""
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
