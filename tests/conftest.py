import pytest


@pytest.fixture(autouse=True)
def _preparation_record_in_tmp(tmp_path, monkeypatch):
    """erftools' preparation steps record into ERFTOOLS_PREPARATION_DIR (else the current directory): keep every test's
    record in its own temporary directory, never in the checkout."""
    if "ERFTOOLS_PREPARATION_DIR" not in __import__("os").environ:
        monkeypatch.setenv("ERFTOOLS_PREPARATION_DIR", str(tmp_path / "preparation"))
