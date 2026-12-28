"""Force the pytest suite onto a disposable local database and test credentials."""
import os
import secrets
import sys
import tempfile
from pathlib import Path

import pytest


_test_database = Path(tempfile.gettempdir()) / f"fetalytics_pytest_{os.getpid()}.db"
os.environ["DATABASE_URL"] = f"sqlite:///{_test_database.as_posix()}"
os.environ["API_KEY_SECRET"] = secrets.token_hex(32)


def pytest_sessionfinish(session: pytest.Session, exitstatus: int) -> None:
    database_module = sys.modules.get("Backend.app.core.database")
    if database_module is not None:
        database_module.engine.dispose()
    _test_database.unlink(missing_ok=True)
