import os

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")


@pytest.fixture(scope="session")
def qapp():
    from rocket_league_ai.gui.main import create_app

    app = create_app([])
    yield app
