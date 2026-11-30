import json
from pathlib import Path

import pytest

FIX = Path(__file__).parent / "fixtures"


@pytest.fixture
def load():
    # Fixtures are hand-written in the shape the public API docs describe; they are not
    # recorded API responses.
    return lambda name: json.loads((FIX / name).read_text())
