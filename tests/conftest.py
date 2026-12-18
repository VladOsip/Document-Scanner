from __future__ import annotations

from pathlib import Path

import pytest

from factories import SyntheticDocument, make_document

PROJECT_ROOT = Path(__file__).resolve().parent.parent


@pytest.fixture
def easy_document() -> SyntheticDocument:
    return make_document()
