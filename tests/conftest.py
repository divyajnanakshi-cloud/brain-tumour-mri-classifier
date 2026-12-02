import io

import numpy as np
import pytest
from PIL import Image

from brain_app import create_app


@pytest.fixture()
def app(tmp_path):
    return create_app(
        {
            "TESTING": True,
            "SECRET_KEY": "test",
            "DATABASE_PATH": str(tmp_path / "test.db"),
            "MODEL_PATH": str(tmp_path / "missing.keras"),
            "GROQ_API_KEY": None,
        }
    )


@pytest.fixture()
def client(app):
    return app.test_client()


@pytest.fixture()
def png_bytes():
    rng = np.random.default_rng(0)
    arr = rng.integers(0, 255, size=(64, 80, 3), dtype=np.uint8)
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, format="PNG")
    return buf.getvalue()
