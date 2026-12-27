import os
import tempfile
import time

os.environ["BM495_DEPO"] = tempfile.mkdtemp(prefix="bm495_")

import pytest
from fastapi.testclient import TestClient


def bekle(kosul, sure=60):
    son = time.time() + sure
    while time.time() < son:
        if (s := kosul()):
            return s
        time.sleep(0.1)
    raise AssertionError("süre doldu")


@pytest.fixture(scope="session")
def istemci():
    from arka_yuz import main
    with TestClient(main.app, raise_server_exceptions=False) as c:
        c.ilk_yukleme = c.post("/api/documents", files={"file": ("a.png", b"x")})
        bekle(main.yonetici.hazir_mi)
        yield c
