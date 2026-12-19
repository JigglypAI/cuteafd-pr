"""CPU contract tests for the #750 broadcast-SUH FITQ WS A8 exports."""
from __future__ import annotations

from pathlib import Path
import sys
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture()
def package(monkeypatch):
    for path in (ROOT / "python/tools/aot", ROOT / "python/tools/lib", ROOT / "scripts/lib"):
        monkeypatch.syspath_prepend(str(path))
    monkeypatch.setitem(sys.modules, "_pinned_sparkinfer", SimpleNamespace(REVISION="test"))
    for mod in ("export_b12x_exl3_aot", "package_exl3_aot"):
        sys.modules.pop(mod, None)
    import package_exl3_aot as module
    return module


def test_broadcast_suh_option_requires_the_native_k4_pair(package):
    options = {"warp_specialized": True, "codebook": "fitq"}
    a8 = package.fitq_ws_a8_options("coordinator", options, geometry="glmf", width=2048, capacity=4096, bits=(4, 1046))
    assert a8.get("broadcast_suh") is True and a8.get("ws_dynamic_tiles") is True
    for kw in (dict(capacity=256, bits=(4, 1046)), dict(capacity=4096, bits=(10325, 10235)),
               dict(capacity=4096, bits=(1046, 4))):
        assert "broadcast_suh" not in package.fitq_ws_a8_options("coordinator", options, geometry="glmf", width=2048, **kw)
