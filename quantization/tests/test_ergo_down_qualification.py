"""CPU-only guards using actual replay metadata, no synthetic weight truth."""
import os
from pathlib import Path
import sys

import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from ergo import down_qualification as q
from kimi_k3.uniform_k2.storage import sha256_file


def test_real_packet_manifest():
    path=os.environ.get("ERGO_E167_PACKET_METADATA")
    if not path:pytest.skip("requires exact preserved replay manifest")
    manifest=q.packet_manifest(Path(path))
    assert manifest["payload_bytes"]==1013450033
    assert manifest["splits"]["calibration"]["evidence"]["selection_xxh3_128"]==q.SELECTION


def test_manifest_mutation_rejected(tmp_path):
    path=os.environ.get("ERGO_E167_PACKET_METADATA")
    if not path:pytest.skip("requires exact preserved replay manifest")
    raw=(Path(path)/"manifest.json").read_bytes()
    (tmp_path/"manifest.json").write_bytes(raw+b"\n")
    with pytest.raises(ValueError,match="externally pinned receipt SHA differs"):
        q.packet_manifest(tmp_path)


def test_failed_real_old_receipt_rejected(tmp_path):
    path=os.environ.get("ERGO_E167_FAILED_RECEIPT")
    if not path:pytest.skip("requires actual rejected qualification receipt")
    raw=Path(path).read_bytes()
    target=tmp_path/"down-qualification.json";target.write_bytes(raw)
    assert q.read(target)["status"]=="failed"
    with pytest.raises(ValueError,match="receipt status"):
        q.validate_receipt(target,sha256_file(target),{},norm_eps=q.NORM_EPS)
    with pytest.raises(ValueError,match="externally pinned"):
        q.validate_receipt(target,None,{},norm_eps=q.NORM_EPS)


def test_old_fork_refused_before_receipt_binding():
    with pytest.raises(ValueError,match="unfixed"):
        q.binding(producer_revision="c6a718d37e4977269ad334e41e019d62f420977b",
                  fork={"revision":q.OLD_FORK},extension={},extension_receipt_sha256="",
                  code={},reference={},software={})
