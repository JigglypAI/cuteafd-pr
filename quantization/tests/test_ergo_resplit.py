"""Integration checks over the original frozen, tokenized Ergo v3 corpus."""
from collections import Counter
import json
import os
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ergo import resplit
from panel_corpus import load_token_records, sha256_file


@pytest.fixture
def parent():
    path = os.environ.get("ERGO_RESPLIT_PARENT")
    if not path:
        pytest.skip("requires the frozen tokenized Ergo v3 source")
    return Path(path)


def test_repack_pinned_records(parent, tmp_path):
    output = tmp_path / "new"
    result = resplit.prepare(parent, output)
    assert sha256_file(output / "manifest.json") == "0c7e3c09782f014ebddaf940c66d1596f69dfdd22729a248b19b57e63bbdf490"
    assert sha256_file(output / "screening.safetensors") == sha256_file(parent / "screening.safetensors")
    assert sha256_file(output / "exl3_standard.json") == sha256_file(parent / "exl3_standard.json")
    source = json.loads((parent / "manifest.json").read_bytes())
    expected = {}
    for s in resplit.SPLITS:
        for row in source["splits"][s]["records"]:
            expected.setdefault(row["input_ids_sha256"], (row["id"], row["component"], row["tokens"]))
    owner = {}
    counts = {}
    for s in resplit.SPLITS:
        returned = load_token_records(output, s, full=True)
        counts[s] = Counter(row["component"] for row in returned)
        for row in result["splits"][s]["records"]:
            key = row["input_ids_sha256"]
            assert key not in owner
            owner[key] = s
            assert (row["id"], row["component"], row["tokens"]) == expected[key]
    assert owner.keys() == expected.keys()
    assert counts["calibration"] == {"agentic":1210, "long_context":155, "exl3_standard":250}
    assert counts["heldout"] == {"agentic":303, "long_context":39}
    for component in resplit.MOBILE:
        rows = [r for s in resplit.SPLITS for r in result["splits"][s]["records"] if r["component"] == component]
        assert resplit.assign(list(reversed(rows)), component) == {r["input_ids_sha256"] for r in rows
                                                                   if owner[r["input_ids_sha256"]] == "heldout"}
    audit = result["contract"]["processed_split"]
    assert audit["screening_overlap"] == {"calibration":120,"heldout":24}
    assert len(audit["shared_long_context_traces"]) == 16
    with pytest.raises(FileExistsError):
        resplit.prepare(parent, output)
