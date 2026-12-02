"""The Ergo v3 held-out length exception admits exactly one real rendering."""
import json
from pathlib import Path

import pytest


def test_ergo_native_heldout_length_witness():
    from ergo.prepare_corpus import LENGTH_WITNESS, native_tokenizer
    from panel_corpus import render_long_context_record

    hub = Path("/mnt/sparknest/hf-home/hub")
    source = hub / "models--Amazon-FMR--Ergo-bf16/snapshots" / LENGTH_WITNESS.source_revision
    snapshot = hub / "datasets--wrldsuksgo2mars--agentic-quant-panel-v3/snapshots" / LENGTH_WITNESS.panel_revision
    if not (source / "tokenizer.json").is_file() or not snapshot.is_dir():
        pytest.skip("requires the pinned Ergo and v3 panel snapshots")
    if pytest.importorskip("transformers").__version__ != "5.25.0":
        pytest.skip("requires the pinned Ergo tokenizer")
    tokenizer = native_tokenizer(source)
    record = next(r for r in map(json.loads, (snapshot / "long_context/32k.jsonl").read_text().splitlines())
                  if r["id"] == LENGTH_WITNESS.record_id)
    ids, entry = render_long_context_record(record, tokenizer, heldout_length_witness=LENGTH_WITNESS)
    assert (len(ids), entry["input_ids_sha256"]) == (LENGTH_WITNESS.tokens, LENGTH_WITNESS.input_ids_sha256)
    for witness in (None, LENGTH_WITNESS._replace(tokens=LENGTH_WITNESS.tokens - 1),
                    LENGTH_WITNESS._replace(input_ids_sha256=LENGTH_WITNESS.content_sha256)):
        with pytest.raises(ValueError, match="outside declared"):
            render_long_context_record(record, tokenizer, heldout_length_witness=witness)
    with pytest.raises(ValueError, match="exceeds model max_context"):
        render_long_context_record(record, tokenizer, heldout_length_witness=LENGTH_WITNESS,
                                   max_context=LENGTH_WITNESS.tokens - 1)


def test_offline_length_admission_checks_every_frozen_record_field():
    from ergo.prepare_corpus import LENGTH_WITNESS
    from panel_corpus import check_long_context_length

    # The archived source/text and rendered-ID hashes are sufficient for the
    # length decision; the separate test above checks the pinned native renderer.
    w = LENGTH_WITNESS
    meta = dict(id=w.record_id, split="heldout", length_class=w.length_class, content_sha256=w.content_sha256)

    def check(record=meta, length=w.tokens, ids=w.input_ids_sha256, limit=w.tokens, witness=w):
        check_long_context_length(record, length, ids, limit, witness)

    check()
    cases = [
        dict(witness=None), dict(record=meta | {"id": "lc-32k-hold-01"}),
        dict(record=meta | {"split": "calibration"}), dict(record=meta | {"length_class": "16k"}),
        dict(record=meta | {"content_sha256": w.input_ids_sha256}),
        dict(length=w.tokens - 1), dict(ids=w.content_sha256),
    ]
    for case in cases:
        with pytest.raises(ValueError, match=r"rendered length 4558[01] outside declared"):
            check(**case)
    with pytest.raises(ValueError, match=r"45581 exceeds model max_context 45580"):
        check(limit=w.tokens - 1)
    check(length=44_236, witness=None)
    with pytest.raises(ValueError, match=r"44237 outside declared '32k' bounds"):
        check(length=44_237, witness=None)
