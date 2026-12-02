"""Render the pinned v3 panel with Amazon Ergo's checkpoint-native tokenizer."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import transformers
from transformers import AutoTokenizer

from ergo.recipe import SOURCE_REPO, SOURCE_REVISION
from panel_corpus import HeldoutLengthWitness, V3_PANEL, prepare_panel_corpus


TEMPLATE_SHA256 = "e97f1384e4a5379843a16a329a5eb049e1ee51d4018525bd96685cfe389e871a"


LENGTH_WITNESS = HeldoutLengthWitness(
    SOURCE_REPO, SOURCE_REVISION, V3_PANEL.revision, "lc-32k-hold-02", "32k",
    "79581a199ef8a4fcacf08b3bcc99faf7e6aed404261ecb1f1eef756a363876d9",
    45581, "c9f70f4cc09c64bd1672fc478eea6be39ee9febcb05ba004da266c1ea9735339",
)


def native_tokenizer(source):
    if source.name != SOURCE_REVISION or transformers.__version__ != "5.25.0":
        raise ValueError("Ergo calibration requires its pinned source and Transformers 5.25.0")
    tokenizer = AutoTokenizer.from_pretrained(source, local_files_only=True, trust_remote_code=False)
    if (tokenizer.__class__.__name__ != "ErgoTokenizer" or len(tokenizer) != 262144
            or hashlib.sha256(tokenizer.chat_template.encode()).hexdigest() != TEMPLATE_SHA256):
        raise ValueError("Ergo vocabulary, tokenizer class or chat template differs from the source")
    return tokenizer


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source", type=Path, required=True)
    p.add_argument("--panel", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    tokenizer = native_tokenizer(args.source)
    manifest = prepare_panel_corpus(
        args.source, args.panel, args.output, source_repo=SOURCE_REPO, source_revision=SOURCE_REVISION,
        panel_revision=V3_PANEL.revision, tokenizer=tokenizer, full=True, long_context_mode="windowed",
        heldout_length_witness=LENGTH_WITNESS,
        chat_kwargs=dict(enable_thinking=True, date_string="2026-12-02", tokenize=True,
                         add_generation_prompt=True, return_dict=False, padding=False, truncation=False),
    )
    for split, data in manifest["splits"].items():
        print(json.dumps({"split": split, "records": data["count"], "tokens": data["tokens"]}))


if __name__ == "__main__":
    main()
