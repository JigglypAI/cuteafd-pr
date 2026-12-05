"""CPU unit tests for Ergo fail-closed orchestration-upgrade continuation lineage."""
from __future__ import annotations

from contextlib import contextmanager
from copy import deepcopy
import hashlib
import json
import os
from pathlib import Path
import struct
import subprocess
import sys
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ergo import (
    down_qualification,
    experts,
    finish,
    finish_job,
    lineage,
    provenance,
    recipe,
    run as ergo_run,
    transfer,
)
from ernie55_flash.identity import digest
from kimi_k3.uniform_k2.storage import assemble_shard, atomic_json, read_header, sha256_file
from test_hy4_mc_export import packed as make_packed


QUANT = Path(transfer.__file__).resolve().parents[1]
FIXTURE_SAFETENSORS = QUANT.parent / "rust/crates/cuteafd-daemon/src/families/muse_spark/fixtures/model.safetensors"


def _make_identity(*, code_overrides=None, fork_rev=None, ext_sha=None, down_qual_sha=None):
    code = {path: hashlib.sha256(f"parent:{path}".encode()).hexdigest() for path in sorted(lineage.IMMUTABLE_NUMERICAL_FILES)}
    code["quantization/ergo/run.py"] = hashlib.sha256(b"run-v1").hexdigest()
    code["quantization/ergo/dataflow.py"] = hashlib.sha256(b"dataflow-v1").hexdigest()
    code["quantization/ergo/experts.py"] = hashlib.sha256(b"experts-v1").hexdigest()
    code["quantization/ergo/run-maxq.sh"] = hashlib.sha256(b"run-maxq-v1").hexdigest()
    if code_overrides:
        code.update(code_overrides)
    rev = fork_rev or "41ef32ac0fe9206dc5e6cca729815931846fe3cc"
    return dict(
        source_repo=recipe.SOURCE_REPO,
        source_revision=recipe.SOURCE_REVISION,
        corpus_sha256=ergo_run.CORPUS_SHA,
        dataset={"repo_id": "test/panel", "revision": "abc123"},
        components={"agentic": {"tokens": 100}, "exl3_standard": {"tokens": 200}, "long_context": {"tokens": 300}},
        component_order=["agentic", "exl3_standard", "long_context"],
        contract="v3",
        splits={"calibration": {"count": 2, "tokens": 16, "token_stream_sha256": "1" * 64}},
        code=code,
        gptqmodel={
            "repository": "https://github.com/tpurtell/GPTQModel.git",
            "revision": rev,
            "source_tree_sha256": "2" * 64,
        },
        extension={
            "library": "exl3.so",
            "sha256": ext_sha or ("3" * 64),
            "fork": rev,
            "torch": "2.14.1+cu130",
            "cuda": "13.0",
            "architecture": "12.0",
        },
        reference={"model.py": "4" * 64},
        preflight_sha256="5" * 64,
        down_qualification_sha256=down_qual_sha or ("6" * 64),
        software={"torch": "2.14.1+cu130", "cuda": "13.0", "gpu": "NVIDIA RTX PRO 6000"},
        seed=787,
        sigma_reg=0.025,
        codebook="mul1",
        codebook_multiplier=0x83DCD12D,
        down_objective=dict(
            routed_calibration="native-route-gamma-times-inverse-native-rms",
            shared_calibration="unit-route-times-inverse-native-rms",
            routed_heldout=recipe.DOWN_GATE,
            shared_heldout="native-shared-post-rmsnorm",
            raw_nmse="diagnostic",
            limits={"4": 0.01, "6": 0.001, "8": 0.0001},
        ),
        upstream_activations="k8-compact",
        core_bits=[8, 6],
        expert_bits=4,
    )


def _write_diagnosis(path: Path, prior_attempt: dict, identity_key: str, *, extra=None) -> Path:
    diag = {
        "identity_sha256": identity_key,
        "failure_sha256": digest(prior_attempt),
        "cause": "WSL2 WDDM 0-free-VRAM stall in _watch_residual_spill",
        "resolution": "Apply #305 runner hardening and continue from L4 208/256",
    }
    if extra:
        diag.update(extra)
    atomic_json(path, diag)
    return path


@pytest.fixture
def operands():
    path = Path(__file__).resolve().parents[2] / "native/tests/fixtures/fp8_load_quant.bin"
    with path.open("rb") as stream:
        magic, cases, layout, _rule, rows, cols = struct.unpack("<4s5I", stream.read(24))
        assert magic == b"LQF1" and cases and (layout, rows, cols) == (0, 256, 384)
        data = torch.frombuffer(bytearray(stream.read(2 * rows * cols)), dtype=torch.bfloat16).reshape(rows, cols)
    return (data[:128, 128:256].float() * 1024).bfloat16().contiguous()


@contextmanager
def _loopback_remote(action, checkout, root):
    command = transfer.peer_command(action, checkout.parent, root)
    command[command.index("python3")] = sys.executable
    with subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE) as proc:
        try:
            yield proc.stdin, proc.stdout
            proc.stdin.close()
            assert not proc.stdout.read() and proc.wait() == 0
        finally:
            if proc.poll() is None:
                proc.kill()


def _make_writer_dir(directory: Path, prod_identity: dict, group_specs: dict[str, list[tuple[str, str]]]):
    """Build a realistic DirectMCWriter directory on disk with sealed shards & receipts."""
    directory.mkdir(parents=True, exist_ok=True)
    wid = lineage.writer_identity(prod_identity)
    groups = {}
    for label, tensors in group_specs.items():
        group = dict(complete=True, shards=[], specs={"shared": {}}, sizes={"shared": {}})
        for idx, (pub_name, src_name) in enumerate(tensors, 1):
            filename = f"shared-{label}-{idx:04d}.safetensors"
            target = directory / filename
            receipt = assemble_shard({pub_name: (FIXTURE_SAFETENSORS, src_name)}, target)
            receipt.update(identity=dict(producer=wid, group=label, kind="shared"), tensors=[pub_name])
            atomic_json(str(target) + ".receipt.json", receipt)
            row = read_header(target)[0][pub_name]
            group["shards"].append(dict(filename=filename, kind="shared", names=[pub_name], receipt=receipt))
            group["specs"]["shared"][pub_name] = [row["dtype"], row["shape"]]
            group["sizes"]["shared"][pub_name] = row["data_offsets"][1] - row["data_offsets"][0]
        groups[label] = group
    state = dict(
        schema="cuteafd-direct-mc-writer-v1",
        identity=wid,
        source_snapshot="/snapshot/ergo",
        source_inventory={"reviewed": True},
        shard_target=2_000_000_000,
        groups=groups,
    )
    state_path = directory / "direct-write-state.json"
    atomic_json(state_path, state)
    return SimpleNamespace(output=directory, state=state, state_path=state_path, identity=wid)


def test_mismatched_identity_without_continuation_flag_fails_closed(tmp_path):
    parent = _make_identity()
    child = _make_identity(code_overrides={"quantization/ergo/run.py": hashlib.sha256(b"run-v2").hexdigest()})
    parent_key = digest(parent)

    args_parent = SimpleNamespace(root=tmp_path, diagnosis=None, resume_from_identity=None)
    with pytest.raises(RuntimeError, match="interrupted"):
        with ergo_run.session(args_parent, parent):
            raise RuntimeError("interrupted")

    prior = json.loads((tmp_path / "attempt.json").read_text())
    diag_path = _write_diagnosis(tmp_path / "diag.json", prior, parent_key)
    identity_before = (tmp_path / "identity.json").read_bytes()

    # Without --resume-from-identity, mismatched child identity MUST fail closed even with --diagnosis!
    args_child_no_flag = SimpleNamespace(root=tmp_path, diagnosis=diag_path, resume_from_identity=None)
    with pytest.raises(ValueError, match="refusing to resume after producer identity changed"):
        with ergo_run.session(args_child_no_flag, child):
            pass

    assert (tmp_path / "identity.json").read_bytes() == identity_before
    assert not (tmp_path / "lineage.json").exists()


def test_orchestration_upgrade_fails_closed_on_invalid_inputs(tmp_path):
    parent = _make_identity()
    child = _make_identity(code_overrides={"quantization/ergo/run.py": hashlib.sha256(b"run-v2").hexdigest()})
    parent_key = digest(parent)
    child_key = digest(child)

    # Empty root with --resume-from-identity fails closed.
    empty = tmp_path / "empty"
    with pytest.raises(ValueError, match="existing production root"):
        with ergo_run.session(SimpleNamespace(root=empty, diagnosis=None, resume_from_identity=parent_key), child):
            pass

    run_root = tmp_path / "run"
    with pytest.raises(RuntimeError, match="stall"):
        with ergo_run.session(SimpleNamespace(root=run_root, diagnosis=None), parent):
            raise RuntimeError("stall")
    prior = json.loads((run_root / "attempt.json").read_text())
    diag_ok = _write_diagnosis(tmp_path / "diag-ok.json", prior, parent_key)

    # Missing diagnosis fails closed.
    with pytest.raises(ValueError, match="requires --diagnosis"):
        with ergo_run.session(SimpleNamespace(root=run_root, diagnosis=None, resume_from_identity=parent_key), child):
            pass

    # Wrong --resume-from-identity digest fails closed.
    with pytest.raises(ValueError, match="differs from the active recorded identity"):
        with ergo_run.session(SimpleNamespace(root=run_root, diagnosis=diag_ok, resume_from_identity="f" * 64), child):
            pass

    # Passing --resume-from-identity with unchanged identity fails closed.
    with pytest.raises(ValueError, match="matches the active identity"):
        with ergo_run.session(SimpleNamespace(root=run_root, diagnosis=diag_ok, resume_from_identity=parent_key), parent):
            pass

    # Wrong target_identity_sha256 inside diagnosis fails closed.
    diag_bad_target = _write_diagnosis(
        tmp_path / "diag-bad-target.json", prior, parent_key, extra={"target_identity_sha256": "0" * 64}
    )
    with pytest.raises(ValueError, match="target_identity_sha256"):
        with ergo_run.session(SimpleNamespace(root=run_root, diagnosis=diag_bad_target, resume_from_identity=parent_key), child):
            pass

    # Changed corpus, source_revision, core_bits, or immutable numerical file fails closed.
    bad_variants = [
        ("corpus_sha256", "a" * 64, "source, corpus, recipe"),
        ("source_revision", "0" * 40, "source revision"),
        ("core_bits", [8, 4], "bitwidth"),
        ("seed", 999, "source, corpus, recipe"),
    ]
    for field, bad_val, pattern in bad_variants:
        bad_child = deepcopy(child)
        bad_child[field] = bad_val
        with pytest.raises(ValueError, match=pattern):
            with ergo_run.session(SimpleNamespace(root=run_root, diagnosis=diag_ok, resume_from_identity=parent_key), bad_child):
                pass

    bad_math_child = _make_identity(
        code_overrides={"quantization/ergo/hessian.py": hashlib.sha256(b"mutated-hessian").hexdigest()}
    )
    with pytest.raises(ValueError, match="immutable numerical file: quantization/ergo/hessian.py"):
        with ergo_run.session(SimpleNamespace(root=run_root, diagnosis=diag_ok, resume_from_identity=parent_key), bad_math_child):
            pass

    assert not (run_root / "lineage.json").exists()

    # Valid upgrade succeeds, and subsequent attempt to downgrade back to parent fails closed!
    with ergo_run.session(SimpleNamespace(root=run_root, diagnosis=diag_ok, resume_from_identity=parent_key), child):
        pass
    assert (run_root / "lineage.json").is_file()
    loaded = lineage.load_lineage(run_root)
    assert loaded.root_key == parent_key and loaded.active_key == child_key

    with pytest.raises(ValueError, match="refusing to resume after producer identity changed"):
        with ergo_run.session(SimpleNamespace(root=run_root, diagnosis=None, resume_from_identity=None), parent):
            pass


def test_mid_layer_resume_preserves_parent_stages_acks_and_validates_end_to_end(operands, tmp_path, monkeypatch):
    parent = _make_identity()
    child = _make_identity(
        code_overrides={
            "quantization/ergo/run.py": hashlib.sha256(b"run-305").hexdigest(),
            "quantization/ergo/dataflow.py": hashlib.sha256(b"dataflow-305").hexdigest(),
            "quantization/ergo/experts.py": hashlib.sha256(b"experts-305").hexdigest(),
            "quantization/ergo/run-maxq.sh": hashlib.sha256(b"run-maxq-305").hexdigest(),
            "quantization/ergo/lineage.py": hashlib.sha256(b"lineage-305").hexdigest(),
        }
    )
    parent_key = digest(parent)
    child_key = digest(child)

    run_root = tmp_path / "run"
    remote_root = tmp_path / "raptor-stage"
    monkeypatch.setattr(transfer, "remote", _loopback_remote)

    # --- Phase 1: Interrupted mid-layer run under parent identity P ---
    with pytest.raises(RuntimeError, match="simulated WDDM stall at L4"):
        with ergo_run.session(SimpleNamespace(root=run_root, diagnosis=None), parent):
            atomic_json(
                run_root / "frontier.json",
                dict(phase="layers", next_layer=4, stage="boundary-004", identity_sha256=parent_key, retire=[]),
            )
            (run_root / "events.jsonl").write_text(
                json.dumps({"event": "layer_started", "layer": 4, "identity_sha256": parent_key}) + "\n"
            )
            # Commit L4 expert group 0 (experts 0..7) under parent identity P.
            parent_stages = lineage.ErgoStages(run_root / "stages", parent_key)
            native = torch.cat((operands, operands.T), dim=1)
            g0_records, g0_metrics = [], []
            for e in range(experts.GROUP_SIZE):
                names = experts.module_names(4, e)
                vals = {}
                for name, mat in zip(names, (native, native.T.contiguous()), strict=True):
                    geom = dict(in_features=mat.shape[0], out_features=mat.shape[1],
                                stored_out_features=mat.shape[1], codebook="mul1")
                    vals.update(make_packed(name, geom, 4))
                    g0_metrics.append(dict(module=name, bits=4, heldout_passed=True, heldout_nmse=0.002))
                g0_records.append((e, vals))
            parent_stages.write_batches(
                "ergo-l04-experts-000", g0_records, {"metrics": g0_metrics},
                segment_batches=experts.GROUP_SIZE, segment_bytes=256 << 20,
            )
            raise RuntimeError("simulated WDDM stall at L4")

    # Seal & push L0 and L4 experts 000-008 to loopback raptor under parent writer identity W_P.
    w_l0 = _make_writer_dir(
        run_root / "writers" / "layer-000",
        parent,
        {"layer-000": [("l0.norm.weight", "model.language_model.norm.weight")]},
    )
    w_l4_parent = _make_writer_dir(
        run_root / "writers" / "layer-004",
        parent,
        {"layer-004-experts-000-008": [("l4.e0.weight", "model.language_model.layers.0.input_layernorm.weight")]},
    )
    l0_seal = transfer.push_group(w_l0, "layer-000", remote_checkout=QUANT, remote_root=remote_root)
    l4_g0_seal = transfer.push_group(w_l4_parent, "layer-004-experts-000-008", remote_checkout=QUANT, remote_root=remote_root)

    # Snapshot immutable parent artifacts before continuation.
    parent_identity_bytes = (run_root / "identity.json").read_bytes()
    parent_stage_manifest_bytes = (run_root / "stages/ergo-l04-experts-000/manifest.json").read_bytes()
    parent_writer_state_bytes = (run_root / "writers/layer-004/direct-write-state.json").read_bytes()
    raptor_g0_dir = remote_root / transfer.digest(lineage.writer_identity(parent)) / "layer-004-experts-000-008"
    raptor_g0_ack_bytes = (raptor_g0_dir / "ack.json").read_bytes()

    # --- Phase 2: Explicit orchestration-upgrade continuation under child identity C ---
    prior = json.loads((run_root / "attempt.json").read_text())
    diag_path = _write_diagnosis(
        tmp_path / "diag-305.json",
        prior,
        parent_key,
        extra={"target_identity_sha256": child_key},
    )
    args_child = SimpleNamespace(
        root=run_root,
        diagnosis=diag_path,
        resume_from_identity=parent_key,
        remote_root=remote_root,
        remote_checkout=QUANT,
    )

    encoded_experts = []
    with ergo_run.session(args_child, child):
        # Verify lineage.json recorded and parent identity.json stayed byte-identical.
        assert (run_root / "identity.json").read_bytes() == parent_identity_bytes
        run_lineage = lineage.load_lineage(run_root)
        assert run_lineage is not None
        assert run_lineage.root_key == parent_key and run_lineage.active_key == child_key
        assert run_lineage.accepted_keys == frozenset((parent_key, child_key))

        # Verify Wavefront.cleanup accepts parent frontier without rewriting it prematurely.
        wave = ergo_run.Wavefront.__new__(ergo_run.Wavefront)
        wave.args = args_child
        wave.identity = child
        wave.key = child_key
        wave.lineage = run_lineage
        wave.accepted_identities = run_lineage.accepted_keys
        wave.frontier = run_root / "frontier.json"
        wave.stages = lineage.ErgoStages(run_root / "stages", child_key, predecessor_identities=run_lineage.predecessor_keys)
        wave.cleanup(json.loads(wave.frontier.read_text()))

        # Run fit_experts over 16 experts (0..7 committed under P, 8..15 uncommitted -> fit under C).
        native = torch.cat((operands, operands.T), dim=1)
        up = native.repeat(experts.GROUP_SIZE * 2, 1, 1)
        mlp = SimpleNamespace(experts=SimpleNamespace(
            up_proj=up,
            down_proj=up.transpose(1, 2).contiguous(),
            post_expert_norm=SimpleNamespace(weight=up[:, 0, :], eps=1e-12),
        ))

        def encode_only_new(expert, names):
            encoded_experts.append(expert)
            vals, ms = {}, []
            for name, mat in zip(names, (mlp.experts.up_proj[expert], mlp.experts.down_proj[expert]), strict=True):
                geom = dict(in_features=mat.shape[0], out_features=mat.shape[1],
                            stored_out_features=mat.shape[1], codebook="mul1")
                vals.update(make_packed(name, geom, 4))
                ms.append(dict(module=name, bits=4, heldout_passed=True, heldout_nmse=0.003))
            return vals, ms

        fitter = Mock()
        fitter.return_value.encode.side_effect = encode_only_new
        monkeypatch.setattr(experts, "ExpertFit", fitter)

        # Build continuation writer for L4 (predecessor writers/layer-004 under W_P + new writers/layer-004.lineage-<C[:12]> under W_C).
        w_l4_child = _make_writer_dir(
            run_root / "writers" / f"layer-004.lineage-{child_key[:12]}",
            child,
            {
                "layer-004-experts-008-016": [("l4.e8.weight", "model.language_model.norm.weight")],
                "layer-004": [("l4.core.weight", "model.language_model.layers.0.input_layernorm.weight")],
            },
        )
        # Re-open predecessor writer cleanly without touching its bytes.
        w_l4_pred_reopened = SimpleNamespace(
            output=w_l4_parent.output,
            state=json.loads(w_l4_parent.state_path.read_text()),
            state_path=w_l4_parent.state_path,
            identity=w_l4_parent.identity,
        )
        lw = ergo_run._LineageWriter(w_l4_child, [w_l4_pred_reopened])
        build_calls = []

        def on_group(layer_id, start, stop, refs, metrics):
            lbl = f"layer-{layer_id:03d}-experts-{start:03d}-{stop:03d}"
            wave.send(lw, lbl, lambda lbl=lbl: build_calls.append(lbl))

        stages_done = experts.fit_experts(
            4, mlp, None, None, wave.stages, on_group,
            expert_source=lambda e: (up[e], up[e].T.contiguous()),
            workers=1, async_commit=False,
        )
        assert stages_done == ["ergo-l04-experts-000", "ergo-l04-experts-008"]
        # Experts 0..7 were checksum-verified and NEVER refitted; only 8..15 ran!
        assert encoded_experts == list(range(8, 16))
        assert build_calls == []
        # Push L4 core block under C and outer under C.
        wave.send(lw, "layer-004", lambda: (_ for _ in ()).throw(AssertionError("already built")))
        w_outer = _make_writer_dir(
            run_root / "writers" / "outer",
            child,
            {"outer": [("outer.norm.weight", "model.language_model.norm.weight")]},
        )
        wave.send(w_outer, "outer", lambda: (_ for _ in ()).throw(AssertionError("already built")))

        # Check stage manifests: group 0 stays P untouched, group 1 is sealed under C!
        assert (run_root / "stages/ergo-l04-experts-000/manifest.json").read_bytes() == parent_stage_manifest_bytes
        assert json.loads((run_root / "stages/ergo-l04-experts-008/manifest.json").read_text())["identity"] == child_key
        assert (run_root / "writers/layer-004/direct-write-state.json").read_bytes() == parent_writer_state_bytes
        assert (raptor_g0_dir / "ack.json").read_bytes() == raptor_g0_ack_bytes

        # Retire scratch stages and commit final encoded frontier & completion marker under C.
        wave.stages.retire(*stages_done)
        atomic_json(
            run_root / "frontier.json",
            dict(phase="encoded", next_layer=recipe.LAYERS, stage=None, identity_sha256=child_key, retire=[]),
        )
        atomic_json(
            run_root / "encoding-complete.json",
            dict(
                status="passed",
                identity_sha256=child_key,
                source_revision=recipe.SOURCE_REVISION,
                layers=recipe.LAYERS,
                encode_operations=32770,
                completed_at=ergo_run.now(),
            ),
        )

    # --- Phase 3: End-to-end completion validation, combine_writers, restore_groups, provenance & cleanup ---
    # 1. validate_completion passes whether called with parent or child identity (events span both P and C).
    assert finish.validate_completion(run_root, child)["encode_operations"] == 32770
    assert finish.validate_completion(run_root, parent)["encode_operations"] == 32770

    # 2. finish_job.wait passes cleanly on the lineage-completed root.
    monkeypatch.setattr(finish_job, "producer_state", lambda _: "stopped")
    finish_job.wait(run_root, "producer.service")

    # 3. combine_writers validates all blocks across W_P (layer-000, layer-004) and W_C (layer-004.lineage-*, outer).
    run_lineage = lineage.load_lineage(run_root)
    monkeypatch.setattr(finish, "BLOCKS", ["layer-000", "layer-004", "outer"])
    all_groups_expected = {
        "layer-000",
        "layer-004-experts-000-008",
        "layer-004-experts-008-016",
        "layer-004",
        "outer",
    }
    expected_payload = sum(
        s["receipt"]["payload_bytes"]
        for w in (w_l0, w_l4_parent, w_l4_child, w_outer)
        for g in w.state["groups"].values()
        for s in g["shards"]
    )
    rolling = SimpleNamespace(
        identity=lineage.writer_identity(parent),
        state=deepcopy(w_l0.state),
        header=SimpleNamespace(audit={"package_payload_bytes": expected_payload}),
    )
    finish.combine_writers(run_root, rolling, run_lineage=run_lineage)
    assert set(rolling.state["groups"]) == all_groups_expected

    # 4. restore_groups fetches shards cleanly from BOTH remote_root/<digest(W_P)> AND remote_root/<digest(W_C)>!
    dest_dir = tmp_path / "restored-package"
    dest_dir.mkdir()
    dest_writer = SimpleNamespace(
        output=dest_dir,
        identity=lineage.writer_identity(child),
        state=dict(groups=deepcopy(rolling.state["groups"])),
        state_path=dest_dir / "direct-write-state.json",
    )
    transfer.restore_groups(
        dest_writer,
        remote_checkout=QUANT,
        remote_root=remote_root,
        allowed_identities=run_lineage.writer_identity_list,
    )
    for label, group in dest_writer.state["groups"].items():
        for shard in group["shards"]:
            restored_file = dest_dir / shard["filename"]
            assert restored_file.is_file()
            assert sha256_file(restored_file) == shard["receipt"]["sha256"]

    # 5. clean_groups retires staged payloads across BOTH W_P and W_C directories on raptor!
    pub_files = {
        shard["filename"]: dict(
            sha256=shard["receipt"]["sha256"],
            hub_oid=shard["receipt"]["sha256"],
            bytes=shard["receipt"]["file_identity"]["bytes"],
        )
        for group in dest_writer.state["groups"].values()
        for shard in group["shards"]
    }
    publication = dict(
        schema="cuteafd-ergo-publication-complete-v1",
        status="passed",
        identity=lineage.writer_identity(child),
        lineage_identities=run_lineage.writer_identity_list,
        repo_id=transfer.TARGET_REPO,
        revision="b" * 40,
        files=pub_files,
        manifest_sha256=transfer.manifest_digest(pub_files),
    )
    placed = dict(
        schema="cuteafd-ergo-handoff-complete-v2",
        status="passed",
        one_fabric_copy_per_file=True,
        identity={k: publication[k] for k in ("repo_id", "revision", "manifest_sha256")},
    )
    transfer.clean_groups(remote_root, publication, placed)
    for wid in run_lineage.writer_identity_list:
        run_dir = remote_root / transfer.digest(wid)
        assert (run_dir / "retirement.json").is_file()
        for grp_dir in run_dir.iterdir():
            if grp_dir.is_dir():
                assert {p.name for p in grp_dir.iterdir()} == {"group.json", "ack.json"}

    # 6. provenance.capture & verify bind the lineage + active identity C and refuse old P!
    checkout = tmp_path / "checkout"
    checkout.mkdir()
    subprocess.run(["git", "init", "-q", str(checkout)], check=True)
    repo_src = Path(__file__).resolve().parents[2]
    for rel in ("quantization/ergo/run.py", "quantization/ergo/transfer.py",
                "quantization/ergo/export.py", "quantization/mc_package.py"):
        dst = checkout / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_bytes((repo_src / rel).read_bytes())
    subprocess.run(["git", "-C", str(checkout), "add", "."], check=True)
    subprocess.run(["git", "-C", str(checkout), "-c", "user.name=Test", "-c", "user.email=test@localhost",
                    "commit", "-qm", "Producer snapshot"], check=True)
    rev = subprocess.check_output(["git", "-C", str(checkout), "rev-parse", "HEAD"], text=True).strip()
    attest = provenance.capture(checkout, run_root, rev, child_key)
    assert attest["root_identity_sha256"] == parent_key
    assert attest["identity_sha256"] == child_key
    assert attest["lineage_file_sha256"] == sha256_file(run_root / "lineage.json")
    att_file = tmp_path / "attest.json"
    att_file.write_text(json.dumps(attest))
    provenance.verify(checkout, run_root, att_file, sha256_file(att_file), child_key)
    with pytest.raises(ValueError, match="frozen producer"):
        provenance.capture(checkout, run_root, rev, parent_key)


def test_tampered_parent_stage_checksum_and_events_and_lineage_fail_closed(operands, tmp_path):
    parent = _make_identity()
    child = _make_identity(code_overrides={"quantization/ergo/run.py": hashlib.sha256(b"run-v2").hexdigest()})
    parent_key, child_key = digest(parent), digest(child)

    # 1. Tampered parent stage payload (preserving exact size + mtime_ns!) MUST fail ErgoStages.load!
    parent_stages = lineage.ErgoStages(tmp_path / "stages", parent_key)
    parent_stages.write_batches("ergo-l04-experts-000", [(0, {"w": operands[:4, :4].contiguous()})], {"metrics": []})
    seg = tmp_path / "stages/ergo-l04-experts-000/segment-00000.bin"
    orig_bytes = bytearray(seg.read_bytes())
    st = seg.stat()
    orig_bytes[-1] ^= 0xFF
    seg.write_bytes(bytes(orig_bytes))
    os.utime(seg, ns=(st.st_atime_ns, st.st_mtime_ns))

    child_stages = lineage.ErgoStages(tmp_path / "stages", child_key, predecessor_identities={parent_key})
    with pytest.raises(ValueError, match="checksum differs"):
        child_stages.load("ergo-l04-experts-000", checksum=False)
    with pytest.raises(ValueError, match="checksum differs"):
        child_stages.load("ergo-l04-experts-000", checksum=True)

    # 2. Foreign event in events.jsonl fails validate_completion.
    run_root = tmp_path / "run"
    with pytest.raises(RuntimeError):
        with ergo_run.session(SimpleNamespace(root=run_root, diagnosis=None), parent):
            raise RuntimeError("boom")
    prior = json.loads((run_root / "attempt.json").read_text())
    diag = _write_diagnosis(tmp_path / "diag.json", prior, parent_key)
    with ergo_run.session(SimpleNamespace(root=run_root, diagnosis=diag, resume_from_identity=parent_key), child):
        (run_root / "stages").mkdir(exist_ok=True)
        atomic_json(run_root / "frontier.json", dict(phase="encoded", next_layer=64, stage=None, retire=[], identity_sha256=child_key))
        atomic_json(run_root / "encoding-complete.json", dict(status="passed", source_revision=recipe.SOURCE_REVISION,
                                                              layers=64, encode_operations=32770, identity_sha256=child_key))
    finish.validate_completion(run_root, child)
    with (run_root / "events.jsonl").open("a") as f:
        f.write(json.dumps({"event": "spoof", "identity_sha256": "e" * 64}) + "\n")
    with pytest.raises(ValueError, match="unattested producer identity"):
        finish.validate_completion(run_root, child)

    # 3. Tampered lineage.json fails load_lineage and validate_completion.
    (run_root / "events.jsonl").unlink()
    bad_lineage = json.loads((run_root / "lineage.json").read_text())
    bad_lineage["transitions"][0]["diagnosis"]["cause"] = "   "
    atomic_json(run_root / "lineage.json", bad_lineage)
    with pytest.raises(ValueError, match="does not bind parent failure"):
        lineage.load_lineage(run_root)

    # 4. Foreign writer directory under writers/ fails combine_writers closed.
    writers_root = tmp_path / "foreign-writers-run"
    w_outer = _make_writer_dir(
        writers_root / "writers" / "outer",
        parent,
        {"outer": [("outer.norm.weight", "model.language_model.norm.weight")]},
    )
    for s in w_outer.state["groups"]["outer"]["shards"]:
        (w_outer.output / s["filename"]).unlink()
    (writers_root / "writers" / "stray-dir").mkdir()
    rolling = SimpleNamespace(
        identity=w_outer.identity,
        state=deepcopy(w_outer.state),
        header=SimpleNamespace(audit={"package_payload_bytes": sum(
            s["receipt"]["payload_bytes"] for s in w_outer.state["groups"]["outer"]["shards"]
        )}),
    )
    orig_blocks = finish.BLOCKS
    try:
        finish.BLOCKS = ["outer"]
        with pytest.raises(ValueError, match="foreign writer directory"):
            finish.combine_writers(writers_root, rolling)
    finally:
        finish.BLOCKS = orig_blocks


def test_same_identity_resume_after_upgrade_and_crash_window_recovery(tmp_path):
    parent = _make_identity()
    child = _make_identity(code_overrides={"quantization/ergo/run.py": hashlib.sha256(b"run-v2").hexdigest()})
    parent_key, child_key = digest(parent), digest(child)

    run_root = tmp_path / "run"
    with pytest.raises(RuntimeError):
        with ergo_run.session(SimpleNamespace(root=run_root, diagnosis=None), parent):
            raise RuntimeError("stop-1")
    prior1 = json.loads((run_root / "attempt.json").read_text())
    diag1 = _write_diagnosis(tmp_path / "diag1.json", prior1, parent_key)

    # Simulate crash right after lineage.json is committed and BEFORE attempt.json is updated to C.
    lineage.record_transition(
        run_root,
        parent_identity=parent,
        child_identity=child,
        prior_attempt=prior1,
        diagnosis_path=diag1,
        diagnosis=json.loads(diag1.read_text()),
    )
    # Resuming under C (no --resume-from-identity needed because lineage.json already committed P->C) recovers cleanly!
    with pytest.raises(RuntimeError):
        with ergo_run.session(SimpleNamespace(root=run_root, diagnosis=None, resume_from_identity=None), child):
            assert json.loads((run_root / "attempt.json").read_text())["identity_sha256"] == child_key
            raise RuntimeError("transient-ssh-drop")

    # Attempt 3: same-identity resume under C requires diagnosis bound to C's failed attempt!
    prior2 = json.loads((run_root / "attempt.json").read_text())
    assert prior2["identity_sha256"] == child_key and prior2["status"] == "failed"
    with pytest.raises(ValueError, match="resume needs the root cause"):
        with ergo_run.session(SimpleNamespace(root=run_root, diagnosis=None, resume_from_identity=None), child):
            pass
    diag2 = _write_diagnosis(tmp_path / "diag2.json", prior2, child_key)
    with ergo_run.session(SimpleNamespace(root=run_root, diagnosis=diag2, resume_from_identity=None), child):
        pass
    assert json.loads((run_root / "attempt.json").read_text())["status"] == "closed"


def test_down_qualification_upgrade_reuses_parent_only_for_orchestration_only_changes(tmp_path, monkeypatch):
    parent = _make_identity()
    child = _make_identity(code_overrides={"quantization/ergo/run.py": hashlib.sha256(b"run-305").hexdigest()})
    parent_key = digest(parent)

    run_root = tmp_path / "run"
    run_root.mkdir()
    atomic_json(run_root / "identity.json", parent)

    parent_rev = "93f6148acba53a6ddf7c145ba7703e3410d84a30"
    ext_receipt_sha = "7" * 64
    receipt_path = tmp_path / "down-qualification.json"
    receipt_doc = {
        "schema": down_qualification.SCHEMA,
        "status": "passed",
        "binding": {
            "producer_revision": parent_rev,
            "code_sha256": down_qualification.digest(parent["code"]),
            "fork": parent["gptqmodel"],
            "extension": parent["extension"],
            "extension_receipt_sha256": ext_receipt_sha,
            "software": parent["software"],
            "source_repo": recipe.SOURCE_REPO,
            "source_revision": recipe.SOURCE_REVISION,
        },
    }
    atomic_json(receipt_path, receipt_doc)
    receipt_sha = sha256_file(receipt_path)
    parent["down_qualification_sha256"] = receipt_sha
    child["down_qualification_sha256"] = receipt_sha
    atomic_json(run_root / "identity.json", parent)
    parent_key = digest(parent)

    current_bound = dict(
        receipt_doc["binding"],
        producer_revision="1" * 40,
        code_sha256=down_qualification.digest(child["code"]),
    )

    validated_bindings = []

    def _fake_validate(path, expected_sha, expected_binding, *, norm_eps):
        assert path == receipt_path and expected_sha == receipt_sha and norm_eps == 1e-12
        assert expected_binding == receipt_doc["binding"]
        validated_bindings.append(expected_binding)
        return expected_sha

    monkeypatch.setattr(down_qualification, "validate_receipt", _fake_validate)

    # 1. Orchestration-only change with matching fork/extension/math files succeeds!
    out = lineage.validate_orchestration_upgrade_qualification(
        root=run_root,
        resume_from_identity=parent_key,
        receipt_path=receipt_path,
        expected_sha=receipt_sha,
        current_bound=current_bound,
        current_code=child["code"],
        current_fork=child["gptqmodel"],
        current_extension=child["extension"],
        norm_eps=1e-12,
    )
    assert out == receipt_sha and len(validated_bindings) == 1

    # 2. Upgraded extension/fork without fresh receipt MUST fail closed!
    upgraded_ext = dict(child["extension"], sha256="9" * 64)
    with pytest.raises(ValueError, match="re-run ergo.down_qualification"):
        lineage.validate_orchestration_upgrade_qualification(
            root=run_root,
            resume_from_identity=parent_key,
            receipt_path=receipt_path,
            expected_sha=receipt_sha,
            current_bound=current_bound,
            current_code=child["code"],
            current_fork=child["gptqmodel"],
            current_extension=upgraded_ext,
            norm_eps=1e-12,
        )

    # 3. Modified immutable numerical file MUST fail closed!
    bad_code = dict(child["code"], **{"quantization/ergo/recipe.py": "8" * 64})
    with pytest.raises(ValueError, match="immutable numerical file"):
        lineage.validate_orchestration_upgrade_qualification(
            root=run_root,
            resume_from_identity=parent_key,
            receipt_path=receipt_path,
            expected_sha=receipt_sha,
            current_bound=current_bound,
            current_code=bad_code,
            current_fork=child["gptqmodel"],
            current_extension=child["extension"],
            norm_eps=1e-12,
        )

    # 4. Same-identity resume (Attempt 3) with lineage.json already committed ALSO passes!
    prior = dict(identity_sha256=parent_key, started_at="2026-12-05T00:00:00Z", id="a1", status="failed")
    diag = _write_diagnosis(tmp_path / "diag.json", prior, parent_key)
    lineage.record_transition(
        run_root,
        parent_identity=parent,
        child_identity=child,
        prior_attempt=prior,
        diagnosis_path=diag,
        diagnosis=json.loads(diag.read_text()),
    )
    out2 = lineage.validate_orchestration_upgrade_qualification(
        root=run_root,
        resume_from_identity=None,
        receipt_path=receipt_path,
        expected_sha=receipt_sha,
        current_bound=current_bound,
        current_code=child["code"],
        current_fork=child["gptqmodel"],
        current_extension=child["extension"],
        norm_eps=1e-12,
    )
    assert out2 == receipt_sha and len(validated_bindings) == 2
