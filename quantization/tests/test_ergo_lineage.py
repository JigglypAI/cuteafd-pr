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
from ernie55_flash.identity import committed_files, digest
from kimi_k3.uniform_k2.storage import assemble_shard, atomic_json, read_header, sha256_file
from test_hy4_mc_export import packed as make_packed


QUANT = Path(transfer.__file__).resolve().parents[1]
FIXTURE_SAFETENSORS = QUANT.parent / "rust/crates/cuteafd-daemon/src/families/muse_spark/fixtures/model.safetensors"


def _make_fork_lock(*, rev: str | None = None, tree_sha: str | None = None) -> dict:
    return {
        "schema": 1,
        "repository": lineage.GPTQ_REPOSITORY,
        "revision": rev or "41ef32ac0fe9206dc5e6cca729815931846fe3cc",
        "source_tree_sha256": tree_sha or ("2" * 64),
    }


def _lock_bytes(lock_obj: dict) -> bytes:
    return (json.dumps(lock_obj, indent=2) + "\n").encode()


def _make_identity(
    *,
    code_overrides=None,
    fork_rev=None,
    fork_tree_sha=None,
    ext_sha=None,
    down_qual_sha=None,
    code=None,
):
    fork = _make_fork_lock(rev=fork_rev, tree_sha=fork_tree_sha)
    if code is None:
        code = {
            path: hashlib.sha256(f"parent:{path}".encode()).hexdigest()
            for path in sorted(set(ergo_run.NUMERICAL_FILES))
            if path != "quantization/ergo/lineage.py"
        }
        code["quantization/ergo/run.py"] = hashlib.sha256(b"run-v1").hexdigest()
        code["quantization/ergo/dataflow.py"] = hashlib.sha256(b"dataflow-v1").hexdigest()
        code["quantization/ergo/experts.py"] = hashlib.sha256(b"experts-v1").hexdigest()
        code["quantization/ergo/run-maxq.sh"] = hashlib.sha256(b"run-maxq-v1").hexdigest()
        code[lineage.GPTQ_LOCK_FILE] = hashlib.sha256(_lock_bytes(fork)).hexdigest()
    else:
        code = dict(code)
    if code_overrides:
        code.update(code_overrides)
    rev = fork["revision"]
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
        gptqmodel=fork,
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


def _build_git_checkout(checkout: Path, files: dict[str, bytes]) -> tuple[str, dict[str, str]]:
    """Create a clean git checkout containing ``files`` and return ``(HEAD, {path: sha256})``."""
    checkout.mkdir(parents=True, exist_ok=True)
    subprocess.run(["git", "init", "-q", str(checkout)], check=True)
    hashes = {}
    for rel, content in sorted(files.items()):
        dst = checkout / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_bytes(content)
        hashes[rel] = hashlib.sha256(content).hexdigest()
    subprocess.run(["git", "-C", str(checkout), "add", "."], check=True)
    subprocess.run(
        ["git", "-C", str(checkout), "-c", "user.name=Test", "-c", "user.email=test@localhost",
         "commit", "-qm", "Producer snapshot"],
        check=True,
    )
    rev = subprocess.check_output(["git", "-C", str(checkout), "rev-parse", "HEAD"], text=True).strip()
    return rev, hashes


def test_mid_layer_resume_preserves_parent_stages_acks_and_validates_end_to_end(operands, tmp_path, monkeypatch):
    parent_files = {
        path: f"parent:{path}\n".encode()
        for path in sorted(set(ergo_run.NUMERICAL_FILES))
        if path != "quantization/ergo/lineage.py"
    }
    parent_files[lineage.GPTQ_LOCK_FILE] = _lock_bytes(_make_fork_lock())
    child_files = dict(
        parent_files,
        **{
            "quantization/ergo/run.py": b"run-305\n",
            "quantization/ergo/dataflow.py": b"dataflow-305\n",
            "quantization/ergo/experts.py": b"experts-305\n",
            "quantization/ergo/run-maxq.sh": b"run-maxq-305\n",
            "quantization/ergo/lineage.py": b"lineage-305\n",
        },
    )
    checkout = tmp_path / "checkout"
    child_rev, child_code_hashes = _build_git_checkout(checkout, child_files)
    parent = _make_identity(code_overrides={p: hashlib.sha256(b).hexdigest() for p, b in parent_files.items()})
    child = _make_identity(code_overrides=child_code_hashes)
    parent_key = digest(parent)
    child_key = digest(child)

    run_root = tmp_path / "run"
    remote_root = tmp_path / "raptor-stage"
    monkeypatch.setattr(transfer, "remote", _loopback_remote)
    monkeypatch.setattr(ergo_run, "_git_head_or_none", lambda _: child_rev)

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

    # 6. provenance.capture & verify bind the lineage + active identity C (code hashes & child_head) and refuse old P!
    attest = provenance.capture(checkout, run_root, child_rev, child_key)
    assert attest["root_identity_sha256"] == parent_key
    assert attest["identity_sha256"] == child_key
    assert attest["lineage_file_sha256"] == sha256_file(run_root / "lineage.json")
    att_file = tmp_path / "attest.json"
    att_file.write_text(json.dumps(attest))
    provenance.verify(checkout, run_root, att_file, sha256_file(att_file), child_key)
    with pytest.raises(ValueError, match="frozen producer"):
        provenance.capture(checkout, run_root, child_rev, parent_key)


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


def test_i1_stateless_writer_dir_recovery_and_fail_closed(tmp_path, monkeypatch):
    parent = _make_identity()
    child = _make_identity(code_overrides={"quantization/ergo/run.py": hashlib.sha256(b"run-v2").hexdigest()})
    parent_key, child_key = digest(parent), digest(child)

    run_root = tmp_path / "run"
    with pytest.raises(RuntimeError):
        with ergo_run.session(SimpleNamespace(root=run_root, diagnosis=None), parent):
            raise RuntimeError("crash-before-state")
    prior = json.loads((run_root / "attempt.json").read_text())
    diag = _write_diagnosis(tmp_path / "diag.json", prior, parent_key)
    with ergo_run.session(SimpleNamespace(root=run_root, diagnosis=diag, resume_from_identity=parent_key), child):
        pass
    run_lineage = lineage.load_lineage(run_root)

    class _FakeDirectMCWriter:
        def __init__(self, output, source, identity):
            self.output = Path(output)
            self.identity = lineage.writer_identity(identity)
            self.output.mkdir(parents=True, exist_ok=True)
            self.state_path = self.output / "direct-write-state.json"
            if self.state_path.exists():
                self.state = json.loads(self.state_path.read_text())
                if self.state["identity"] != self.identity:
                    raise ValueError("direct writer recovery identity differs")
            else:
                if any(self.output.iterdir()):
                    raise ValueError("new direct output directory must be empty")
                self.state = dict(
                    schema="cuteafd-direct-mc-writer-v1",
                    identity=self.identity,
                    source_snapshot="/snapshot/ergo",
                    source_inventory={"reviewed": True},
                    shard_target=2_000_000_000,
                    groups={},
                )
                atomic_json(self.state_path, self.state)

    monkeypatch.setattr(ergo_run, "DirectMCWriter", _FakeDirectMCWriter)
    wave = ergo_run.Wavefront.__new__(ergo_run.Wavefront)
    wave.args = SimpleNamespace(root=run_root)
    wave.identity = child
    wave.key = child_key
    wave.lineage = run_lineage
    wave.source = SimpleNamespace()

    # 1. Primary writer dir created empty before crash -> safely assigned to active writer C.
    empty_primary = run_root / "writers" / "layer-005"
    empty_primary.mkdir(parents=True)
    recovered_primary = wave.writer("layer-005")
    assert isinstance(recovered_primary, _FakeDirectMCWriter)
    assert recovered_primary.output == empty_primary
    assert (empty_primary / "direct-write-state.json").is_file()
    assert json.loads((empty_primary / "direct-write-state.json").read_text())["identity"] == lineage.writer_identity(child)

    # 2. State-less primary dir with unexpected payload/files -> fails closed.
    dirty_primary = run_root / "writers" / "layer-006"
    dirty_primary.mkdir(parents=True)
    (dirty_primary / "shared-layer-006-0001.safetensors").write_bytes(b"stray")
    with pytest.raises(ValueError, match="unexpected files"):
        wave.writer("layer-006")
    assert not (dirty_primary / "direct-write-state.json").exists()

    # 3. Predecessor primary + empty active .lineage-<child[:12]> dir -> safely recovered as lw.current.
    _make_writer_dir(
        run_root / "writers" / "layer-004",
        parent,
        {"layer-004-experts-000-008": [("l4.e0.weight", "model.language_model.norm.weight")]},
    )
    empty_cont = run_root / "writers" / f"layer-004.lineage-{child_key[:12]}"
    empty_cont.mkdir()
    lw = wave.writer("layer-004")
    assert isinstance(lw, ergo_run._LineageWriter)
    assert lw.current.output == empty_cont
    assert (empty_cont / "direct-write-state.json").is_file()
    assert len(lw.predecessors) == 1 and lw.predecessors[0].output == run_root / "writers" / "layer-004"

    # 4. State-less .lineage-<child[:12]> with unexpected file -> fails closed.
    _make_writer_dir(
        run_root / "writers" / "layer-007",
        parent,
        {"layer-007-experts-000-008": [("l7.e0.weight", "model.language_model.norm.weight")]},
    )
    dirty_cont = run_root / "writers" / f"layer-007.lineage-{child_key[:12]}"
    dirty_cont.mkdir()
    (dirty_cont / "orphan.receipt.json").write_text("{}")
    with pytest.raises(ValueError, match="unexpected files"):
        wave.writer("layer-007")
    assert not (dirty_cont / "direct-write-state.json").exists()

    # 5. State-less .lineage-<other> dir (even empty) cannot be assigned to active writer -> fails closed.
    _make_writer_dir(
        run_root / "writers" / "layer-008",
        parent,
        {"layer-008-experts-000-008": [("l8.e0.weight", "model.language_model.norm.weight")]},
    )
    other_short = "0" * 12 if not child_key.startswith("0" * 12) else "f" * 12
    foreign_empty_cont = run_root / "writers" / f"layer-008.lineage-{other_short}"
    foreign_empty_cont.mkdir()
    with pytest.raises(ValueError, match="cannot be assigned to active identity"):
        wave.writer("layer-008")
    assert not (foreign_empty_cont / "direct-write-state.json").exists()

    # 6. State-less primary when a .lineage-* dir also exists -> fails closed.
    stateless_primary_with_cont = run_root / "writers" / "layer-009"
    stateless_primary_with_cont.mkdir()
    (run_root / "writers" / f"layer-009.lineage-{child_key[:12]}").mkdir()
    with pytest.raises(ValueError, match="cannot be assigned to active identity"):
        wave.writer("layer-009")

    # 7. Primary already active C + empty .lineage-<child[:12]> -> duplicate active writer, no state written!
    dup_primary = run_root / "writers" / "layer-010"
    _FakeDirectMCWriter(dup_primary, wave.source, child)
    dup_cont = run_root / "writers" / f"layer-010.lineage-{child_key[:12]}"
    dup_cont.mkdir()
    with pytest.raises(ValueError, match="duplicate active lineage writer"):
        wave.writer("layer-010")
    assert not (dup_cont / "direct-write-state.json").exists()


def test_i2_combine_writers_validates_complete_recorded_manifest_and_normalization(tmp_path, monkeypatch):
    parent = _make_identity()
    run_root = tmp_path / "run"
    w_outer = _make_writer_dir(
        run_root / "writers" / "outer",
        parent,
        {"outer": [("outer.norm.weight", "model.language_model.norm.weight")]},
    )
    recorded_manifest = transfer.manifest_for(w_outer, "outer")
    transfer.remember(w_outer, recorded_manifest)
    for shard in w_outer.state["groups"]["outer"]["shards"]:
        (w_outer.output / shard["filename"]).unlink()

    expected_payload = sum(s["receipt"]["payload_bytes"] for s in w_outer.state["groups"]["outer"]["shards"])
    monkeypatch.setattr(finish, "BLOCKS", ["outer"])

    def _run_combine():
        rolling = SimpleNamespace(
            identity=w_outer.identity,
            state=deepcopy(w_outer.state),
            header=SimpleNamespace(audit={"package_payload_bytes": expected_payload}),
        )
        finish.combine_writers(run_root, rolling)
        return rolling

    # 1. Exact matching saved manifest passes.
    _run_combine()

    # 2. Rebound file_identity (different inode/mtime_ns, same bytes & sha256) passes via normalization!
    rebound_state = deepcopy(w_outer.state)
    rebound_shard = rebound_state["groups"]["outer"]["shards"][0]
    rebound_shard["receipt"]["file_identity"]["inode"] += 777
    rebound_shard["receipt"]["file_identity"]["mtime_ns"] += 999
    atomic_json(w_outer.state_path, rebound_state)
    atomic_json(str(w_outer.output / rebound_shard["filename"]) + ".receipt.json", rebound_shard["receipt"])
    _run_combine()
    # Restore original rolling state for tampering tests.
    atomic_json(w_outer.state_path, w_outer.state)
    atomic_json(str(w_outer.output / w_outer.state["groups"]["outer"]["shards"][0]["filename"]) + ".receipt.json",
                w_outer.state["groups"]["outer"]["shards"][0]["receipt"])

    manifest_path = w_outer.output / ".transfer-manifests" / "outer.json"

    # 3. Matching filenames but mismatched receipt sha256 -> REJECTED in pre-adoption audit!
    bad_sha = deepcopy(recorded_manifest)
    bad_sha["group"]["shards"][0]["receipt"]["sha256"] = "a" * 64
    atomic_json(manifest_path, bad_sha)
    with pytest.raises(ValueError, match="recorded transfer manifest differs for outer"):
        _run_combine()

    # 4. Matching filenames but mismatched receipt file_identity.bytes -> REJECTED!
    bad_bytes = deepcopy(recorded_manifest)
    bad_bytes["group"]["shards"][0]["receipt"]["file_identity"]["bytes"] += 1
    atomic_json(manifest_path, bad_bytes)
    with pytest.raises(ValueError, match="recorded transfer manifest differs for outer"):
        _run_combine()

    # 5. Matching filenames but mismatched group metadata (specs/sizes) -> REJECTED!
    bad_specs = deepcopy(recorded_manifest)
    bad_specs["group"]["specs"]["shared"]["outer.norm.weight"][0] = "F32"
    atomic_json(manifest_path, bad_specs)
    with pytest.raises(ValueError, match="recorded transfer manifest differs for outer"):
        _run_combine()

    # 6. Matching filenames but invalid saved manifest (complete=False) -> REJECTED!
    bad_complete = deepcopy(recorded_manifest)
    bad_complete["group"]["complete"] = False
    atomic_json(manifest_path, bad_complete)
    with pytest.raises(ValueError, match="recorded transfer manifest differs for outer"):
        _run_combine()

    # 7. Matching filenames but tampered source_oids -> REJECTED!
    bad_oids = deepcopy(recorded_manifest)
    bad_oids["source_oids"] = {"model-00001.safetensors": "b" * 64}
    atomic_json(manifest_path, bad_oids)
    with pytest.raises(ValueError, match="recorded transfer manifest differs for outer"):
        _run_combine()


def test_i3_assemble_detects_duplicate_labels_before_writing_any_output(tmp_path, monkeypatch):
    parent = _make_identity()
    child = _make_identity(code_overrides={"quantization/ergo/run.py": hashlib.sha256(b"run-v2").hexdigest()})
    wid_p = lineage.writer_identity(parent)
    wid_c = lineage.writer_identity(child)

    remote_root = tmp_path / "raptor-stage"
    monkeypatch.setattr(transfer, "remote", _loopback_remote)

    # Producer P pushes layer-000 (sorts first) AND layer-004-experts-000-008.
    w_p_l0 = _make_writer_dir(
        tmp_path / "p-l0",
        parent,
        {"layer-000": [("l0.norm.weight", "model.language_model.norm.weight")]},
    )
    w_p_dup = _make_writer_dir(
        tmp_path / "p-dup",
        parent,
        {"layer-004-experts-000-008": [("l4.e0.weight", "model.language_model.norm.weight")]},
    )
    # Producer C ALSO pushes layer-004-experts-000-008 (with distinct tensor payload).
    w_c_dup = _make_writer_dir(
        tmp_path / "c-dup",
        child,
        {"layer-004-experts-000-008": [("l4.e0.weight", "model.language_model.layers.0.input_layernorm.weight")]},
    )
    transfer.push_group(w_p_l0, "layer-000", remote_checkout=QUANT, remote_root=remote_root)
    transfer.push_group(w_p_dup, "layer-004-experts-000-008", remote_checkout=QUANT, remote_root=remote_root)
    transfer.push_group(w_c_dup, "layer-004-experts-000-008", remote_checkout=QUANT, remote_root=remote_root)

    dest_output = tmp_path / "assembled"
    dest_output.mkdir()
    dest = SimpleNamespace(
        identity=wid_c,
        output=dest_output,
        state={"groups": {}},
        state_path=dest_output / "direct-write-state.json",
    )

    with pytest.raises(ValueError, match="duplicate group label"):
        transfer.assemble(dest, remote_root, allowed_identities=[wid_p, wid_c])

    # Assembly output dir AND writer state must be 100% untouched on duplicate error!
    assert list(dest_output.iterdir()) == []
    assert dest.state["groups"] == {}

    # Operator removes P's duplicate copy to keep C's copy; retrying on the SAME dest succeeds cleanly!
    import shutil
    shutil.rmtree(remote_root / transfer.digest(wid_p) / "layer-004-experts-000-008")
    transfer.assemble(dest, remote_root, allowed_identities=[wid_p, wid_c])
    assert set(dest.state["groups"]) == {"layer-000", "layer-004-experts-000-008"}
    assert dest.state["groups"]["layer-004-experts-000-008"]["shards"][0]["receipt"]["identity"]["producer"] == wid_c


def test_i4_record_transition_validates_candidate_before_writing_lineage(tmp_path):
    p1 = _make_identity()
    p2 = _make_identity(code_overrides={"quantization/ergo/run.py": hashlib.sha256(b"run-v2").hexdigest()})
    p3 = _make_identity(code_overrides={"quantization/ergo/run.py": hashlib.sha256(b"run-v3").hexdigest()})
    k1, k2, k3 = digest(p1), digest(p2), digest(p3)

    run_root = tmp_path / "run"
    with pytest.raises(RuntimeError):
        with ergo_run.session(SimpleNamespace(root=run_root, diagnosis=None), p1):
            raise RuntimeError("stop-1")
    prior1 = json.loads((run_root / "attempt.json").read_text())
    attempt1_bytes = (run_root / "attempt.json").read_bytes()

    # 1st transition with malformed parent_head must fail BEFORE touching lineage.json / diagnoses / failures!
    bad_diag1 = _write_diagnosis(tmp_path / "bad-diag1.json", prior1, k1, extra={"parent_head": "not-a-40-hex-sha"})
    with pytest.raises(ValueError, match="invalid parent_head"):
        with ergo_run.session(SimpleNamespace(root=run_root, diagnosis=bad_diag1, resume_from_identity=k1), p2):
            pass
    assert not (run_root / "lineage.json").exists()
    assert not (run_root / "diagnoses").exists()
    assert not (run_root / "failures").exists()
    assert (run_root / "attempt.json").read_bytes() == attempt1_bytes

    # Retry 1st transition with corrected diagnosis succeeds!
    good_diag1 = _write_diagnosis(tmp_path / "good-diag1.json", prior1, k1, extra={"parent_head": "a" * 40})
    with pytest.raises(RuntimeError):
        with ergo_run.session(SimpleNamespace(root=run_root, diagnosis=good_diag1, resume_from_identity=k1), p2):
            raise RuntimeError("stop-2")
    lineage_after_t1 = (run_root / "lineage.json").read_bytes()
    prior2 = json.loads((run_root / "attempt.json").read_text())

    # 2nd transition with malformed parent_head must leave existing valid lineage.json byte-identical!
    bad_diag2 = _write_diagnosis(tmp_path / "bad-diag2.json", prior2, k2, extra={"parent_head": "short123"})
    with pytest.raises(ValueError, match="invalid parent_head"):
        with ergo_run.session(SimpleNamespace(root=run_root, diagnosis=bad_diag2, resume_from_identity=k2), p3):
            pass
    assert (run_root / "lineage.json").read_bytes() == lineage_after_t1
    assert lineage.load_lineage(run_root).active_key == k2

    # Retry 2nd transition with valid diagnosis succeeds!
    good_diag2 = _write_diagnosis(tmp_path / "good-diag2.json", prior2, k2, extra={"parent_head": "b" * 40})
    with ergo_run.session(SimpleNamespace(root=run_root, diagnosis=good_diag2, resume_from_identity=k2), p3):
        pass
    loaded = lineage.load_lineage(run_root)
    assert loaded.ordered_keys == (k1, k2, k3)


def test_i5_load_lineage_verifies_persisted_diagnosis_hash_and_archived_failure(tmp_path):
    parent = _make_identity()
    child = _make_identity(code_overrides={"quantization/ergo/run.py": hashlib.sha256(b"run-v2").hexdigest()})
    parent_key, child_key = digest(parent), digest(child)

    run_root = tmp_path / "run"
    with pytest.raises(RuntimeError):
        with ergo_run.session(SimpleNamespace(root=run_root, diagnosis=None), parent):
            raise RuntimeError("stall-1")
    prior = json.loads((run_root / "attempt.json").read_text())
    failure_sha = digest(prior)

    # Write a pretty-printed (non-canonical) diagnosis file to verify exact raw byte persistence.
    pretty_diag_path = tmp_path / "pretty-diag.json"
    diag_obj = {
        "identity_sha256": parent_key,
        "failure_sha256": failure_sha,
        "cause": "Original root cause",
        "resolution": "Original resolution",
    }
    pretty_diag_path.write_text(json.dumps(diag_obj, indent=2) + "\n")
    expected_diag_sha = sha256_file(pretty_diag_path)

    with ergo_run.session(SimpleNamespace(root=run_root, diagnosis=pretty_diag_path, resume_from_identity=parent_key), child):
        pass

    lineage_path = run_root / "lineage.json"
    orig_lineage_bytes = lineage_path.read_bytes()
    persisted_diag = run_root / "diagnoses" / f"{expected_diag_sha}.json"
    persisted_failure = run_root / "failures" / f"{failure_sha}.json"
    assert persisted_diag.read_bytes() == pretty_diag_path.read_bytes()
    assert json.loads(persisted_failure.read_text()) == prior
    assert lineage.load_lineage(run_root).active_key == child_key

    # 1. Tampering embedded cause (to another non-empty string) with old diagnosis_sha256 fails closed!
    tampered = json.loads(orig_lineage_bytes)
    tampered["transitions"][0]["diagnosis"]["cause"] = "Rewritten plausible cause"
    tampered["transitions"][0]["reason"] = "Rewritten plausible cause -> Original resolution"
    atomic_json(lineage_path, tampered)
    with pytest.raises(ValueError, match="differs from persisted diagnosis_sha256"):
        lineage.load_lineage(run_root)

    # 2. Tampering embedded resolution fails closed!
    tampered = json.loads(orig_lineage_bytes)
    tampered["transitions"][0]["diagnosis"]["resolution"] = "Rewritten plausible resolution"
    tampered["transitions"][0]["reason"] = "Original root cause -> Rewritten plausible resolution"
    atomic_json(lineage_path, tampered)
    with pytest.raises(ValueError, match="differs from persisted diagnosis_sha256"):
        lineage.load_lineage(run_root)

    # 3. Tampering persisted diagnoses/<sha>.json bytes fails closed!
    lineage_path.write_bytes(orig_lineage_bytes)
    orig_diag_bytes = persisted_diag.read_bytes()
    persisted_diag.write_bytes(orig_diag_bytes + b" ")
    with pytest.raises(ValueError, match="persisted diagnosis bytes differ"):
        lineage.load_lineage(run_root)
    persisted_diag.write_bytes(orig_diag_bytes)

    # 4. Mismatched failure_sha256 pointing to a non-existent / fabricated attempt fails closed!
    fake_failure_sha = "c" * 64
    fake_diag = dict(diag_obj, failure_sha256=fake_failure_sha)
    fake_diag_raw = (json.dumps(fake_diag, sort_keys=True) + "\n").encode()
    fake_diag_sha = hashlib.sha256(fake_diag_raw).hexdigest()
    (run_root / "diagnoses" / f"{fake_diag_sha}.json").write_bytes(fake_diag_raw)
    tampered_fail = json.loads(orig_lineage_bytes)
    tampered_fail["transitions"][0]["failure_sha256"] = fake_failure_sha
    tampered_fail["transitions"][0]["diagnosis_sha256"] = fake_diag_sha
    tampered_fail["transitions"][0]["diagnosis"] = fake_diag
    atomic_json(lineage_path, tampered_fail)
    with pytest.raises(ValueError, match="failure_sha256 does not match"):
        lineage.load_lineage(run_root)
    (run_root / "diagnoses" / f"{fake_diag_sha}.json").unlink()
    lineage_path.write_bytes(orig_lineage_bytes)

    # 5. Tampering failures/<sha>.json contents fails closed!
    orig_failure_bytes = persisted_failure.read_bytes()
    atomic_json(persisted_failure, prior | {"detail": "tampered"})
    with pytest.raises(ValueError, match="archived predecessor attempt differs from failure_sha256"):
        lineage.load_lineage(run_root)

    # 6. Crash recovery window: if failures/<sha>.json was not written yet while attempt.json still holds
    #    the exact predecessor attempt, load_lineage accepts the tail transition; if attempt.json differs, fails closed!
    persisted_failure.unlink()
    with pytest.raises(ValueError, match="failure_sha256 does not match"):
        lineage.load_lineage(run_root)
    atomic_json(run_root / "attempt.json", prior)
    assert lineage.load_lineage(run_root).active_key == child_key
    persisted_failure.write_bytes(orig_failure_bytes)


def test_i6_allowlist_rejects_production_core_and_all_non_orchestration_files(tmp_path, monkeypatch):
    # Verify production_core.py and every numerical/fitting file is outside ORCHESTRATION_UPGRADE_ALLOWLIST.
    must_be_immutable = {
        "quantization/ergo/production_core.py",
        "quantization/ergo/recipe.py",
        "quantization/ergo/forward.py",
        "quantization/ergo/preflight.py",
        "quantization/ergo/routing.py",
        "quantization/ergo/hessian.py",
        "quantization/ergo/norm_objective.py",
        "quantization/ergo/export.py",
        "quantization/ergo/down_qualification.py",
        "quantization/panel_corpus.py",
        "quantization/inkling2/numerical.py",
        "quantization/hy4_flash/run.py",
        "quantization/ernie55_flash/routing.py",
    }
    assert must_be_immutable.isdisjoint(lineage.ORCHESTRATION_UPGRADE_ALLOWLIST)

    orig_bytes = b"def fit_core(): return 1\n"
    mutated_bytes = b"def fit_core(): return 2\n"  # 1-byte change in production_core.py
    parent = _make_identity(
        code_overrides={"quantization/ergo/production_core.py": hashlib.sha256(orig_bytes).hexdigest()}
    )
    bad_child = _make_identity(
        code_overrides={
            "quantization/ergo/run.py": hashlib.sha256(b"run-305").hexdigest(),
            "quantization/ergo/production_core.py": hashlib.sha256(mutated_bytes).hexdigest(),
        }
    )

    # 1. check_compatible_identities rejects 1-byte change in production_core.py!
    with pytest.raises(ValueError, match="immutable numerical file: quantization/ergo/production_core.py"):
        lineage.check_compatible_identities(parent, bad_child)

    # 2. Ancestor down-qualification reuse ALSO rejects 1-byte change in production_core.py!
    run_root = tmp_path / "run"
    run_root.mkdir()
    receipt_path = tmp_path / "down-qualification.json"
    receipt_doc = {
        "schema": down_qualification.SCHEMA,
        "status": "passed",
        "binding": {
            "producer_revision": "93f6148acba53a6ddf7c145ba7703e3410d84a30",
            "code_sha256": down_qualification.digest(parent["code"]),
            "fork": parent["gptqmodel"],
            "extension": parent["extension"],
            "extension_receipt_sha256": "7" * 64,
            "software": parent["software"],
            "source_repo": recipe.SOURCE_REPO,
            "source_revision": recipe.SOURCE_REVISION,
        },
    }
    atomic_json(receipt_path, receipt_doc)
    receipt_sha = sha256_file(receipt_path)
    parent["down_qualification_sha256"] = receipt_sha
    bad_child["down_qualification_sha256"] = receipt_sha
    atomic_json(run_root / "identity.json", parent)
    parent_key = digest(parent)
    current_bound = dict(
        receipt_doc["binding"],
        producer_revision="1" * 40,
        code_sha256=down_qualification.digest(bad_child["code"]),
    )
    monkeypatch.setattr(down_qualification, "validate_receipt", lambda *a, **kw: pytest.fail("must reject before receipt"))
    with pytest.raises(ValueError, match="immutable numerical file quantization/ergo/production_core.py changed"):
        lineage.validate_orchestration_upgrade_qualification(
            root=run_root,
            resume_from_identity=parent_key,
            receipt_path=receipt_path,
            expected_sha=receipt_sha,
            current_bound=current_bound,
            current_code=bad_child["code"],
            current_fork=bad_child["gptqmodel"],
            current_extension=bad_child["extension"],
            norm_eps=1e-12,
        )

    # 3. Adding an un-allowlisted file or dropping a tracked orchestration file fails closed!
    extra_non_orch = deepcopy(parent)
    extra_non_orch["code"]["quantization/ergo/rogue_math.py"] = hashlib.sha256(b"evil").hexdigest()
    with pytest.raises(ValueError, match="immutable numerical file: quantization/ergo/rogue_math.py"):
        lineage.check_compatible_identities(parent, extra_non_orch)
    dropped_orch = deepcopy(parent)
    del dropped_orch["code"]["quantization/ergo/run.py"]
    with pytest.raises(ValueError, match="cannot drop tracked orchestration file"):
        lineage.check_compatible_identities(parent, dropped_orch)


def test_i7_provenance_enforces_active_code_hashes_and_child_head(tmp_path, monkeypatch):
    parent_files = {
        path: f"parent:{path}\n".encode()
        for path in sorted(set(ergo_run.NUMERICAL_FILES))
        if path != "quantization/ergo/lineage.py"
    }
    parent_files[lineage.GPTQ_LOCK_FILE] = _lock_bytes(_make_fork_lock())
    child_files = dict(
        parent_files,
        **{
            "quantization/ergo/run.py": b"run-v2\n",
            "quantization/ergo/lineage.py": b"lineage-v2\n",
        },
    )
    checkout = tmp_path / "checkout"
    child_rev, child_code_hashes = _build_git_checkout(checkout, child_files)
    parent = _make_identity(code_overrides={p: hashlib.sha256(b).hexdigest() for p, b in parent_files.items()})
    child = _make_identity(code_overrides=child_code_hashes)
    parent_key, child_key = digest(parent), digest(child)

    run_root = tmp_path / "run"
    with pytest.raises(RuntimeError):
        with ergo_run.session(SimpleNamespace(root=run_root, diagnosis=None), parent):
            raise RuntimeError("stop")
    prior = json.loads((run_root / "attempt.json").read_text())
    diag = _write_diagnosis(tmp_path / "diag.json", prior, parent_key)
    monkeypatch.setattr(ergo_run, "_git_head_or_none", lambda _: child_rev)
    with ergo_run.session(SimpleNamespace(root=run_root, diagnosis=diag, resume_from_identity=parent_key), child):
        pass

    # 1. Exact matching checkout and child_head succeeds.
    attest = provenance.capture(checkout, run_root, child_rev, child_key)
    att_file = tmp_path / "attest.json"
    att_file.write_text(json.dumps(attest))
    provenance.verify(checkout, run_root, att_file, sha256_file(att_file), child_key)

    # 2. Clean checkout at a different revision (even with identical active['code'] files!) fails child_head check!
    (checkout / "README.md").write_text("extra unrelated commit\n")
    subprocess.run(["git", "-C", str(checkout), "add", "README.md"], check=True)
    subprocess.run(
        ["git", "-C", str(checkout), "-c", "user.name=Test", "-c", "user.email=test@localhost",
         "commit", "-qm", "Different revision"],
        check=True,
    )
    other_rev = subprocess.check_output(["git", "-C", str(checkout), "rev-parse", "HEAD"], text=True).strip()
    assert other_rev != child_rev
    with pytest.raises(ValueError, match="differs from active lineage child_head"):
        provenance.capture(checkout, run_root, other_rev, child_key)
    forged_attest = dict(attest, revision=other_rev)
    forged_file = tmp_path / "forged-attest.json"
    forged_file.write_text(json.dumps(forged_attest))
    with pytest.raises(ValueError, match="differs from active lineage child_head"):
        provenance.verify(checkout, run_root, forged_file, sha256_file(forged_file), child_key)

    # 3. Even when child_head is None, a 1-byte file hash mismatch against active['code'] fails closed!
    run_root_no_head = tmp_path / "run-no-head"
    with pytest.raises(RuntimeError):
        with ergo_run.session(SimpleNamespace(root=run_root_no_head, diagnosis=None), parent):
            raise RuntimeError("stop")
    prior_nh = json.loads((run_root_no_head / "attempt.json").read_text())
    diag_nh = _write_diagnosis(tmp_path / "diag-nh.json", prior_nh, parent_key)
    monkeypatch.setattr(ergo_run, "_git_head_or_none", lambda _: None)
    with ergo_run.session(SimpleNamespace(root=run_root_no_head, diagnosis=diag_nh, resume_from_identity=parent_key), child):
        pass

    mutated_files = dict(child_files, **{"quantization/ergo/run.py": b"run-v2-tampered\n"})
    bad_checkout = tmp_path / "bad-checkout"
    bad_rev, _ = _build_git_checkout(bad_checkout, mutated_files)
    with pytest.raises(ValueError, match="producer checkout code differs from active identity for quantization/ergo/run.py"):
        provenance.capture(bad_checkout, run_root_no_head, bad_rev, child_key)

    # 4. Clean checkout missing a file tracked in active['code'] fails closed!
    missing_files = {k: v for k, v in child_files.items() if k != "quantization/ergo/production_core.py"}
    incomplete_checkout = tmp_path / "incomplete-checkout"
    incomplete_rev, _ = _build_git_checkout(incomplete_checkout, missing_files)
    with pytest.raises(ValueError, match="producer checkout code differs from active identity for quantization/ergo/production_core.py"):
        provenance.capture(incomplete_checkout, run_root_no_head, incomplete_rev, child_key)


def test_i8_combine_writers_allows_empty_attested_active_continuation_writer(tmp_path, monkeypatch):
    parent = _make_identity()
    child = _make_identity(code_overrides={"quantization/ergo/run.py": hashlib.sha256(b"run-v2").hexdigest()})
    parent_key, child_key = digest(parent), digest(child)

    run_root = tmp_path / "run"
    remote_root = tmp_path / "raptor-stage"
    monkeypatch.setattr(transfer, "remote", _loopback_remote)

    with pytest.raises(RuntimeError):
        with ergo_run.session(SimpleNamespace(root=run_root, diagnosis=None), parent):
            raise RuntimeError("stopped-after-outer-transfer-before-encoded-checkpoint")
    prior = json.loads((run_root / "attempt.json").read_text())
    diag = _write_diagnosis(tmp_path / "diag.json", prior, parent_key)
    with ergo_run.session(SimpleNamespace(root=run_root, diagnosis=diag, resume_from_identity=parent_key), child):
        pass
    run_lineage = lineage.load_lineage(run_root)

    # Predecessor sealed & pushed `outer` under W_P, then crashed before checkpointing `encoded`.
    w_outer_parent = _make_writer_dir(
        run_root / "writers" / "outer",
        parent,
        {"outer": [("outer.norm.weight", "model.language_model.norm.weight")]},
    )
    transfer.push_group(w_outer_parent, "outer", remote_checkout=QUANT, remote_root=remote_root)

    # Continuation opened `outer.lineage-<C[:12]>` under W_C with empty groups={} and reused predecessor's outer!
    w_outer_child = _make_writer_dir(
        run_root / "writers" / f"outer.lineage-{child_key[:12]}",
        child,
        {},
    )
    assert w_outer_child.state["groups"] == {}

    expected_payload = sum(s["receipt"]["payload_bytes"] for s in w_outer_parent.state["groups"]["outer"]["shards"])
    monkeypatch.setattr(finish, "BLOCKS", ["outer"])

    def _run_combine():
        rolling = SimpleNamespace(
            identity=lineage.writer_identity(parent),
            state=deepcopy(w_outer_parent.state),
            header=SimpleNamespace(audit={"package_payload_bytes": expected_payload}),
        )
        finish.combine_writers(run_root, rolling, run_lineage=run_lineage)
        return rolling

    # 1. Empty attested continuation writer with zero orphaned payloads SUCCEEDS!
    rolling = _run_combine()
    assert set(rolling.state["groups"]) == {"outer"}

    # Restore and cleanup also succeed cleanly even though W_C pushed zero groups!
    dest_dir = tmp_path / "restored"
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
    pub_files = {
        s["filename"]: dict(sha256=s["receipt"]["sha256"], hub_oid=s["receipt"]["sha256"], bytes=s["receipt"]["file_identity"]["bytes"])
        for g in dest_writer.state["groups"].values()
        for s in g["shards"]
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

    # 2. Empty continuation writer with an orphaned payload or stray receipt -> REJECTED!
    orphan_shard = w_outer_child.output / "shared-outer-0001.safetensors"
    orphan_shard.write_bytes(b"orphan")
    with pytest.raises(ValueError, match="sealed frontier differs for outer"):
        _run_combine()
    orphan_shard.unlink()

    orphan_receipt = w_outer_child.output / "shared-outer-0001.safetensors.receipt.json"
    orphan_receipt.write_text("{}")
    with pytest.raises(ValueError, match="sealed frontier differs for outer"):
        _run_combine()
    orphan_receipt.unlink()

    # 3. Missing required block group across all attested writers (both empty) -> REJECTED!
    empty_parent_state = deepcopy(w_outer_parent.state)
    empty_parent_state["groups"] = {}
    atomic_json(w_outer_parent.state_path, empty_parent_state)
    # Remove parent receipts/manifests so parent itself is validly empty -> block-level check must still reject!
    for entry in list(w_outer_parent.output.iterdir()):
        if entry.name != "direct-write-state.json":
            if entry.is_dir():
                import shutil
                shutil.rmtree(entry)
            else:
                entry.unlink()
    with pytest.raises(ValueError, match="sealed frontier differs for outer"):
        _run_combine()


def _commit_git_updates(repo_dir: Path, updates: dict[str, bytes], message: str) -> str:
    for rel, content in sorted(updates.items()):
        dst = repo_dir / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_bytes(content)
    subprocess.run(["git", "-C", str(repo_dir), "add", "-A"], check=True)
    subprocess.run(
        ["git", "-C", str(repo_dir), "-c", "user.name=Test", "-c", "user.email=test@localhost",
         "commit", "-qm", message],
        check=True,
    )
    return subprocess.check_output(["git", "-C", str(repo_dir), "rev-parse", "HEAD"], text=True).strip()


def _build_real_numerical_files_repo(
    repo_dir: Path,
    *,
    omit: set[str] | None = None,
) -> tuple[str, dict[str, str], dict]:
    """Copy every real tracked file in ``ergo_run.NUMERICAL_FILES`` into a clean git repo."""
    omit = omit or set()
    tracked = subprocess.check_output(
        ["git", "-C", str(ergo_run.REPO), "ls-files", "--error-unmatch", "--", *ergo_run.NUMERICAL_FILES],
        text=True,
    ).splitlines()
    assert tracked
    repo_dir.mkdir(parents=True, exist_ok=True)
    subprocess.run(["git", "init", "-q", str(repo_dir)], check=True)
    updates = {}
    for rel in sorted(set(tracked)):
        if rel in omit:
            continue
        updates[rel] = (ergo_run.REPO / rel).read_bytes()
    head = _commit_git_updates(repo_dir, updates, "Real NUMERICAL_FILES snapshot")
    paths_to_check = [p for p in ergo_run.NUMERICAL_FILES if p not in omit]
    code = committed_files(repo_dir, *paths_to_check)
    lock_obj = json.loads((repo_dir / lineage.GPTQ_LOCK_FILE).read_bytes())
    return head, code, lock_obj


def test_real_numerical_files_inventory_and_orchestration_only_upgrade(tmp_path, monkeypatch):
    # Verify third_party/gptqmodel.lock.json is in real NUMERICAL_FILES and NOT in ORCHESTRATION_UPGRADE_ALLOWLIST.
    assert lineage.GPTQ_LOCK_FILE in ergo_run.NUMERICAL_FILES
    assert lineage.GPTQ_LOCK_FILE not in lineage.ORCHESTRATION_UPGRADE_ALLOWLIST

    repo_dir = tmp_path / "real-repo"
    parent_head, parent_code, parent_lock = _build_real_numerical_files_repo(repo_dir)
    assert lineage.GPTQ_LOCK_FILE in parent_code
    assert parent_code[lineage.GPTQ_LOCK_FILE] == sha256_file(repo_dir / lineage.GPTQ_LOCK_FILE)

    # When the live checkout has clean tracked NUMERICAL_FILES, verify committed_files(REPO, ...) matches identically.
    live_dirty = subprocess.check_output(
        ["git", "-C", str(ergo_run.REPO), "status", "--porcelain", "--untracked-files=all", "--", *ergo_run.NUMERICAL_FILES],
        text=True,
    )
    if not live_dirty:
        live_code = committed_files(ergo_run.REPO, *ergo_run.NUMERICAL_FILES)
        assert live_code == parent_code
        assert lineage.GPTQ_LOCK_FILE in live_code

    # Commit an orchestration-only change (`run.py` + `lineage.py`) keeping the real lock file byte-identical.
    child_head = _commit_git_updates(
        repo_dir,
        {
            "quantization/ergo/run.py": (repo_dir / "quantization/ergo/run.py").read_bytes() + b"\n# orch-upgrade\n",
            "quantization/ergo/lineage.py": (repo_dir / "quantization/ergo/lineage.py").read_bytes() + b"\n# orch-upgrade\n",
        },
        "Orchestration-only upgrade",
    )
    child_code = committed_files(repo_dir, *ergo_run.NUMERICAL_FILES)
    assert child_code[lineage.GPTQ_LOCK_FILE] == parent_code[lineage.GPTQ_LOCK_FILE]

    parent = _make_identity(
        code=parent_code,
        fork_rev=parent_lock["revision"],
        fork_tree_sha=parent_lock["source_tree_sha256"],
    )
    parent["gptqmodel"] = deepcopy(parent_lock)
    child = _make_identity(
        code=child_code,
        fork_rev=parent_lock["revision"],
        fork_tree_sha=parent_lock["source_tree_sha256"],
    )
    child["gptqmodel"] = deepcopy(parent_lock)

    # 1. check_compatible_identities accepts orchestration-only upgrade on real inventory.
    lineage.check_compatible_identities(parent, child)

    # 2. validate_orchestration_upgrade_qualification accepts ancestor reuse on real inventory.
    run_root = tmp_path / "run"
    run_root.mkdir()
    receipt_path = tmp_path / "down-qualification.json"
    receipt_doc = {
        "schema": down_qualification.SCHEMA,
        "status": "passed",
        "binding": {
            "producer_revision": parent_head,
            "code_sha256": down_qualification.digest(parent["code"]),
            "fork": parent["gptqmodel"],
            "extension": parent["extension"],
            "extension_receipt_sha256": "7" * 64,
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
    child_key = digest(child)

    current_bound = dict(
        receipt_doc["binding"],
        producer_revision=child_head,
        code_sha256=down_qualification.digest(child["code"]),
    )
    monkeypatch.setattr(
        down_qualification,
        "validate_receipt",
        lambda path, expected_sha, expected_binding, *, norm_eps: (
            expected_sha if expected_binding == receipt_doc["binding"] else (_ for _ in ()).throw(AssertionError("binding"))
        ),
    )
    out_sha = lineage.validate_orchestration_upgrade_qualification(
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
    assert out_sha == receipt_sha

    prior = dict(identity_sha256=parent_key, started_at="2026-12-05T00:00:00Z", id="a1", status="failed")
    diag_path = _write_diagnosis(tmp_path / "diag.json", prior, parent_key, extra={"parent_head": parent_head})
    rec = lineage.record_transition(
        run_root,
        parent_identity=parent,
        child_identity=child,
        prior_attempt=prior,
        diagnosis_path=diag_path,
        diagnosis=json.loads(diag_path.read_text()),
        parent_head=parent_head,
        child_head=child_head,
        repo=repo_dir,
    )
    assert rec.active_key == child_key
    attest = provenance.capture(repo_dir, run_root, child_head, child_key)
    att_file = tmp_path / "attest.json"
    att_file.write_text(json.dumps(attest))
    provenance.verify(repo_dir, run_root, att_file, sha256_file(att_file), child_key)


def test_real_inventory_gptq_pin_bump_upgrade_end_to_end(tmp_path, monkeypatch):
    # Exercise the exact #305 upgrade: pre-lineage parent (46 real files, no lineage.py)
    # -> child adding lineage.py + modifying run.py + bumping third_party/gptqmodel.lock.json
    # + updated extension['fork'] + fresh down_qualification_sha256
    # -> grandchild orchestration-only hop reusing child's fresh down_qualification receipt.
    repo_dir = tmp_path / "real-repo-bump"
    parent_head, parent_code, parent_lock = _build_real_numerical_files_repo(
        repo_dir, omit={"quantization/ergo/lineage.py"}
    )
    assert lineage.GPTQ_LOCK_FILE in parent_code
    assert "quantization/ergo/lineage.py" not in parent_code

    new_fork = {
        "schema": 1,
        "repository": lineage.GPTQ_REPOSITORY,
        "revision": "a" * 40,
        "source_tree_sha256": "b" * 64,
    }
    assert new_fork["revision"] != parent_lock["revision"]
    child_head = _commit_git_updates(
        repo_dir,
        {
            "quantization/ergo/lineage.py": (ergo_run.REPO / "quantization/ergo/lineage.py").read_bytes(),
            "quantization/ergo/run.py": (repo_dir / "quantization/ergo/run.py").read_bytes() + b"\n# bump-305\n",
            lineage.GPTQ_LOCK_FILE: _lock_bytes(new_fork),
        },
        "Bump GPTQModel pin and add hardening/lineage (#305)",
    )
    child_code = committed_files(repo_dir, *ergo_run.NUMERICAL_FILES)
    assert child_code[lineage.GPTQ_LOCK_FILE] != parent_code[lineage.GPTQ_LOCK_FILE]

    parent = _make_identity(
        code=parent_code,
        fork_rev=parent_lock["revision"],
        fork_tree_sha=parent_lock["source_tree_sha256"],
        ext_sha="3" * 64,
        down_qual_sha="6" * 64,
    )
    parent["gptqmodel"] = deepcopy(parent_lock)

    child = _make_identity(
        code=child_code,
        fork_rev=new_fork["revision"],
        fork_tree_sha=new_fork["source_tree_sha256"],
        ext_sha="9" * 64,
        down_qual_sha="d" * 64,
    )
    child["gptqmodel"] = deepcopy(new_fork)

    # 1. check_compatible_identities accepts the lockstep fork + lock + fresh qual upgrade.
    lineage.check_compatible_identities(parent, child)

    # 2. record_transition(..., repo=repo_dir) verifies committed parent & child lock blobs and commits lineage.
    run_root = tmp_path / "run"
    run_root.mkdir()
    atomic_json(run_root / "identity.json", parent)
    parent_key, child_key = digest(parent), digest(child)
    prior1 = dict(identity_sha256=parent_key, started_at="2026-12-05T00:00:00Z", id="a1", status="failed")
    diag1 = _write_diagnosis(
        tmp_path / "diag1.json",
        prior1,
        parent_key,
        extra={"parent_head": parent_head, "target_identity_sha256": child_key},
    )
    recorded = lineage.record_transition(
        run_root,
        parent_identity=parent,
        child_identity=child,
        prior_attempt=prior1,
        diagnosis_path=diag1,
        diagnosis=json.loads(diag1.read_text()),
        parent_head=parent_head,
        child_head=child_head,
        repo=repo_dir,
    )
    assert recorded.ordered_keys == (parent_key, child_key)
    reloaded = lineage.load_lineage(run_root)
    assert reloaded is not None and reloaded.active_key == child_key

    # 3. provenance.capture and provenance.verify succeed at child_head against real checkout.
    attest = provenance.capture(repo_dir, run_root, child_head, child_key)
    assert attest["code"][lineage.GPTQ_LOCK_FILE]["sha256"] == child_code[lineage.GPTQ_LOCK_FILE]
    att_file = tmp_path / "attest-child.json"
    att_file.write_text(json.dumps(attest))
    provenance.verify(repo_dir, run_root, att_file, sha256_file(att_file), child_key)

    # 4. Also exercise a full 47-file parent -> fork bump -> follow-up orchestration-only hop reusing child's qual.
    run_root2 = tmp_path / "run-full"
    run_root2.mkdir()
    repo_full = tmp_path / "repo-full"
    parent_full_head, parent_full_code, parent_full_lock = _build_real_numerical_files_repo(repo_full)
    c2_head = _commit_git_updates(
        repo_full,
        {
            "quantization/ergo/run.py": (repo_full / "quantization/ergo/run.py").read_bytes() + b"\n# bump-full\n",
            lineage.GPTQ_LOCK_FILE: _lock_bytes(new_fork),
        },
        "Full-inventory GPTQ bump",
    )
    c2_code = committed_files(repo_full, *ergo_run.NUMERICAL_FILES)
    p2 = _make_identity(
        code=parent_full_code,
        fork_rev=parent_full_lock["revision"],
        fork_tree_sha=parent_full_lock["source_tree_sha256"],
        down_qual_sha="6" * 64,
    )
    p2["gptqmodel"] = deepcopy(parent_full_lock)
    c2 = _make_identity(
        code=c2_code,
        fork_rev=new_fork["revision"],
        fork_tree_sha=new_fork["source_tree_sha256"],
        ext_sha="9" * 64,
        down_qual_sha="d" * 64,
    )
    c2["gptqmodel"] = deepcopy(new_fork)
    c2_receipt_doc = {
        "schema": down_qualification.SCHEMA,
        "status": "passed",
        "binding": {
            "producer_revision": c2_head,
            "code_sha256": down_qualification.digest(c2["code"]),
            "fork": c2["gptqmodel"],
            "extension": c2["extension"],
            "extension_receipt_sha256": "e" * 64,
            "software": c2["software"],
            "source_repo": recipe.SOURCE_REPO,
            "source_revision": recipe.SOURCE_REVISION,
        },
    }
    c2_receipt_path = tmp_path / "c2-down-qual.json"
    atomic_json(c2_receipt_path, c2_receipt_doc)
    c2_receipt_sha = sha256_file(c2_receipt_path)
    c2["down_qualification_sha256"] = c2_receipt_sha

    atomic_json(run_root2 / "identity.json", p2)
    p2_key, c2_key = digest(p2), digest(c2)
    prior_p2 = dict(identity_sha256=p2_key, started_at="2026-12-05T00:00:00Z", id="p2", status="failed")
    diag_p2 = _write_diagnosis(tmp_path / "diag-p2.json", prior_p2, p2_key, extra={"parent_head": parent_full_head})
    lineage.record_transition(
        run_root2,
        parent_identity=p2,
        child_identity=c2,
        prior_attempt=prior_p2,
        diagnosis_path=diag_p2,
        diagnosis=json.loads(diag_p2.read_text()),
        parent_head=parent_full_head,
        child_head=c2_head,
        repo=repo_full,
    )
    gc_head = _commit_git_updates(
        repo_full,
        {"quantization/ergo/run.py": (repo_full / "quantization/ergo/run.py").read_bytes() + b"\n# hop-3-full\n"},
        "Follow-up orchestration-only hop",
    )
    gc_code = committed_files(repo_full, *ergo_run.NUMERICAL_FILES)
    assert gc_code[lineage.GPTQ_LOCK_FILE] == c2_code[lineage.GPTQ_LOCK_FILE]
    gc = deepcopy(c2)
    gc["code"] = gc_code
    gc_key = digest(gc)
    monkeypatch.setattr(
        down_qualification,
        "validate_receipt",
        lambda path, expected_sha, expected_binding, *, norm_eps: (
            expected_sha if expected_binding == c2_receipt_doc["binding"] else (_ for _ in ()).throw(AssertionError("binding"))
        ),
    )
    assert lineage.validate_orchestration_upgrade_qualification(
        root=run_root2,
        resume_from_identity=c2_key,
        receipt_path=c2_receipt_path,
        expected_sha=c2_receipt_sha,
        current_bound=dict(c2_receipt_doc["binding"], producer_revision=gc_head, code_sha256=down_qualification.digest(gc_code)),
        current_code=gc_code,
        current_fork=gc["gptqmodel"],
        current_extension=gc["extension"],
        norm_eps=1e-12,
    ) == c2_receipt_sha
    prior_c2 = dict(identity_sha256=c2_key, started_at="2026-12-05T01:00:00Z", id="c2", status="failed")
    diag_c2 = _write_diagnosis(tmp_path / "diag-c2.json", prior_c2, c2_key, extra={"parent_head": c2_head})
    hop2 = lineage.record_transition(
        run_root2,
        parent_identity=c2,
        child_identity=gc,
        prior_attempt=prior_c2,
        diagnosis_path=diag_c2,
        diagnosis=json.loads(diag_c2.read_text()),
        parent_head=c2_head,
        child_head=gc_head,
        repo=repo_full,
    )
    assert hop2.ordered_keys == (p2_key, c2_key, gc_key)
    attest_gc = provenance.capture(repo_full, run_root2, gc_head, gc_key)
    att_gc_file = tmp_path / "attest-gc.json"
    att_gc_file.write_text(json.dumps(attest_gc))
    provenance.verify(repo_full, run_root2, att_gc_file, sha256_file(att_gc_file), gc_key)


def test_gptq_lock_and_fork_negative_cases_fail_closed(tmp_path, monkeypatch):
    repo_dir = tmp_path / "real-repo-neg"
    parent_head, parent_code, parent_lock = _build_real_numerical_files_repo(repo_dir)
    new_fork = {
        "schema": 1,
        "repository": lineage.GPTQ_REPOSITORY,
        "revision": "c" * 40,
        "source_tree_sha256": "d" * 64,
    }
    new_lock_sha = hashlib.sha256(_lock_bytes(new_fork)).hexdigest()
    assert new_lock_sha != parent_code[lineage.GPTQ_LOCK_FILE]

    parent = _make_identity(
        code=parent_code,
        fork_rev=parent_lock["revision"],
        fork_tree_sha=parent_lock["source_tree_sha256"],
        ext_sha="3" * 64,
        down_qual_sha="6" * 64,
    )
    parent["gptqmodel"] = deepcopy(parent_lock)

    valid_bump = _make_identity(
        code=dict(
            parent_code,
            **{
                "quantization/ergo/run.py": hashlib.sha256(b"run-bumped").hexdigest(),
                lineage.GPTQ_LOCK_FILE: new_lock_sha,
            },
        ),
        fork_rev=new_fork["revision"],
        fork_tree_sha=new_fork["source_tree_sha256"],
        ext_sha="9" * 64,
        down_qual_sha="e" * 64,
    )
    valid_bump["gptqmodel"] = deepcopy(new_fork)
    lineage.check_compatible_identities(parent, valid_bump)

    # 1. third_party/gptqmodel.lock.json changed WITHOUT gptqmodel fork change (including formatting-only change!).
    reformatted_lock_sha = hashlib.sha256(json.dumps(parent_lock, separators=(",", ":")).encode()).hexdigest()
    assert reformatted_lock_sha != parent_code[lineage.GPTQ_LOCK_FILE]
    lock_only_child = deepcopy(parent)
    lock_only_child["code"][lineage.GPTQ_LOCK_FILE] = reformatted_lock_sha
    with pytest.raises(ValueError, match="without an audited GPTQModel fork upgrade"):
        lineage.check_compatible_identities(parent, lock_only_child)

    # 2. gptqmodel fork changed WITHOUT third_party/gptqmodel.lock.json changing.
    fork_without_lock = deepcopy(valid_bump)
    fork_without_lock["code"][lineage.GPTQ_LOCK_FILE] = parent_code[lineage.GPTQ_LOCK_FILE]
    with pytest.raises(ValueError, match=r"requires third_party/gptqmodel\.lock\.json digest in code inventory to change"):
        lineage.check_compatible_identities(parent, fork_without_lock)

    # 3. gptqmodel fork + lock changed WITHOUT fresh down_qualification_sha256 (reusing parent's qual SHA).
    reused_qual = deepcopy(valid_bump)
    reused_qual["down_qualification_sha256"] = parent["down_qualification_sha256"]
    with pytest.raises(ValueError, match="fresh down_qualification_sha256"):
        lineage.check_compatible_identities(parent, reused_qual)

    # 4. gptqmodel fork + lock changed trying to reuse parent qual via validate_orchestration_upgrade_qualification.
    run_root = tmp_path / "run-qual"
    run_root.mkdir()
    receipt_path = tmp_path / "qual.json"
    receipt_doc = {
        "schema": down_qualification.SCHEMA,
        "status": "passed",
        "binding": {
            "producer_revision": parent_head,
            "code_sha256": down_qualification.digest(parent["code"]),
            "fork": parent["gptqmodel"],
            "extension": parent["extension"],
            "extension_receipt_sha256": "7" * 64,
            "software": parent["software"],
            "source_repo": recipe.SOURCE_REPO,
            "source_revision": recipe.SOURCE_REVISION,
        },
    }
    atomic_json(receipt_path, receipt_doc)
    receipt_sha = sha256_file(receipt_path)
    parent_for_qual = deepcopy(parent)
    parent_for_qual["down_qualification_sha256"] = receipt_sha
    atomic_json(run_root / "identity.json", parent_for_qual)
    monkeypatch.setattr(down_qualification, "validate_receipt", lambda *a, **kw: pytest.fail("must fail closed"))
    with pytest.raises(ValueError, match="re-run ergo.down_qualification"):
        lineage.validate_orchestration_upgrade_qualification(
            root=run_root,
            resume_from_identity=digest(parent_for_qual),
            receipt_path=receipt_path,
            expected_sha=receipt_sha,
            current_bound=dict(receipt_doc["binding"], code_sha256=down_qualification.digest(valid_bump["code"])),
            current_code=valid_bump["code"],
            current_fork=valid_bump["gptqmodel"],
            current_extension=valid_bump["extension"],
            norm_eps=1e-12,
        )
    # Also enforce direct _check_code_upgrade_only guard when for_qualification=True!
    with pytest.raises(ValueError, match="qualification reuse cannot allow"):
        lineage._check_code_upgrade_only(
            parent["code"], valid_bump["code"], for_qualification=True, allow_gptq_lock_change=True
        )
    with pytest.raises(ValueError, match=r"immutable numerical file third_party/gptqmodel\.lock\.json changed"):
        lineage._check_code_upgrade_only(
            parent["code"], valid_bump["code"], for_qualification=True, allow_gptq_lock_change=False
        )

    # 5. gptqmodel fork changed with mismatched or missing extension['fork'] (on child or parent).
    bad_child_ext_fork = deepcopy(valid_bump)
    bad_child_ext_fork["extension"]["fork"] = parent_lock["revision"]
    with pytest.raises(ValueError, match="extension fork differs from gptqmodel revision"):
        lineage.check_compatible_identities(parent, bad_child_ext_fork)

    missing_child_ext_fork = deepcopy(valid_bump)
    del missing_child_ext_fork["extension"]["fork"]
    with pytest.raises(ValueError, match="extension fork differs from gptqmodel revision"):
        lineage.check_compatible_identities(parent, missing_child_ext_fork)

    bad_parent_ext_fork = deepcopy(parent)
    bad_parent_ext_fork["extension"]["fork"] = "f" * 40
    with pytest.raises(ValueError, match="extension fork differs from gptqmodel revision"):
        lineage.check_compatible_identities(bad_parent_ext_fork, valid_bump)

    # 6. Extension changed without fresh down_qualification_sha256 fails closed.
    rebuilt_ext_same_qual = deepcopy(parent)
    rebuilt_ext_same_qual["extension"]["sha256"] = "9" * 64
    with pytest.raises(ValueError, match="fresh down_qualification_sha256"):
        lineage.check_compatible_identities(parent, rebuilt_ext_same_qual)

    # 7. Invalid gptqmodel provenance on parent or child fails closed.
    bad_old_fork = deepcopy(valid_bump)
    bad_old_fork["gptqmodel"]["revision"] = down_qualification.OLD_FORK
    bad_old_fork["extension"]["fork"] = down_qualification.OLD_FORK
    with pytest.raises(ValueError, match="valid fixed child GPTQModel revision"):
        lineage.check_compatible_identities(parent, bad_old_fork)

    bad_parent_old_fork = deepcopy(parent)
    bad_parent_old_fork["gptqmodel"]["revision"] = down_qualification.OLD_FORK
    bad_parent_old_fork["extension"]["fork"] = down_qualification.OLD_FORK
    with pytest.raises(ValueError, match="valid fixed parent GPTQModel revision"):
        lineage.check_compatible_identities(bad_parent_old_fork, valid_bump)

    bad_repo = deepcopy(valid_bump)
    bad_repo["gptqmodel"]["repository"] = "https://example.invalid/evil/GPTQModel.git"
    with pytest.raises(ValueError, match="repository differs from pinned fork"):
        lineage.check_compatible_identities(parent, bad_repo)

    bad_tree = deepcopy(valid_bump)
    bad_tree["gptqmodel"]["source_tree_sha256"] = "not-64-hex"
    with pytest.raises(ValueError, match="source_tree_sha256 is invalid"):
        lineage.check_compatible_identities(parent, bad_tree)

    missing_child_fork = deepcopy(valid_bump)
    del missing_child_fork["gptqmodel"]
    with pytest.raises(ValueError, match="fork provenance must be present on both"):
        lineage.check_compatible_identities(parent, missing_child_fork)

    # 8. Dropping or adding third_party/gptqmodel.lock.json fails closed (both with and without fork bump).
    dropped_lock_same_fork = deepcopy(parent)
    del dropped_lock_same_fork["code"][lineage.GPTQ_LOCK_FILE]
    dropped_lock_same_fork["code"]["quantization/ergo/run.py"] = hashlib.sha256(b"run-2").hexdigest()
    with pytest.raises(ValueError, match="cannot add or drop tracked lock file"):
        lineage.check_compatible_identities(parent, dropped_lock_same_fork)

    dropped_lock_bump = deepcopy(valid_bump)
    del dropped_lock_bump["code"][lineage.GPTQ_LOCK_FILE]
    with pytest.raises(ValueError, match="cannot add or drop tracked lock file"):
        lineage.check_compatible_identities(parent, dropped_lock_bump)

    parent_without_lock = deepcopy(parent)
    del parent_without_lock["code"][lineage.GPTQ_LOCK_FILE]
    with pytest.raises(ValueError, match="cannot add or drop tracked lock file"):
        lineage.check_compatible_identities(parent_without_lock, valid_bump)

    child_without_lock = deepcopy(valid_bump)
    del child_without_lock["code"][lineage.GPTQ_LOCK_FILE]
    with pytest.raises(ValueError, match=r"requires third_party/gptqmodel\.lock\.json digest"):
        lineage.check_compatible_identities(parent_without_lock, child_without_lock)


def test_record_transition_and_provenance_verify_committed_gptq_lock_blobs(tmp_path, monkeypatch):
    repo_dir = tmp_path / "git-lock-verify"
    parent_head, parent_code, parent_lock = _build_real_numerical_files_repo(repo_dir)

    child_fork = {
        "schema": 1,
        "repository": lineage.GPTQ_REPOSITORY,
        "revision": "a" * 40,
        "source_tree_sha256": "b" * 64,
    }
    child_head = _commit_git_updates(
        repo_dir,
        {
            "quantization/ergo/run.py": (repo_dir / "quantization/ergo/run.py").read_bytes() + b"\n# bump\n",
            lineage.GPTQ_LOCK_FILE: _lock_bytes(child_fork),
        },
        "Commit bumped GPTQModel lock",
    )
    child_code = committed_files(repo_dir, *ergo_run.NUMERICAL_FILES)

    parent = _make_identity(
        code=parent_code,
        fork_rev=parent_lock["revision"],
        fork_tree_sha=parent_lock["source_tree_sha256"],
        down_qual_sha="6" * 64,
    )
    parent["gptqmodel"] = deepcopy(parent_lock)
    child = _make_identity(
        code=child_code,
        fork_rev=child_fork["revision"],
        fork_tree_sha=child_fork["source_tree_sha256"],
        ext_sha="9" * 64,
        down_qual_sha="d" * 64,
    )
    child["gptqmodel"] = deepcopy(child_fork)

    run_root = tmp_path / "run"
    run_root.mkdir()
    atomic_json(run_root / "identity.json", parent)
    parent_key = digest(parent)
    prior = dict(identity_sha256=parent_key, started_at="2026-12-05T00:00:00Z", id="a1", status="failed")

    def _attempt_record(p_ident, c_ident, *, p_head, c_head, repo):
        p_key = digest(p_ident)
        p_prior = dict(prior, identity_sha256=p_key)
        d_path = _write_diagnosis(
            tmp_path / f"diag-{hashlib.sha256(f'{p_key}:{digest(c_ident)}:{p_head}:{c_head}'.encode()).hexdigest()[:8]}.json",
            p_prior,
            p_key,
            extra={"parent_head": p_head} if p_head is not None else None,
        )
        return lineage.record_transition(
            run_root,
            parent_identity=p_ident,
            child_identity=c_ident,
            prior_attempt=p_prior,
            diagnosis_path=d_path,
            diagnosis=json.loads(d_path.read_text()),
            parent_head=p_head,
            child_head=c_head,
            repo=repo,
        )

    # 1. Forged child["code"][GPTQ_LOCK_FILE] fails closed and leaves disk untouched.
    forged_child_sha = deepcopy(child)
    forged_child_sha["code"][lineage.GPTQ_LOCK_FILE] = "f" * 64
    with pytest.raises(ValueError, match="digest for child differs"):
        _attempt_record(parent, forged_child_sha, p_head=parent_head, c_head=child_head, repo=repo_dir)
    assert not (run_root / "lineage.json").exists()
    assert not (run_root / "failures").exists()
    assert not (run_root / "diagnoses").exists()

    # 2. Forged child["gptqmodel"] (even when child["code"][GPTQ_LOCK_FILE] matches the real committed blob!) fails closed.
    forged_child_fork = deepcopy(child)
    forged_child_fork["gptqmodel"]["source_tree_sha256"] = "e" * 64
    with pytest.raises(ValueError, match="contents for child differ"):
        _attempt_record(parent, forged_child_fork, p_head=parent_head, c_head=child_head, repo=repo_dir)
    assert not (run_root / "lineage.json").exists()

    # 3. Missing child_head, parent_head, or repo all fail closed on a GPTQModel fork upgrade (no working-tree fallback).
    with pytest.raises(ValueError, match=r"child_head is required to verify committed"):
        _attempt_record(parent, child, p_head=parent_head, c_head=None, repo=repo_dir)
    with pytest.raises(ValueError, match=r"parent_head is required to verify committed"):
        _attempt_record(parent, child, p_head=None, c_head=child_head, repo=repo_dir)
    with pytest.raises(ValueError, match=r"repo checkout is required to verify committed"):
        _attempt_record(parent, child, p_head=parent_head, c_head=child_head, repo=None)
    assert not (run_root / "lineage.json").exists()

    # 4. Non-existent parent_head fails closed when repo is provided.
    with pytest.raises(ValueError, match="unable to inspect committed"):
        _attempt_record(parent, child, p_head="0" * 40, c_head=child_head, repo=repo_dir)

    # 5. Valid parent_head pointing to wrong lock blob (e.g. child_head passed as parent_head) fails closed!
    with pytest.raises(ValueError, match="digest for parent differs"):
        _attempt_record(parent, child, p_head=child_head, c_head=child_head, repo=repo_dir)

    # 6. Symlink third_party/gptqmodel.lock.json in a git commit fails closed!
    symlink_repo = tmp_path / "symlink-repo"
    s_parent_head, _, _ = _build_real_numerical_files_repo(symlink_repo)
    (symlink_repo / "other-lock.json").write_bytes(_lock_bytes(child_fork))
    (symlink_repo / lineage.GPTQ_LOCK_FILE).unlink()
    (symlink_repo / lineage.GPTQ_LOCK_FILE).symlink_to("../other-lock.json")
    subprocess.run(["git", "-C", str(symlink_repo), "add", "-A"], check=True)
    subprocess.run(
        ["git", "-C", str(symlink_repo), "-c", "user.name=Test", "-c", "user.email=test@localhost",
         "commit", "-qm", "Symlink lock file"],
        check=True,
    )
    symlink_head = subprocess.check_output(["git", "-C", str(symlink_repo), "rev-parse", "HEAD"], text=True).strip()
    with pytest.raises(ValueError, match="unexpected committed .* entry"):
        _attempt_record(parent, child, p_head=s_parent_head, c_head=symlink_head, repo=symlink_repo)

    # 7. provenance.capture() rejects mismatch between checkout lock JSON and recorded active/frozen gptqmodel!
    # 7a. Lineage mode: construct a self-consistent on-disk lineage.json whose active['gptqmodel']
    #     disagrees with the checkout lock JSON even though code[GPTQ_LOCK_FILE] matches the blob SHA256.
    tampered_root = tmp_path / "tampered-lineage-root"
    tampered_root.mkdir()
    atomic_json(tampered_root / "identity.json", parent)
    diag_valid = _write_diagnosis(tmp_path / "diag-valid-for-tamper.json", prior, parent_key, extra={"parent_head": parent_head})
    valid_rec = lineage.record_transition(
        tampered_root,
        parent_identity=parent,
        child_identity=child,
        prior_attempt=prior,
        diagnosis_path=diag_valid,
        diagnosis=json.loads(diag_valid.read_text()),
        parent_head=parent_head,
        child_head=child_head,
        repo=repo_dir,
    )
    forged_key = digest(forged_child_fork)
    tampered_doc = deepcopy(valid_rec.raw)
    del tampered_doc["identities"][valid_rec.active_key]
    tampered_doc["identities"][forged_key] = deepcopy(forged_child_fork)
    tampered_doc["active_identity_sha256"] = forged_key
    tampered_doc["transitions"][-1]["child_identity_sha256"] = forged_key
    atomic_json(tampered_root / "lineage.json", tampered_doc)
    with pytest.raises(ValueError, match=r"third_party/gptqmodel\.lock\.json differs from recorded gptqmodel provenance"):
        provenance.capture(repo_dir, tampered_root, child_head, forged_key)

    # 7b. Non-lineage (frozen) mode: frozen['gptqmodel'] differs from checkout lock JSON -> fails closed!
    frozen_root = tmp_path / "frozen-mismatch-root"
    frozen_root.mkdir()
    bad_frozen = deepcopy(child)
    bad_frozen["gptqmodel"]["source_tree_sha256"] = "1" * 64
    atomic_json(frozen_root / "identity.json", bad_frozen)
    with pytest.raises(ValueError, match=r"third_party/gptqmodel\.lock\.json differs from recorded gptqmodel provenance"):
        provenance.capture(repo_dir, frozen_root, child_head, digest(bad_frozen))

    # 7c. Non-JSON lock file in checkout fails provenance.capture() closed!
    bad_json_repo = tmp_path / "bad-json-repo"
    _build_real_numerical_files_repo(bad_json_repo)
    bj_head = _commit_git_updates(bad_json_repo, {lineage.GPTQ_LOCK_FILE: b"not-json\n"}, "Corrupt lock JSON")
    bj_code = committed_files(bad_json_repo, *ergo_run.NUMERICAL_FILES)
    bj_root = tmp_path / "bad-json-root"
    bj_root.mkdir()
    bj_ident = _make_identity(code=bj_code)
    atomic_json(bj_root / "identity.json", bj_ident)
    with pytest.raises(ValueError, match="not valid JSON"):
        provenance.capture(bad_json_repo, bj_root, bj_head, digest(bj_ident))

    # 8. Verify ergo_run.session wires repo=REPO into lineage.record_transition (rejects forged lock, accepts real).
    sess_root = tmp_path / "sess-repo-wire"
    with pytest.raises(RuntimeError, match="stop"):
        with ergo_run.session(SimpleNamespace(root=sess_root, diagnosis=None), parent):
            raise RuntimeError("stop")
    sess_prior = json.loads((sess_root / "attempt.json").read_text())
    sess_diag = _write_diagnosis(
        tmp_path / "sess-diag.json", sess_prior, parent_key, extra={"parent_head": parent_head}
    )
    monkeypatch.setattr(ergo_run, "REPO", repo_dir)
    with pytest.raises(ValueError, match="digest for child differs"):
        with ergo_run.session(
            SimpleNamespace(root=sess_root, diagnosis=sess_diag, resume_from_identity=parent_key),
            forged_child_sha,
        ):
            pass
    assert not (sess_root / "lineage.json").exists()
    with ergo_run.session(
        SimpleNamespace(root=sess_root, diagnosis=sess_diag, resume_from_identity=parent_key),
        child,
    ):
        pass
    assert lineage.load_lineage(sess_root).active_key == digest(child)


def test_exhaustive_real_numerical_files_immutability_loop(tmp_path):
    repo_dir = tmp_path / "real-repo-exhaustive"
    _, base_code, base_lock = _build_real_numerical_files_repo(repo_dir)

    immutable_files = sorted(
        path
        for path in base_code
        if path not in lineage.ORCHESTRATION_UPGRADE_ALLOWLIST and path != lineage.GPTQ_LOCK_FILE
    )
    assert len(immutable_files) >= 35
    assert {
        "quantization/ergo/production_core.py",
        "quantization/ergo/hessian.py",
        "quantization/ergo/recipe.py",
        "quantization/ergo/down_qualification.py",
        "quantization/ernie55_flash/identity.py",
        "quantization/mc_package.py",
    }.issubset(immutable_files)

    parent = _make_identity(
        code=base_code,
        fork_rev=base_lock["revision"],
        fork_tree_sha=base_lock["source_tree_sha256"],
        down_qual_sha="6" * 64,
    )
    parent["gptqmodel"] = deepcopy(base_lock)

    new_fork = {
        "schema": 1,
        "repository": lineage.GPTQ_REPOSITORY,
        "revision": "a" * 40,
        "source_tree_sha256": "b" * 64,
    }
    new_lock_sha = hashlib.sha256(_lock_bytes(new_fork)).hexdigest()
    valid_orch_child = deepcopy(parent)
    valid_orch_child["code"]["quantization/ergo/run.py"] = hashlib.sha256(b"run-orch-only").hexdigest()
    valid_bump_child = _make_identity(
        code=dict(
            base_code,
            **{
                "quantization/ergo/run.py": hashlib.sha256(b"run-with-bump").hexdigest(),
                lineage.GPTQ_LOCK_FILE: new_lock_sha,
            },
        ),
        fork_rev=new_fork["revision"],
        fork_tree_sha=new_fork["source_tree_sha256"],
        ext_sha="9" * 64,
        down_qual_sha="d" * 64,
    )
    valid_bump_child["gptqmodel"] = deepcopy(new_fork)
    lineage.check_compatible_identities(parent, valid_orch_child)
    lineage.check_compatible_identities(parent, valid_bump_child)

    for path in immutable_files:
        mutated_sha = hashlib.sha256(f"tampered:{path}".encode()).hexdigest()
        assert mutated_sha != base_code[path]

        bad_orch = deepcopy(valid_orch_child)
        bad_orch["code"][path] = mutated_sha
        with pytest.raises(ValueError, match=f"immutable numerical file: {path}"):
            lineage.check_compatible_identities(parent, bad_orch)

        bad_bump = deepcopy(valid_bump_child)
        bad_bump["code"][path] = mutated_sha
        with pytest.raises(ValueError, match=f"immutable numerical file: {path}"):
            lineage.check_compatible_identities(parent, bad_bump)
