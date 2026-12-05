"""CPU-only unit tests for Ergo #305 runner hardening (VRAM reclaim, WSL2 budget/sync, page-cache hygiene, buffers)."""
from __future__ import annotations

import ctypes
import errno
import os
from pathlib import Path
import signal
import struct
import sys
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ergo import dataflow, experts, recipe, run as ergo_run
from hy4_flash.storage import Stages
from test_hy4_mc_export import packed as make_packed


@pytest.fixture
def operands():
    path = Path(__file__).resolve().parents[2] / "native/tests/fixtures/fp8_load_quant.bin"
    with path.open("rb") as stream:
        magic, cases, layout, _rule, rows, cols = struct.unpack("<4s5I", stream.read(24))
        assert magic == b"LQF1" and cases and (layout, rows, cols) == (0, 256, 384)
        data = torch.frombuffer(bytearray(stream.read(2 * rows * cols)), dtype=torch.bfloat16).reshape(rows, cols)
    return (data[:128, 128:256].float() * 1024).bfloat16().contiguous()


def test_watch_residual_spill_reclaims_cuda_cache_after_clear_and_before_gate_set(monkeypatch):
    timeline = []
    holder = [SimpleNamespace(device=torch.device("cuda", 0))]
    gate = dataflow.SpillGate()

    class _FakeSpill:
        def __init__(self, expected_holder, expected_gate):
            self._device = torch.device("cuda", 0)
            self._holder = expected_holder
            self._gate = expected_gate

        def wait(self):
            assert len(self._holder) == 1
            assert not self._gate.is_set()
            timeline.append("spill.wait")

    active_holder = [holder]
    active_gate = [gate]

    def _fake_set_device(dev):
        assert dev == torch.device("cuda", 0)
        assert active_holder[0] == [], "boundary_holder must be cleared before set_device/empty_cache"
        assert not active_gate[0].is_set(), "spill_gate must NOT be set before set_device/empty_cache"
        timeline.append("cuda.set_device")

    def _fake_empty_cache():
        assert active_holder[0] == [], "boundary_holder must be empty before empty_cache"
        assert not active_gate[0].is_set(), "spill_gate must NOT be set before empty_cache"
        timeline.append("cuda.empty_cache")

    orig_set = gate.set

    def _tracked_gate_set():
        timeline.append("spill_gate.set")
        orig_set()

    monkeypatch.setattr(torch.cuda, "set_device", _fake_set_device)
    monkeypatch.setattr(torch.cuda, "empty_cache", _fake_empty_cache)
    monkeypatch.setattr(gate, "set", _tracked_gate_set)

    ergo_run._watch_residual_spill(_FakeSpill(holder, gate), holder, gate, torch.device("cuda", 0))
    assert holder == []
    assert gate.is_set() and not gate.has_error()
    assert timeline == ["spill.wait", "cuda.set_device", "cuda.empty_cache", "spill_gate.set"]

    # Also verify device inference from boundary_holder[0].device when device arg is omitted.
    timeline.clear()
    holder2 = [SimpleNamespace(device=torch.device("cuda", 0))]
    gate2 = dataflow.SpillGate()
    active_holder[0] = holder2
    active_gate[0] = gate2
    orig_set2 = gate2.set
    monkeypatch.setattr(gate2, "set", lambda: (timeline.append("spill_gate.set"), orig_set2()))
    ergo_run._watch_residual_spill(_FakeSpill(holder2, gate2), holder2, gate2)
    assert holder2 == [] and gate2.is_set()
    assert timeline == ["spill.wait", "cuda.set_device", "cuda.empty_cache", "spill_gate.set"]

    # CPU tensor path must NOT invoke torch.cuda.empty_cache().
    cpu_calls = []
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: cpu_calls.append("empty_cache"))
    cpu_holder = [torch.empty((2, 2), dtype=torch.float32)]
    cpu_gate = dataflow.SpillGate()
    cpu_spill = SimpleNamespace(_device=torch.device("cpu"), wait=lambda: None)
    ergo_run._watch_residual_spill(cpu_spill, cpu_holder, cpu_gate)
    assert cpu_holder == [] and cpu_gate.is_set() and cpu_calls == []


def test_watch_residual_spill_fails_closed_when_empty_cache_raises(monkeypatch):
    holder = [SimpleNamespace(device=torch.device("cuda", 0))]
    gate = dataflow.SpillGate()
    spill = SimpleNamespace(_device=torch.device("cuda", 0), wait=lambda: None)

    monkeypatch.setattr(torch.cuda, "set_device", lambda dev: None)
    monkeypatch.setattr(torch.cuda, "empty_cache", Mock(side_effect=RuntimeError("CUDA reclaim fault")))

    ergo_run._watch_residual_spill(spill, holder, gate, torch.device("cuda", 0))
    assert holder == []
    assert not gate.is_set()
    assert gate.has_error()
    with pytest.raises(RuntimeError, match="CUDA reclaim fault"):
        gate.check_error()


def test_is_wsl2_detection(monkeypatch):
    monkeypatch.setattr(os, "uname", lambda: SimpleNamespace(release="6.8.0-45-generic"))
    monkeypatch.setattr(os.path, "exists", lambda p: False)
    assert ergo_run._is_wsl2() is False

    monkeypatch.setattr(os, "uname", lambda: SimpleNamespace(release="6.6.87.2-microsoft-standard-WSL2"))
    assert ergo_run._is_wsl2() is True

    monkeypatch.setattr(os, "uname", lambda: SimpleNamespace(release="6.8.0-generic"))
    monkeypatch.setattr(os.path, "exists", lambda p: p == "/dev/dxg")
    assert ergo_run._is_wsl2() is True


def test_compute_cuda_budget_wsl2_vs_bare_metal_and_small_gpu():
    gib = 1 << 30
    total = 96 * gib

    # Bare-metal Linux uses full available min(total, free + reserved).
    assert ergo_run._compute_cuda_budget(94 * gib, total, 0, wsl2=False) == 94 * gib
    assert ergo_run._compute_cuda_budget(90 * gib, total, 8 * gib, wsl2=False) == 96 * gib

    # WSL2 on 96 GiB GPU leaves >= 6 GiB below total and >= 4 GiB below free + reserved.
    budget_high_free = ergo_run._compute_cuda_budget(95 * gib, total, 0, wsl2=True)
    assert budget_high_free == 90 * gib
    assert total - budget_high_free == 6 * gib
    assert (95 * gib) - budget_high_free >= 4 * gib

    # WSL2 when another process consumes VRAM leaves >= 4 GiB below free + reserved.
    budget_partial = ergo_run._compute_cuda_budget(80 * gib, total, 2 * gib, wsl2=True)
    assert budget_partial == 78 * gib
    assert (82 * gib) - budget_partial == 4 * gib

    # Small test GPU (e.g. 4 GiB) clamps headroom cleanly to a sane positive fraction.
    small_total = 4 * gib
    small_budget = ergo_run._compute_cuda_budget(int(3.5 * gib), small_total, 0, wsl2=True)
    assert 0 < small_budget < int(3.5 * gib)
    assert 0.5 < (small_budget / small_total) < 0.9


def test_wavefront_init_applies_wsl2_budget_and_logs_runtime_hardening(tmp_path, monkeypatch):
    gib = 1 << 30
    total = 96 * gib
    free = 95 * gib
    fractions = []
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda: (free, total))
    monkeypatch.setattr(torch.cuda, "memory_reserved", lambda: 0)
    monkeypatch.setattr(torch.cuda, "set_per_process_memory_fraction", lambda frac: fractions.append(frac))
    monkeypatch.setattr(ergo_run.forward, "load_family", lambda *a, **kw: SimpleNamespace(device=torch.device("cpu")))
    monkeypatch.setattr(ergo_run, "Source", lambda snap: SimpleNamespace())
    monkeypatch.setattr(ergo_run, "load_token_records", lambda *a, **kw: [{"input_ids": [1, 2]}])

    identity = dict(source_revision=recipe.SOURCE_REVISION)
    for is_wsl, expected_budget in ((True, 90 * gib), (False, 95 * gib)):
        root = tmp_path / f"wsl-{is_wsl}"
        root.mkdir()
        monkeypatch.setattr(ergo_run, "_is_wsl2", lambda flag=is_wsl: flag)
        args = SimpleNamespace(root=root, reference=tmp_path, snapshot=tmp_path, corpus=tmp_path)
        wf = ergo_run.Wavefront(args, identity, runtime_diagnostics={"wsl2": is_wsl})
        assert wf.cuda_budget == expected_budget
    assert fractions == [(90 * gib) / total, (95 * gib) / total]


def test_configure_wsl2_cuda_blocking_sync_and_faulthandler(monkeypatch):
    # Non-WSL2 skips libcudart completely.
    monkeypatch.setattr(ergo_run, "_load_libcudart", Mock(side_effect=AssertionError("must not load")))
    res = ergo_run._configure_wsl2_cuda_blocking_sync(wsl2=False)
    assert res == {"wsl2": False, "status": "skipped_non_wsl2"}

    # WSL2 with missing libcudart degrades gracefully.
    monkeypatch.setattr(ergo_run, "_load_libcudart", lambda: (None, None))
    res = ergo_run._configure_wsl2_cuda_blocking_sync(wsl2=True)
    assert res == {"wsl2": True, "status": "libcudart_unavailable"}

    # WSL2 with libcudart returning success (0).
    calls = []

    class _FakeCFn:
        def __init__(self, fn):
            self._fn = fn
            self.argtypes = None
            self.restype = None

        def __call__(self, *args):
            return self._fn(*args)

    class _FakeCudart:
        def __init__(self, rc):
            self._rc = rc
            self.last_error_cleared = 0
            self.cudaSetDeviceFlags = _FakeCFn(self._set_flags)
            self.cudaGetLastError = _FakeCFn(self._get_last_error)

        def _set_flags(self, flags):
            calls.append(flags)
            return self._rc

        def _get_last_error(self):
            self.last_error_cleared += 1
            return 0

    ok_lib = _FakeCudart(0)
    monkeypatch.setattr(ergo_run, "_load_libcudart", lambda: (ok_lib, "libcudart.so.13"))
    res = ergo_run._configure_wsl2_cuda_blocking_sync(wsl2=True)
    assert res["status"] == "applied"
    assert res["flags"] == ergo_run.CUDA_DEVICE_SCHEDULE_BLOCKING_SYNC
    assert calls == [0x04]
    assert ok_lib.last_error_cleared == 0

    # WSL2 tolerating cudaErrorSetOnActiveProcess (CUDA 12/13 = 708, legacy = 36) and clearing sticky error.
    for code in (708, 36):
        active_lib = _FakeCudart(code)
        monkeypatch.setattr(ergo_run, "_load_libcudart", lambda lib=active_lib: (lib, "libcudart.so.13"))
        res = ergo_run._configure_wsl2_cuda_blocking_sync(wsl2=True)
        assert res["status"] == "already_active" and res["cuda_error"] == code
        assert active_lib.last_error_cleared == 1

    # faulthandler enable + SIGUSR1 registration.
    fh_calls = []
    monkeypatch.setattr(ergo_run.faulthandler, "enable", lambda: fh_calls.append("enable"))
    monkeypatch.setattr(
        ergo_run.faulthandler,
        "register",
        lambda sig, all_threads=False: fh_calls.append(("register", sig, all_threads)),
    )
    fh = ergo_run._enable_faulthandler()
    assert fh == {"enabled": True, "sigusr1_registered": True}
    assert fh_calls == ["enable", ("register", signal.SIGUSR1, True)]

    # faulthandler tolerates unsupported stream environments without crashing.
    monkeypatch.setattr(ergo_run.faulthandler, "enable", Mock(side_effect=ValueError("no fileno")))
    monkeypatch.setattr(ergo_run.faulthandler, "register", Mock(side_effect=OSError("unsupported")))
    assert ergo_run._enable_faulthandler() == {"enabled": False, "sigusr1_registered": False}


def test_expert_source_lazy_buffers_and_pread_fadvise(tmp_path, monkeypatch):
    monkeypatch.setattr(recipe, "EXPERTS", 3)
    monkeypatch.setattr(recipe, "HIDDEN", 4)
    shapes = ((4, 4096), (4096, 4))
    nbytes = 4 * 4096 * 2
    header_pad = 64

    up_data = torch.arange(3 * 4 * 4096, dtype=torch.int32).remainder(127).to(torch.bfloat16).reshape(3, 4, 4096)
    down_data = (torch.arange(3 * 4096 * 4, dtype=torch.int32).remainder(113) - 50).to(torch.bfloat16).reshape(3, 4096, 4)

    up_file = tmp_path / "up.bin"
    down_file = tmp_path / "down.bin"
    up_file.write_bytes(b"\x00" * header_pad + up_data.view(torch.uint8).numpy().tobytes())
    down_file.write_bytes(b"\x00" * header_pad + down_data.view(torch.uint8).numpy().tobytes())

    descs = {
        "layers.1.feed_forward.up_proj": {
            "shape": [3, *shapes[0]],
            "dtype": "BF16",
            "data_offsets": [0, 3 * nbytes],
        },
        "layers.1.feed_forward.down_proj": {
            "shape": [3, *shapes[1]],
            "dtype": "BF16",
            "data_offsets": [0, 3 * nbytes],
        },
    }
    checkpoint = SimpleNamespace(
        snapshot=tmp_path,
        index={
            "layers.1.feed_forward.up_proj": "up.bin",
            "layers.1.feed_forward.down_proj": "down.bin",
        },
        header_offsets={"up.bin": header_pad, "down.bin": header_pad},
        descriptor=lambda key: descs[key],
    )
    family = SimpleNamespace(checkpoint=checkpoint, device=torch.device("cpu"))

    fadvise_calls = []
    if hasattr(os, "posix_fadvise"):
        orig_fadvise = os.posix_fadvise

        def _spy_fadvise(fd, offset, length, advice):
            fadvise_calls.append((fd, offset, length, advice))
            return orig_fadvise(fd, offset, length, advice)

        monkeypatch.setattr(os, "posix_fadvise", _spy_fadvise)
    else:
        monkeypatch.setattr(os, "POSIX_FADV_DONTNEED", 4, raising=False)
        monkeypatch.setattr(
            os,
            "posix_fadvise",
            lambda fd, offset, length, advice: fadvise_calls.append((fd, offset, length, advice)),
            raising=False,
        )

    with dataflow.ExpertSource(family, 1) as source:
        # Lazy allocation: __init__ must NOT allocate host/gpu direct buffers!
        assert source.host == [] and source.gpu == []

        # read_host (used by ExpertPrefetcher) must NOT allocate direct buffers either!
        caller_pair = (
            torch.empty(shapes[0], dtype=torch.bfloat16),
            torch.empty(shapes[1], dtype=torch.bfloat16),
        )
        got_up, got_down = source.read_host(0, caller_pair)
        assert source.host == [] and source.gpu == []
        assert torch.equal(got_up, up_data[0])
        assert torch.equal(got_down, down_data[0])
        assert len(fadvise_calls) == 2
        expected_flag = os.POSIX_FADV_DONTNEED
        assert fadvise_calls == [
            (source.extents[0][0], header_pad, nbytes, expected_flag),
            (source.extents[1][0], header_pad, nbytes, expected_flag),
        ]

        # First direct __call__ lazily allocates host + gpu buffers and invokes posix_fadvise.
        fadvise_calls.clear()
        direct_up, direct_down = source(1)
        assert len(source.host) == 2 and len(source.gpu) == 2
        assert torch.equal(direct_up, up_data[1])
        assert torch.equal(direct_down, down_data[1])
        assert fadvise_calls == [
            (source.extents[0][0], header_pad + nbytes, nbytes, expected_flag),
            (source.extents[1][0], header_pad + nbytes, nbytes, expected_flag),
        ]

        # OSError from posix_fadvise must be safely ignored without breaking reads.
        monkeypatch.setattr(os, "posix_fadvise", Mock(side_effect=OSError(errno.EINVAL, "not supported")))
        up2, down2 = source(2)
        assert torch.equal(up2, up_data[2]) and torch.equal(down2, down_data[2])


def test_group_committer_invokes_fadvise_dontneed_on_committed_stage_files(operands, tmp_path, monkeypatch):
    native = torch.cat((operands, operands.T), dim=1)
    stages = Stages(tmp_path / "stages", "fadvise-commit-test")
    stage = "ergo-l01-experts-000"
    records = []
    metrics = []
    for expert in range(experts.GROUP_SIZE):
        names = experts.module_names(1, expert)
        values = {}
        for name, matrix in zip(names, (native, native.T.contiguous()), strict=True):
            geometry = dict(in_features=matrix.shape[0], out_features=matrix.shape[1],
                            stored_out_features=matrix.shape[1], codebook="mul1")
            values.update(make_packed(name, geometry, 4))
            metrics.append(dict(module=name, bits=4, heldout_passed=True, heldout_nmse=0.002))
        records.append((expert, values))

    fadvise_calls = []
    monkeypatch.setattr(
        dataflow,
        "_fadvise_dontneed",
        lambda fd, offset=0, length=0: fadvise_calls.append((fd, offset, length)),
    )
    delivered = []
    committer = experts.GroupCommitter(stages, 1, lambda *a: delivered.append(a))
    committer.submit(stage, 0, experts.GROUP_SIZE, records, {"metrics": metrics})
    committer.finish()

    assert len(delivered) == 1
    assert len(fadvise_calls) >= 1
    assert all(offset == 0 and length == 0 for _, offset, length in fadvise_calls)


def test_experts_gamma_transfer_uses_non_blocking_only_when_pinned():
    seen_non_blocking = []

    class _SpyGamma:
        def __init__(self, tensor, *, pinned):
            self._tensor = tensor
            self._pinned = pinned

        def is_pinned(self):
            return self._pinned

        def to(self, device, non_blocking=False):
            seen_non_blocking.append((device, non_blocking))
            return self._tensor

    class _FakeCudaDevice:
        type = "cuda"

    # Exercise the exact expression used in experts.py (_score_with / _fit_down_with).
    pageable = _SpyGamma(torch.ones(4), pinned=False)
    pinned = _SpyGamma(torch.ones(4), pinned=True)
    dev = _FakeCudaDevice()

    pageable.to(dev, non_blocking=dev.type == "cuda" and pageable.is_pinned())
    pinned.to(dev, non_blocking=dev.type == "cuda" and pinned.is_pinned())
    assert seen_non_blocking == [(dev, False), (dev, True)]

    # Verify experts.py source has zero raw `gamma.to(dev, non_blocking=dev.type == "cuda")` calls left.
    source_text = Path(experts.__file__).read_text()
    assert 'gamma.to(dev, non_blocking=dev.type == "cuda")' not in source_text
    assert source_text.count('gamma.to(dev, non_blocking=dev.type == "cuda" and gamma.is_pinned())') == 2


def test_run_maxq_sh_exports_hardened_allocator_and_thread_caps():
    script = (Path(ergo_run.__file__).parent / "run-maxq.sh").read_text()
    expected_alloc = "expandable_segments:False,garbage_collection_threshold:0.88,max_split_size_mb:512"
    assert f"PYTORCH_ALLOC_CONF={expected_alloc}" in script
    assert f"PYTORCH_CUDA_ALLOC_CONF={expected_alloc}" in script
    assert "expandable_segments:True" not in script
    assert "OMP_NUM_THREADS=2" in script
    assert "MKL_NUM_THREADS=2" in script
    assert "OPENBLAS_NUM_THREADS=2" in script
    assert "PYTHONFAULTHANDLER=1" in script
