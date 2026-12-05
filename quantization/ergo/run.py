"""Run a single recoverable, full-corpus K8-causal Ergo MC wavefront on MaxQ."""
from __future__ import annotations

import argparse
from contextlib import contextmanager
import ctypes
import ctypes.util
from datetime import datetime, timezone
import faulthandler
import fcntl
import json
import os
from pathlib import Path
import signal
import socket
import shutil
import subprocess
import sys
import threading
import time
import uuid

import torch

from ergo import forward, lineage, recipe, down_qualification
from ergo.experts import fit_experts
from ergo.dataflow import (
    ExpertSource,
    InputBank,
    ResidualSpill,
    RowTransfer,
    SlotReplay,
    SpillGate,
    async_write_activations,
    load_core_layer,
    prefetch_stage_records,
)
from ergo.hessian import FastHessianAccumulator
from ergo.routing import ErgoRoutes, candidates, collect_routes
from ergo.export import DirectMCWriter, Source
from ergo.production_core import fit_core
from ergo.transfer import push_group, receiver_ssh
from ernie55_flash.identity import SHARED_FILES, check_diagnosis, committed_files, digest, fork_identity, read
from hy4_flash.run import raw as core_raw
from kimi_k3.uniform_k2.storage import atomic_json, sha256_file
from panel_corpus import load_token_records


REPO = Path(__file__).resolve().parents[2]
CORPUS_SHA = "0c7e3c09782f014ebddaf940c66d1596f69dfdd22729a248b19b57e63bbdf490"
SPLITS = ("calibration", "heldout")
NUMERICAL_FILES = [
    "quantization/ergo/" + f + ".py" for f in
    ("recipe", "forward", "preflight", "run", "routing", "experts", "production_core",
     "prepare_corpus", "resplit", "extension", "export", "transfer", "handoff", "publish",
     "dataflow", "norm_objective", "hessian", "down_qualification", "lineage")
] + ["quantization/" + f for f in (
    "panel_corpus.py", "inkling2/numerical.py", "hy4_flash/run.py", "hy4_flash/gates.py",
    "hy4_flash/storage.py", "ernie55_flash/routing.py", "kimi_k3/uniform_k2/storage.py",
    "kimi_k3/core_k6/storage.py", "hy4_flash/handoff.py", "inkling2/handoff.py",
    "ernie55_flash/identity.py")] + list(SHARED_FILES) + ["quantization/ergo/run-maxq.sh"]

CUDA_DEVICE_SCHEDULE_BLOCKING_SYNC = 0x04
CUDA_ERROR_SET_ON_ACTIVE_PROCESS_CODES = frozenset((36, 708))
_WSL2_TOTAL_HEADROOM_BYTES = 6 << 30
_WSL2_AVAILABLE_HEADROOM_BYTES = 4 << 30


def now():
    return datetime.now(timezone.utc).isoformat()


def _is_wsl2() -> bool:
    """Return True when running under WSL2 (Microsoft kernel release or /dev/dxg)."""
    try:
        if "microsoft" in os.uname().release.lower():
            return True
    except (AttributeError, OSError):
        pass
    return os.path.exists("/dev/dxg")


def _compute_cuda_budget(free: int, total: int, reserved: int, *, wsl2: bool) -> int:
    """Compute PyTorch caching-allocator budget, preserving WDDM headroom on WSL2."""
    base = min(total, free + reserved)
    if not wsl2:
        return base
    if total <= 0 or base <= 0:
        return max(0, base)
    # Leave ~6 GiB below total and ~4 GiB below free+reserved on large GPUs so
    # PyTorch's caching allocator reclaims slabs before WDDM hits 0 free VRAM,
    # clamped proportionally so small test GPUs keep a sane positive fraction.
    total_headroom = min(_WSL2_TOTAL_HEADROOM_BYTES, total // 8)
    avail_headroom = min(_WSL2_AVAILABLE_HEADROOM_BYTES, base // 10)
    return max(1, min(total - total_headroom, base - avail_headroom))


def _enable_faulthandler() -> dict:
    """Enable traceback dumps on fatal signals and SIGUSR1 across all threads."""
    status = {"enabled": False, "sigusr1_registered": False}
    try:
        faulthandler.enable()
        status["enabled"] = True
    except (OSError, RuntimeError, ValueError):
        pass
    sigusr1 = getattr(signal, "SIGUSR1", None)
    register = getattr(faulthandler, "register", None)
    if sigusr1 is not None and register is not None:
        try:
            register(sigusr1, all_threads=True)
            status["sigusr1_registered"] = True
        except (OSError, RuntimeError, ValueError):
            pass
    return status


def _load_libcudart():
    """Attempt to load libcudart via ctypes without initializing PyTorch CUDA state."""
    candidates = []
    found = ctypes.util.find_library("cudart")
    if found:
        candidates.append(found)
    cuda_home = os.environ.get("CUDA_HOME")
    if cuda_home:
        candidates.append(str(Path(cuda_home) / "lib64" / "libcudart.so"))
    torch_lib = Path(torch.__file__).resolve().parent / "lib"
    if torch_lib.is_dir():
        for p in sorted(torch_lib.glob("libcudart*.so*")):
            candidates.append(str(p))
    candidates.extend(("libcudart.so", "libcudart.so.13", "libcudart.so.12"))
    seen = set()
    for name in candidates:
        if not name or name in seen:
            continue
        seen.add(name)
        try:
            lib = ctypes.CDLL(name)
            if hasattr(lib, "cudaSetDeviceFlags"):
                return lib, name
        except OSError:
            continue
    return None, None


def _configure_wsl2_cuda_blocking_sync(*, wsl2: bool | None = None) -> dict:
    """Request cudaDeviceScheduleBlockingSync before CUDA init on WSL2 so sync sleeps instead of spinning."""
    is_wsl = _is_wsl2() if wsl2 is None else bool(wsl2)
    if not is_wsl:
        return {"wsl2": False, "status": "skipped_non_wsl2"}
    lib, lib_name = _load_libcudart()
    if lib is None:
        return {"wsl2": True, "status": "libcudart_unavailable"}
    try:
        set_flags = lib.cudaSetDeviceFlags
        set_flags.argtypes = [ctypes.c_uint]
        set_flags.restype = ctypes.c_int
        rc = int(set_flags(CUDA_DEVICE_SCHEDULE_BLOCKING_SYNC))
    except (AttributeError, OSError, ctypes.ArgumentError) as exc:
        return {"wsl2": True, "status": "error", "library": lib_name, "detail": str(exc)}
    if rc == 0:
        return {
            "wsl2": True,
            "status": "applied",
            "library": lib_name,
            "flags": CUDA_DEVICE_SCHEDULE_BLOCKING_SYNC,
        }
    # Clear the thread-local sticky CUDA runtime error slot so subsequent PyTorch calls stay clean.
    get_last_error = getattr(lib, "cudaGetLastError", None)
    if get_last_error is not None:
        try:
            get_last_error.argtypes = []
            get_last_error.restype = ctypes.c_int
            get_last_error()
        except (OSError, ctypes.ArgumentError):
            pass
    if rc in CUDA_ERROR_SET_ON_ACTIVE_PROCESS_CODES:
        return {"wsl2": True, "status": "already_active", "library": lib_name, "cuda_error": rc}
    return {"wsl2": True, "status": "error", "library": lib_name, "cuda_error": rc}


def _watch_residual_spill(spill, boundary_holder, spill_gate, device=None):
    """Release boundary_gpu, reclaim cached VRAM, and enable W=4 slots only when ResidualSpill succeeds."""
    try:
        spill.wait()
        target = device
        if target is None:
            if boundary_holder and hasattr(boundary_holder[0], "device"):
                target = boundary_holder[0].device
            else:
                target = getattr(spill, "_device", None)
        target_device = torch.device(target) if target is not None else None
        boundary_holder.clear()
        if target_device is not None and target_device.type == "cuda":
            torch.cuda.set_device(target_device)
            torch.cuda.empty_cache()
    except BaseException as exc:
        # Never enable extra worker slots on spill or cache-reclaim failure;
        # propagate the error immediately so fit_experts aborts and layer() cleans up.
        spill_gate.fail(exc)
        return
    spill_gate.set()


def _git_head_or_none(repo: Path) -> str | None:
    try:
        head = subprocess.check_output(
            ["git", "-C", str(repo), "rev-parse", "HEAD"],
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
        return head if lineage.HEX40.fullmatch(head) else None
    except (OSError, subprocess.SubprocessError):
        return None


class _LineageWriter:
    """Route already-sealed predecessor groups to their immutable writer; seal new work under active identity."""

    def __init__(self, current, predecessors):
        self.current = current
        self.predecessors = tuple(predecessors)

    def owner_for(self, label):
        owners = [w for w in (self.current, *self.predecessors) if label in w.state["groups"]]
        if len(owners) > 1:
            raise ValueError(f"duplicate sealed group {label} across lineage writers")
        return owners[0] if owners else self.current

    def write_experts(self, layer, start, stop, packed_refs):
        return self.current.write_experts(layer, start, stop, packed_refs)

    def write_block(self, layer, *, k4, k8, k6):
        return self.current.write_block(layer, k4=k4, k8=k8, k6=k6)


def frozen_identity(args):
    if (socket.gethostname().split(".")[0].lower() != "maxq"
            or os.environ.get("NVIDIA_TF32_OVERRIDE") != "0"
            or os.environ.get("TORCH_ALLOW_TF32_CUBLAS_OVERRIDE") != "0"):
        raise ValueError("production requires the MaxQ runtime and explicit IEEE FP32 GEMM policy")
    corpus = read(args.corpus / "manifest.json")
    gate = read(args.preflight)
    expected = [(i, record, rows) for i in range(4) for record, rows in
                (("cal-001", 545), ("lc-16k-cal-01/w00", 73))]
    actual = [(r["layer"], r["record"], r["rows"]) for r in gate["checks"] if r.get("bitwise") is True]
    if (sha256_file(args.corpus / "manifest.json") != CORPUS_SHA or gate["corpus_sha256"] != CORPUS_SHA
            or gate["source"] != recipe.SOURCE_REPO or gate["revision"] != recipe.SOURCE_REVISION
            or gate["torch"] != torch.__version__ or gate["cuda"] != torch.version.cuda
            or gate["gpu"] != torch.cuda.get_device_name(0) or actual != expected or len(gate["checks"]) != 8):
        raise ValueError("production requires the exact official quant-toolchain forward qualification")
    fork = fork_identity(REPO)
    subprocess.run(["git", "-C", str(REPO / "third_party/gptqmodel"), "merge-base",
                    "--is-ancestor", down_qualification.NUM_FIX_R2, "HEAD"], check=True)
    extension = read(args.extension)
    library = args.extension.parent / extension["library"]
    if (library.parent != args.extension.parent or extension["torch"] != torch.__version__
            or extension["cuda"] != torch.version.cuda or extension["architecture"] != "12.0"
            or extension["fork"] != fork["revision"] or sha256_file(library) != extension["sha256"]):
        raise ValueError("prebuilt EXL3 library differs from the committed fork, runtime or SM120 target")
    code = committed_files(REPO, *NUMERICAL_FILES)
    software = dict(torch=torch.__version__, cuda=torch.version.cuda, gpu=gate["gpu"])
    producer_revision = subprocess.check_output(["git", "-C", str(REPO), "rev-parse", "HEAD"], text=True).strip()
    bound = down_qualification.binding(
        producer_revision=producer_revision, fork=fork, extension=extension,
        extension_receipt_sha256=sha256_file(args.extension), code=code,
        reference=forward.REFERENCE_FILES, software=software)
    if (args.snapshot.name != recipe.SOURCE_REVISION
            or sha256_file(args.snapshot / "config.json") != recipe.CONFIG_SHA256
            or sha256_file(args.snapshot / "model.safetensors.index.json") != recipe.INDEX_SHA256):
        raise ValueError("Ergo source configuration differs from qualification")
    norm_eps = read(args.snapshot / "config.json")["rms_norm_eps"]
    try:
        qualification = down_qualification.validate_receipt(
            args.down_qualification, args.down_qualification_sha256, bound,
            norm_eps=norm_eps)
    except ValueError:
        resume_from = getattr(args, "resume_from_identity", None)
        if not resume_from and not (args.root / "lineage.json").exists():
            raise
        qualification = lineage.validate_orchestration_upgrade_qualification(
            root=args.root,
            resume_from_identity=resume_from,
            receipt_path=args.down_qualification,
            expected_sha=args.down_qualification_sha256,
            current_bound=bound,
            current_code=code,
            current_fork=fork,
            current_extension=extension,
            norm_eps=norm_eps,
        )
    torch.ops.load_library(str(library))
    return dict(source_repo=recipe.SOURCE_REPO, source_revision=recipe.SOURCE_REVISION,
                corpus_sha256=CORPUS_SHA, dataset=corpus["dataset"], components=corpus["components"],
                component_order=corpus["component_order"], contract=corpus["contract"],
                splits={s: {k: corpus["splits"][s][k] for k in ("count", "tokens", "token_stream_sha256")}
                        for s in ("calibration", "screening", "heldout")},
                code=code, gptqmodel=fork, extension=extension,
                reference=forward.REFERENCE_FILES, preflight_sha256=sha256_file(args.preflight),
                down_qualification_sha256=qualification,
                software=software,
                seed=787, sigma_reg=.025, codebook="mul1", codebook_multiplier=0x83DCD12D,
                down_objective=dict(routed_calibration="native-route-gamma-times-inverse-native-rms",
                                    shared_calibration="unit-route-times-inverse-native-rms",
                                    routed_heldout=recipe.DOWN_GATE, shared_heldout="native-shared-post-rmsnorm",
                                    raw_nmse="diagnostic", limits={"4": .01, "6": .001, "8": .0001}),
                upstream_activations="k8-compact", core_bits=[8, 6], expert_bits=4)


@contextmanager
def session(args, identity):
    root = args.root
    root.mkdir(parents=True, exist_ok=True)
    resume_from = getattr(args, "resume_from_identity", None)
    with (root / "producer.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        frozen = root / "identity.json"
        attempt = root / "attempt.json"
        key = digest(identity)
        new_transition = None
        if frozen.exists():
            run_lineage = lineage.load_lineage(root)
            active_identity = run_lineage.active_identity if run_lineage is not None else read(frozen)
            active_key = run_lineage.active_key if run_lineage is not None else digest(active_identity)
            if resume_from is not None:
                if (root / "encoding-complete.json").exists():
                    raise ValueError("this production run has already completed")
                if not isinstance(resume_from, str) or not lineage.HEX64.fullmatch(resume_from) or resume_from != active_key:
                    raise ValueError("requested --resume-from-identity differs from the active recorded identity")
                if key == active_key:
                    raise ValueError("--resume-from-identity matches the active identity; omit it for same-identity resume")
                if args.diagnosis is None:
                    raise ValueError("orchestration upgrade requires --diagnosis explaining the transition")
                if not attempt.exists():
                    raise ValueError("orchestration upgrade requires a prior production attempt")
                prior = read(attempt)
                if prior.get("identity_sha256") != active_key:
                    raise ValueError("unrelated production attempt")
                diag_path = Path(args.diagnosis)
                diag = read(diag_path)
                if not isinstance(diag, dict):
                    raise ValueError("orchestration upgrade diagnosis must be a JSON object")
                parent_head = diag.get("parent_head")
                if parent_head is None and run_lineage is not None:
                    parent_head = run_lineage.transitions[-1].get("child_head")
                run_lineage = lineage.record_transition(
                    root,
                    parent_identity=active_identity,
                    child_identity=identity,
                    prior_attempt=prior,
                    diagnosis_path=diag_path,
                    diagnosis=diag,
                    parent_head=parent_head,
                    child_head=_git_head_or_none(REPO),
                    repo=REPO,
                )
                new_transition = run_lineage.transitions[-1]
            else:
                if active_identity != identity:
                    raise ValueError("refusing to resume after producer identity changed")
                if (root / "encoding-complete.json").exists():
                    raise ValueError("this production run has already completed")
                if attempt.exists():
                    prior = read(attempt)
                    prior_key = prior.get("identity_sha256")
                    if prior_key != key:
                        # Recover cleanly if a prior orchestration upgrade crashed right after
                        # committing lineage.json and before updating attempt.json.
                        last_tr = run_lineage.transitions[-1] if run_lineage is not None else None
                        if (last_tr is not None
                                and last_tr["child_identity_sha256"] == key
                                and prior_key == last_tr["parent_identity_sha256"]
                                and digest(prior) == last_tr["failure_sha256"]):
                            failure_archive = root / "failures" / (digest(prior) + ".json")
                            if not failure_archive.exists():
                                atomic_json(failure_archive, prior)
                            new_transition = last_tr
                        else:
                            raise ValueError("unrelated production attempt")
                    elif prior["status"] in ("running", "failed"):
                        if args.diagnosis is None:
                            raise ValueError("resume needs the root cause and resolution for this interrupted attempt")
                        check_diagnosis(prior, read(args.diagnosis), key)
                        atomic_json(root / "failures" / (digest(prior) + ".json"), prior)
        else:
            if resume_from is not None:
                raise ValueError("--resume-from-identity requires an existing production root with identity.json")
            if set(root.iterdir()) != {root / "producer.lock"}:
                raise ValueError("unidentified state exists under a new production root")
            atomic_json(frozen, identity)
            if (root / "encoding-complete.json").exists():
                raise ValueError("this production run has already completed")
        current = dict(identity_sha256=key, started_at=now(), id=uuid.uuid4().hex, status="running")
        if new_transition is not None:
            current["resume_lineage"] = {
                "parent_identity_sha256": new_transition["parent_identity_sha256"],
                "parent_head": new_transition["parent_head"],
                "child_identity_sha256": new_transition["child_identity_sha256"],
                "child_head": new_transition["child_head"],
                "diagnosis_sha256": new_transition["diagnosis_sha256"],
                "reason": new_transition["reason"],
            }
        atomic_json(attempt, current)
        if new_transition is not None:
            event_row = dict(
                event="resume_lineage",
                time=now(),
                identity_sha256=key,
                parent_identity_sha256=new_transition["parent_identity_sha256"],
                parent_head=new_transition["parent_head"],
                child_identity_sha256=new_transition["child_identity_sha256"],
                child_head=new_transition["child_head"],
                diagnosis_sha256=new_transition["diagnosis_sha256"],
                reason=new_transition["reason"],
            )
            with (root / "events.jsonl").open("a") as f:
                f.write(json.dumps(event_row, sort_keys=True) + "\n")
            print(json.dumps(event_row, sort_keys=True), flush=True)
        try:
            yield
        except BaseException as exc:
            atomic_json(attempt, current | {"status": "failed", "error": type(exc).__name__, "detail": str(exc)})
            raise
        else:
            atomic_json(attempt, current | {"status": "closed"})


class Wavefront:
    def __init__(self, args, identity, *, runtime_diagnostics=None):
        self.args = args
        self.identity = identity
        self.key = digest(identity)
        self.lineage = lineage.load_lineage(args.root)
        if self.lineage is not None:
            if self.lineage.active_key != self.key or self.lineage.active_identity != self.identity:
                raise ValueError("Wavefront producer identity differs from active lineage")
            self.accepted_identities = self.lineage.accepted_keys
            predecessor_keys = self.lineage.predecessor_keys
        else:
            self.accepted_identities = frozenset((self.key,))
            predecessor_keys = ()
        # Bound the caching allocator to the physical budget observed after
        # CUDA context creation, leaving explicit WDDM headroom on WSL2.
        free, total = torch.cuda.mem_get_info()
        reserved = torch.cuda.memory_reserved()
        wsl2 = _is_wsl2()
        self.cuda_budget = _compute_cuda_budget(free, total, reserved, wsl2=wsl2)
        torch.cuda.set_per_process_memory_fraction(self.cuda_budget / total)
        admission_fields = dict(
            torch_budget_bytes=self.cuda_budget,
            driver_available_bytes=free,
            driver_total_bytes=total,
            wsl2=wsl2,
        )
        if runtime_diagnostics is not None:
            admission_fields["runtime_hardening"] = runtime_diagnostics
        self.event("device_admission", **admission_fields)
        self.stages = lineage.ErgoStages(args.root / "stages", self.key, predecessor_identities=predecessor_keys)
        self.family = forward.load_family(args.reference, args.snapshot, "cuda:0")
        self.source = Source(args.snapshot)
        self.rows = {s: load_token_records(args.corpus, s, full=True) for s in SPLITS}
        self.counts = {s: len(self.rows[s]) for s in SPLITS}
        self.tokens = {s: sum(len(r["input_ids"]) for r in self.rows[s]) for s in SPLITS}
        self.frontier = args.root / "frontier.json"

    def disk_admission(self):
        # Old + new FP32 residual boundaries, BF16 o-input, and the FP32
        # post-attention boundary coexist until the next frontier commits.
        rows = sum(self.tokens.values())
        banks = rows * recipe.HIDDEN * (4 + 4 + 2 + 4)
        # One layer of packed expert stage plus a closed group awaiting transfer.
        layer_size = self.source.audit["payload_components"]["shared_k4"] // (recipe.LAYERS - 1)
        outer = self.source.audit["payload_components"]["shared_native"] + sum(
            r.packed_bytes(8) + r.packed_bytes(6) + 2 * r.shape[0] * r.shape[1]
            for key, r in self.source.roles.items() if key == "output.weight")
        ceiling = banks + 2 * layer_size + outer
        if shutil.disk_usage(self.args.root).free < ceiling:
            raise OSError(f"Ergo rolling run requires {ceiling} free bytes before its first layer")
        self.event("disk_admission", rolling_payload_ceiling=ceiling,
                   available_bytes=shutil.disk_usage(self.args.root).free)

    def event(self, event, **fields):
        fields.update(event=event, time=now(), identity_sha256=self.key)
        with (self.args.root / "events.jsonl").open("a") as f:
            f.write(json.dumps(fields, sort_keys=True) + "\n")
        print(json.dumps(fields, sort_keys=True), flush=True)

    def memory(self):
        encoder = sys.modules.get("gptqmodel.exllamav3.modules.quant.exl3_lib.quantize")
        workspaces = getattr(encoder, "_workspace_buffers", {})
        free, total = torch.cuda.mem_get_info()
        allocator = torch.cuda.memory_stats()
        result = dict(cuda_allocated_bytes=torch.cuda.memory_allocated(),
                      torch_budget_bytes=self.cuda_budget,
                      inactive_split_bytes=allocator["inactive_split_bytes.all.current"],
                      peak_inactive_split_bytes=allocator["inactive_split_bytes.all.peak"],
                      allocator_retries=allocator["num_alloc_retries"], allocator_ooms=allocator["num_ooms"],
                      cuda_reserved_bytes=torch.cuda.memory_reserved(),
                      cuda_max_allocated_bytes=torch.cuda.max_memory_allocated(),
                      cuda_max_reserved_bytes=torch.cuda.max_memory_reserved(),
                      cuda_free_bytes=free, cuda_total_bytes=total,
                      trellis_workspace_count=len(workspaces),
                      trellis_workspace_bytes=sum(t.numel() * t.element_size()
                                                  for pair in workspaces.values() for t in pair))
        # The 80-GiB MaxQ cap includes reclaimable page cache. Keep anonymous,
        # file and actual cgroup pressure separate from GPU reservations.
        try:
            status = Path("/proc/self/status").read_text().splitlines()
            result["host_process_bytes"] = {
                key: int(value.split()[0]) * 1024
                for line in status if ":" in line for key, value in [line.split(":", 1)]
                if key in ("VmRSS", "RssAnon", "RssFile", "VmHWM")}
            relative = next(line.split("::", 1)[1] for line in Path("/proc/self/cgroup").read_text().splitlines()
                            if line.startswith("0::"))
            cgroup = Path("/sys/fs/cgroup") / relative.lstrip("/")
            result["host_cgroup_bytes"] = {name: int((cgroup / name).read_text())
                                           for name in ("memory.current", "memory.peak")}
            for line in (cgroup / "memory.stat").read_text().splitlines():
                key, value = line.split()
                if key in ("anon", "file", "kernel", "shmem"):
                    result["host_cgroup_bytes"][key] = int(value)
        except (OSError, StopIteration, ValueError):
            # Non-v2 test environments or unavailable counters are not zeros.
            result["host_cgroup_counters_unavailable"] = True
        return result

    def allocator(self, phase, *, release=False, **fields):
        """Retire idle phase slabs only after all current-stream work is done."""
        torch.cuda.synchronize()
        memory = self.memory()
        self.event("memory_phase", phase=phase, release=release, **fields, **memory)
        if memory["cuda_max_reserved_bytes"] > self.cuda_budget:
            raise MemoryError(f"Ergo phase {phase} exceeded its measured physical device budget")
        if release:
            # This is not a compiler/JIT cache clear. Release unowned PyTorch
            # allocator slabs once at an actual phase boundary, never per expert.
            torch.cuda.empty_cache()
            self.event("memory_retired", phase=phase, **fields, **self.memory())
            torch.cuda.reset_peak_memory_stats()

    def checkpoint(self, phase, next_layer, stage, retiring):
        boundary = dict(phase=phase, next_layer=next_layer, stage=stage,
                        identity_sha256=self.key, retire=list(retiring))
        atomic_json(self.frontier, boundary)
        self.cleanup(boundary)

    def cleanup(self, boundary):
        accepted = getattr(self, "accepted_identities", frozenset((self.key,)))
        if boundary["identity_sha256"] not in accepted:
            raise ValueError("frontier does not belong to this run")
        if boundary["retire"]:
            self.stages.retire(*boundary["retire"])
            atomic_json(self.frontier, boundary | {"retire": []})

    def records(self, prefix, split, start=0):
        yield from prefetch_stage_records(self.stages, f"{prefix}-{split}", self.family.device, start=start)

    def activate(self, prefix, produce):
        for split in SPLITS:
            async_write_activations(
                self.stages, f"{prefix}-{split}",
                lambda first, split=split: produce(split, first),
                self.counts[split],
            )
        return [f"{prefix}-{s}" for s in SPLITS]

    def embed(self):
        def embedded(split, first):
            for ordinal in range(first, self.counts[split]):
                yield ordinal, self.family.embed(self.rows[split][ordinal]["input_ids"])
        self.activate("boundary-000", embedded)
        self.family.release_outer()
        self.allocator("embedding-retired", release=True)
        self.checkpoint("layers", 0, "boundary-000", [])

    def writer(self, label):
        writers_root = self.args.root / "writers"
        primary = writers_root / label
        run_lineage = getattr(self, "lineage", None)
        if run_lineage is None:
            return DirectMCWriter(primary, self.source, self.identity)
        existing_dirs = lineage.block_writer_dirs(writers_root, label, allow_lineage=True)
        if not existing_dirs:
            return DirectMCWriter(primary, self.source, self.identity)
        current_wid = lineage.writer_identity(self.identity)
        expected_lineage_name = f"{label}.lineage-{self.key[:12]}"
        if len(existing_dirs) == 1:
            primary_state_path = existing_dirs[0] / "direct-write-state.json"
            if primary_state_path.is_symlink():
                raise ValueError(f"refuse symlink writer state in {existing_dirs[0].name}")
            if not primary_state_path.exists():
                if any(existing_dirs[0].iterdir()):
                    raise ValueError(f"state-less writer directory {existing_dirs[0].name} contains unexpected files")
                return DirectMCWriter(primary, self.source, self.identity)
            primary_state = read(primary_state_path)
            if isinstance(primary_state, dict) and primary_state.get("identity") == current_wid:
                return DirectMCWriter(primary, self.source, self.identity)
        wid_to_identity = {
            digest(lineage.writer_identity(ident)): ident
            for ident in run_lineage.identities.values()
        }
        predecessors = []
        current_writer = None
        stateless_current_path = None
        for path in existing_dirs:
            state_path = path / "direct-write-state.json"
            if state_path.is_symlink():
                raise ValueError(f"refuse symlink writer state in {path.name}")
            if not state_path.exists():
                if any(path.iterdir()):
                    raise ValueError(f"state-less writer directory {path.name} contains unexpected files")
                if path.name != expected_lineage_name:
                    raise ValueError(f"state-less writer directory {path.name} cannot be assigned to active identity")
                if stateless_current_path is not None:
                    raise ValueError(f"duplicate active lineage writer for {label}")
                stateless_current_path = path
                continue
            state = read(state_path)
            wid = state.get("identity") if isinstance(state, dict) else None
            wkey = digest(wid) if isinstance(wid, dict) else None
            if wkey not in wid_to_identity:
                raise ValueError(f"existing writer {path.name} belongs to an unattested producer identity")
            opened = DirectMCWriter(path, self.source, wid_to_identity[wkey])
            if wid == current_wid:
                if current_writer is not None:
                    raise ValueError(f"duplicate active lineage writer for {label}")
                current_writer = opened
            else:
                predecessors.append(opened)
        if stateless_current_path is not None:
            if current_writer is not None:
                raise ValueError(f"duplicate active lineage writer for {label}")
            current_writer = DirectMCWriter(stateless_current_path, self.source, self.identity)
        if current_writer is None:
            current_path = writers_root / expected_lineage_name
            current_writer = DirectMCWriter(current_path, self.source, self.identity)
        return _LineageWriter(current_writer, predecessors)

    def send(self, writer, label, build):
        # A remotely sealed group can have no local payload after a prior crash.
        # The durable transfer protocol verifies its exact receipt before retiring files.
        target = writer.owner_for(label) if isinstance(writer, _LineageWriter) else writer
        if isinstance(writer, _LineageWriter) and target is not writer.current:
            if not target.state["groups"][label].get("complete"):
                raise ValueError(f"predecessor writer contains incomplete group {label}")
        elif label not in target.state["groups"] or not target.state["groups"][label].get("complete"):
            build()
        push_group(target, label, remote_root=self.args.remote_root, remote_checkout=self.args.remote_checkout)

    def _prepare_layer_gpu_boundary(self, index, label, previous, module, fit):
        """Eliminate intra-layer o-input/residual disk thrash via GPU-resident boundary reuse."""
        device = self.family.device
        mlp = module.mlp
        total_tokens = sum(self.tokens.values())
        max_len = max(len(r["input_ids"]) for s in SPLITS for r in self.rows[s])
        boundary_gpu = torch.empty((total_tokens, recipe.HIDDEN), dtype=torch.float32, device=device)
        offsets_by_split = {}
        wqkv_committed = self.stages.load(f"fit-layers-{index}-attention-wqkv") is not None
        wo_committed = self.stages.load(f"fit-layers-{index}-attention-wo") is not None

        # Pass 1: Read boundary-L from disk ONCE into boundary_gpu while accumulating wqkv H/witness.
        wqkv_acc = None if wqkv_committed else FastHessianAccumulator(recipe.HIDDEN, device)
        wqkv_witness = (
            None if wqkv_committed
            else torch.empty((self.counts["heldout"] * 16, recipe.HIDDEN), dtype=torch.bfloat16, device=device)
        )
        wqkv_used = 0
        cursor = 0
        for split in SPLITS:
            offsets = [cursor]
            expected = 0
            for ordinal, state in self.records(previous, split):
                if ordinal != expected:
                    raise ValueError(f"Ergo {previous}/{split} record order changed")
                flat = state.reshape(-1, recipe.HIDDEN)
                n = len(flat)
                boundary_gpu[cursor:cursor + n].copy_(flat)
                cursor += n
                offsets.append(cursor)
                if not wqkv_committed:
                    x = forward.attention_input(module, state)
                    if split == "calibration":
                        wqkv_acc.add(x)
                    else:
                        tail = x.reshape(-1, recipe.HIDDEN)[-16:]
                        wqkv_witness[wqkv_used:wqkv_used + len(tail)].copy_(tail)
                        wqkv_used += len(tail)
                expected += 1
            if expected != self.counts[split]:
                raise ValueError(f"incomplete Ergo {previous}/{split} boundary")
            offsets_by_split[split] = offsets
        if cursor != total_tokens:
            raise ValueError("Ergo boundary token count differs from frozen corpus")

        wqkv_pre = None if wqkv_committed else (core_raw(wqkv_acc), wqkv_witness[:wqkv_used])
        del wqkv_acc, wqkv_witness
        fit("attention.wqkv", module.self_attn.qkv_proj.weight, None, precomputed=wqkv_pre, release=False)
        del wqkv_pre

        attn_ctx = forward.AttentionContext(self.family, index, max_len)
        banks = {}
        finite_flag = torch.ones((), dtype=torch.bool, device=device)

        if wo_committed:
            # Fast mid-layer resume: load K8 o_proj first, then compute o_in -> residual -> routes in 1 pass.
            fit("attention.wo", module.self_attn.o_proj.weight, None, release=False)
            for split in SPLITS:
                offsets = offsets_by_split[split]
                bank = InputBank(self.tokens[split], recipe.HIDDEN)
                is_cal = split == "calibration"
                if index:
                    choices = torch.empty((self.tokens[split], 8), dtype=torch.int64)
                    weights = torch.empty((self.tokens[split], 8), dtype=torch.float32)
                    neighbors = torch.empty((self.tokens[split], 8), dtype=torch.int32) if is_cal else None
                    cand_weights = torch.empty((self.tokens[split], 8), dtype=torch.float32) if is_cal else None
                for ordinal in range(self.counts[split]):
                    lo, hi = offsets[ordinal], offsets[ordinal + 1]
                    state = boundary_gpu[lo:hi].unsqueeze(0)
                    o_in = attn_ctx.pre_o(module, state)
                    res = forward.attention_residual(module, state, o_in)
                    boundary_gpu[lo:hi].copy_(res.squeeze(0))
                    ffn_in = forward.feed_forward_input(module, res).reshape(-1, recipe.HIDDEN)
                    finite_flag.logical_and_(torch.isfinite(o_in).all() & torch.isfinite(res).all()
                                             & torch.isfinite(ffn_in).all())
                    local_lo = bank.offsets[-1]
                    bank.append(ordinal, ffn_in)
                    local_hi = bank.offsets[-1]
                    if index:
                        logits, gamma, ids = mlp.gate(ffn_in)
                        if logits.dtype != torch.float32 or ids.shape != (len(ffn_in), mlp.gate.top_k):
                            raise ValueError("invalid native Ergo routing outputs")
                        finite_flag.logical_and_(torch.isfinite(logits).all())
                        choices[local_lo:local_hi].copy_(ids, non_blocking=False)
                        weights[local_lo:local_hi].copy_(gamma, non_blocking=False)
                        if is_cal:
                            near, nweights = candidates(mlp.gate, logits, ids, ffn_in.dtype)
                            neighbors[local_lo:local_hi].copy_(near, non_blocking=False)
                            cand_weights[local_lo:local_hi].copy_(nweights, non_blocking=False)
                bank.seal()
                if not finite_flag.item():
                    raise ValueError(f"non-finite Ergo activation in {label}/{split}")
                banks[split] = (
                    ErgoRoutes.from_bank(bank, choices, weights, recipe.EXPERTS,
                                         neighbors=neighbors, candidate_weights=cand_weights)
                    if index else bank
                )
        else:
            # Pass 2: ZERO disk I/O! Compute o_in from boundary_gpu -> host o_bank + fused wo H/witness.
            o_bank = {split: InputBank(self.tokens[split], recipe.HIDDEN) for split in SPLITS}
            wo_acc = FastHessianAccumulator(recipe.HIDDEN, device)
            wo_witness = torch.empty((self.counts["heldout"] * 16, recipe.HIDDEN),
                                     dtype=torch.bfloat16, device=device)
            wo_used = 0
            copy_stream = torch.cuda.Stream(device=device)
            pin_bufs = [torch.empty((max_len, recipe.HIDDEN), dtype=torch.bfloat16,
                                    device="cpu", pin_memory=True) for _ in range(2)]
            pin_events = [torch.cuda.Event() for _ in range(2)]
            pending_copy = None
            pslot = 0

            def drain_o_copy():
                nonlocal pending_copy
                if pending_copy is None:
                    return
                slot, target_bank, ord_idx, n_rows = pending_copy
                pin_events[slot].synchronize()
                target_bank.append(ord_idx, pin_bufs[slot][:n_rows])
                pending_copy = None

            try:
                for split in SPLITS:
                    offsets = offsets_by_split[split]
                    target_bank = o_bank[split]
                    for ordinal in range(self.counts[split]):
                        lo, hi = offsets[ordinal], offsets[ordinal + 1]
                        state = boundary_gpu[lo:hi].unsqueeze(0)
                        o_in = attn_ctx.pre_o(module, state)
                        finite_flag.logical_and_(torch.isfinite(o_in).all())
                        flat_o = o_in.reshape(-1, recipe.HIDDEN)
                        if split == "calibration":
                            wo_acc.add(flat_o)
                        else:
                            tail = flat_o[-16:]
                            wo_witness[wo_used:wo_used + len(tail)].copy_(tail)
                            wo_used += len(tail)
                        n = len(flat_o)
                        flat_o.record_stream(copy_stream)
                        copy_stream.wait_stream(torch.cuda.current_stream(device))
                        with torch.cuda.stream(copy_stream):
                            pin_bufs[pslot][:n].copy_(flat_o, non_blocking=True)
                            pin_events[pslot].record(copy_stream)
                        drain_o_copy()
                        pending_copy = (pslot, target_bank, ordinal, n)
                        pslot ^= 1
                    drain_o_copy()
                    target_bank.seal()
                if not finite_flag.item():
                    raise ValueError(f"non-finite Ergo activation in {label}-o-input")
                wo_pre = (core_raw(wo_acc), wo_witness[:wo_used])
                del wo_acc, wo_witness
                fit("attention.wo", module.self_attn.o_proj.weight, None, precomputed=wo_pre, release=False)
                del wo_pre

                # Pass 3: ZERO disk I/O! In-place residual over boundary_gpu + in-place ffn_in over o_bank.
                transfer = RowTransfer(max_len, recipe.HIDDEN, device)
                for split in SPLITS:
                    offsets = offsets_by_split[split]
                    bank = o_bank[split]
                    is_cal = split == "calibration"
                    if index:
                        choices = torch.empty((self.tokens[split], 8), dtype=torch.int64)
                        weights = torch.empty((self.tokens[split], 8), dtype=torch.float32)
                        neighbors = torch.empty((self.tokens[split], 8), dtype=torch.int32) if is_cal else None
                        cand_weights = torch.empty((self.tokens[split], 8), dtype=torch.float32) if is_cal else None
                    pending_ffn = None

                    def drain_ffn_copy():
                        nonlocal pending_ffn
                        if pending_ffn is None:
                            return
                        slot, l_lo, l_hi = pending_ffn
                        pin_events[slot].synchronize()
                        bank.latent[l_lo:l_hi].copy_(pin_bufs[slot][:l_hi - l_lo])
                        pending_ffn = None

                    for ordinal in range(self.counts[split]):
                        gpu_lo, gpu_hi = offsets[ordinal], offsets[ordinal + 1]
                        l_lo, l_hi = bank.offsets[ordinal], bank.offsets[ordinal + 1]
                        o_gpu = transfer.copy(bank.latent[l_lo:l_hi]).unsqueeze(0)
                        state = boundary_gpu[gpu_lo:gpu_hi].unsqueeze(0)
                        res = forward.attention_residual(module, state, o_gpu)
                        boundary_gpu[gpu_lo:gpu_hi].copy_(res.squeeze(0))
                        ffn_in = forward.feed_forward_input(module, res).reshape(-1, recipe.HIDDEN)
                        finite_flag.logical_and_(torch.isfinite(res).all() & torch.isfinite(ffn_in).all())
                        if index:
                            logits, gamma, ids = mlp.gate(ffn_in)
                            if logits.dtype != torch.float32 or ids.shape != (len(ffn_in), mlp.gate.top_k):
                                raise ValueError("invalid native Ergo routing outputs")
                            finite_flag.logical_and_(torch.isfinite(logits).all())
                            choices[l_lo:l_hi].copy_(ids, non_blocking=False)
                            weights[l_lo:l_hi].copy_(gamma, non_blocking=False)
                            if is_cal:
                                near, nweights = candidates(mlp.gate, logits, ids, ffn_in.dtype)
                                neighbors[l_lo:l_hi].copy_(near, non_blocking=False)
                                cand_weights[l_lo:l_hi].copy_(nweights, non_blocking=False)
                        n = l_hi - l_lo
                        ffn_in.record_stream(copy_stream)
                        copy_stream.wait_stream(torch.cuda.current_stream(device))
                        with torch.cuda.stream(copy_stream):
                            pin_bufs[pslot][:n].copy_(ffn_in, non_blocking=True)
                            pin_events[pslot].record(copy_stream)
                        drain_ffn_copy()
                        pending_ffn = (pslot, l_lo, l_hi)
                        pslot ^= 1
                    drain_ffn_copy()
                    if not finite_flag.item():
                        raise ValueError(f"non-finite Ergo activation in {label}-residual/{split}")
                    banks[split] = (
                        ErgoRoutes.from_bank(bank, choices, weights, recipe.EXPERTS,
                                             neighbors=neighbors, candidate_weights=cand_weights)
                        if index else bank
                    )
                del transfer
            finally:
                try:
                    copy_stream.synchronize()
                except RuntimeError:
                    pass
                del o_bank, pin_bufs, pin_events, copy_stream

        del attn_ctx
        spill_stage = label + "-residual-spill"
        spill = ResidualSpill(self.stages.directory(spill_stage), boundary_gpu, offsets_by_split)
        return banks, boundary_gpu, spill, spill_stage

    def layer(self, index, previous):
        started = time.monotonic()
        label = f"layer-{index:03d}"
        self.event("layer_started", layer=index)
        module = load_core_layer(self.family, index)
        mlp = module.mlp
        data = f"layers.{index}."
        fitted, metrics, refs = [], [], {8: {}, 6: {}}

        def fit(name, weight, stream, *, down_norm=None, precomputed=None, release=True):
            stage, packed, measured = fit_core(
                self.stages, data + name, weight, stream,
                heldout_count=self.counts["heldout"], down_norm=down_norm,
                precomputed=precomputed,
            )
            fitted.append(stage)
            metrics.extend(measured)
            for width in refs:
                refs[width].update(packed[width])
            self.allocator("core-projection-retired", release=release, module=data + name)
            self.event("core_fit", module=data + name, elapsed_seconds=time.monotonic() - started)

        total_tokens = sum(self.tokens.values())
        boundary_bytes = total_tokens * recipe.HIDDEN * 4
        free_vram = torch.cuda.mem_get_info(self.family.device)[0] if self.family.device.type == "cuda" else 0
        use_gpu_boundary = self.family.device.type == "cuda" and free_vram >= boundary_bytes + (20 << 30)

        spill = None
        boundary_holder = []
        spill_watcher = None
        spill_gate = None
        residuals = None

        try:
            if use_gpu_boundary:
                banks, boundary_gpu, spill, spill_stage = self._prepare_layer_gpu_boundary(
                    index, label, previous, module, fit
                )
                boundary_holder.append(boundary_gpu)
                del boundary_gpu
                fitted.append(spill_stage)
            else:
                def source_rows(split):
                    for ordinal, state in self.records(previous, split):
                        yield ordinal, forward.attention_input(module, state)
                fit("attention.wqkv", module.self_attn.qkv_proj.weight, source_rows)

                max_len = max(len(r["input_ids"]) for s in SPLITS for r in self.rows[s])
                attn_ctx = forward.AttentionContext(self.family, index, max_len)
                o_inputs = label + "-o-input"
                def before_o(split, first):
                    for ordinal, state in self.records(previous, split, first):
                        yield ordinal, attn_ctx.pre_o(module, state)
                fitted.extend(self.activate(o_inputs, before_o))
                del attn_ctx
                fit("attention.wo", module.self_attn.o_proj.weight, lambda split: self.records(o_inputs, split))

                residuals = label + "-residual"
                def post_attention(split, first):
                    states = self.records(previous, split, first)
                    inputs = self.records(o_inputs, split, first)
                    for (idx, state), (ordinal, x) in zip(states, inputs, strict=True):
                        if idx != ordinal:
                            raise ValueError("Ergo attention residual and output projection have different records")
                        yield ordinal, forward.attention_residual(module, state, x)
                fitted.extend(self.activate(residuals, post_attention))

                def normalized_rows(split):
                    for ordinal, state in self.records(residuals, split):
                        yield ordinal, forward.feed_forward_input(module, state).reshape(-1, recipe.HIDDEN)
                if index:
                    banks = {split: collect_routes(mlp, normalized_rows(split), self.tokens[split],
                                                 calibration=split == "calibration") for split in SPLITS}
                else:
                    banks = {split: InputBank.collect(normalized_rows(split), self.tokens[split], recipe.HIDDEN)
                             for split in SPLITS}

            def ffn_inputs(split):
                yield from banks[split].records(self.family.device)

            dense = mlp if index == 0 else mlp.shared_experts
            up = "feed_forward.up" if index == 0 else "feed_forward.shared_up_proj"
            down = "feed_forward.down" if index == 0 else "feed_forward.shared_down_proj"
            fit(up, dense.up_proj.weight, ffn_inputs, release=(spill is None))
            if index == 0 and spill is not None:
                # Layer 0 dense down (8192x32768) requires ~63 GB VRAM for its FP64 Hessian;
                # retire boundary_gpu before starting feed_forward.down.
                spill.wait()
                boundary_holder.clear()
                self.allocator("residual-spill-retired", release=True, layer=index)

            def activated(split):
                for ordinal, inputs in ffn_inputs(split):
                    yield ordinal, dense.act_fn(dense.up_proj(inputs.unsqueeze(0)))
            fit(down, dense.down_proj.weight, activated, down_norm=(dense.norm if index else None),
                release=(spill is None or index == 0))
            for bank in banks.values():
                bank.release_transfer()
            self.allocator("core-fit-retired", release=(spill is None or index == 0), layer=index,
                           host_input_bytes=sum(b.latent.numel() * b.latent.element_size() for b in banks.values()))

            writer = self.writer(label)
            replay = None
            if index:
                if spill is not None:
                    spill_gate = SpillGate()
                    spill_watcher = threading.Thread(
                        target=_watch_residual_spill,
                        args=(spill, boundary_holder, spill_gate, self.family.device),
                        name="ergo-spill-watch",
                        daemon=True,
                    )
                    spill_watcher.start()

                def commit_experts(layer, start, stop, packed, measured):
                    group = f"layer-{layer:03d}-experts-{start:03d}-{stop:03d}"
                    self.send(writer, group, lambda: writer.write_experts(layer, start, stop, packed))
                    metrics.extend(measured)
                    self.event("expert_group", layer=layer, first=start, stop=stop, **self.memory())

                with ExpertSource(self.family, index) as source:
                    expert_stages = fit_experts(index, mlp, ffn_inputs, self.tokens, self.stages,
                                                commit_experts, expert_source=source,
                                                route_bank=(banks["calibration"], banks["heldout"]),
                                                spill_gate=spill_gate)
                    self.event("native_expert_reads", layer=index, bytes=source.read_bytes)
                if spill_watcher is not None:
                    spill_watcher.join()
                    spill_watcher = None
                if spill is not None:
                    spill.wait()
                    boundary_holder.clear()
                fitted.extend(expert_stages)
                # The entire source-native expert pair, Hessian work and training
                # staging are out of scope before allocating the reconstructed
                # replay-only arena. No 66-GiB full output bank is allocated.
                self.allocator("expert-fit-retired", release=True, layer=index)
                replay = SlotReplay(mlp.experts, self.stages, expert_stages, index, device=self.family.device)
                self.allocator("replay-created", layer=index, replay_owners=replay.owners)

            # Overlap core block assembly + transfer with next_hidden, failing closed before checkpoint().
            block_err = []
            def _send_block():
                try:
                    self.send(writer, label, lambda: writer.write_block(index, k4={}, k8=refs[8], k6=refs[6]))
                except BaseException as exc:
                    block_err.append(exc)
            block_thread = threading.Thread(target=_send_block, name="ergo-block-send", daemon=True)
            block_thread.start()

            following = f"boundary-{index+1:03d}"
            def next_hidden(split, first):
                bank = banks[split]
                rows = (replay.records(bank, start=first) if replay is not None else
                        ((ordinal, inputs, None) for ordinal, inputs in bank.records(self.family.device, start=first)))
                res_stream = (
                    spill.records(split, self.family.device, start=first)
                    if spill is not None
                    else self.records(residuals, split, first)
                )
                for (ordinal, state), (other, inputs, routed) in zip(res_stream, rows, strict=True):
                    if ordinal != other:
                        raise ValueError("Ergo FFN input/replay record order changed")
                    yield ordinal, forward.feed_forward_from_inputs(module, state, inputs, routed)
            try:
                self.activate(following, next_hidden)
            finally:
                block_thread.join()
            if block_err:
                raise block_err[0]
            replay = None
            banks.clear()
            self.family.release_layer(module)
            if len(metrics) != (8 if index == 0 else 520):
                raise ValueError(f"incorrect fitted projection count for {label}")
            atomic_json(self.args.root / "metrics" / (label + ".json"), metrics)
            elapsed = time.monotonic() - started
            atomic_json(self.args.root / "timing" / (label + ".json"),
                        dict(layer=index, elapsed_seconds=elapsed, encode_operations=len(metrics), completed_at=now()))
            if spill is not None:
                spill.cleanup()
                spill = None
            self.checkpoint("layers" if index+1 < recipe.LAYERS else "head", index+1, following,
                            fitted + [f"{previous}-{s}" for s in SPLITS])
            self.event("layer_complete", layer=index, elapsed_seconds=elapsed, encodes=len(metrics))
        finally:
            if spill_watcher is not None:
                spill_watcher.join()
            boundary_holder.clear()
            if spill is not None:
                try:
                    spill.cleanup()
                except BaseException:
                    pass

    def head(self, previous):
        self.family.load_final()
        norm, head = self.family.outer
        def normalized(split):
            for ordinal, state in self.records(previous, split):
                yield ordinal, norm(state).to(head.weight.dtype)
        stage, refs, metrics = fit_core(self.stages, "output", head.weight, normalized,
                                        heldout_count=self.counts["heldout"], head=True)
        writer = self.writer("outer")
        self.send(writer, "outer", lambda: writer.write_block(None, k4={}, k8=refs[8], k6=refs[6]))
        atomic_json(self.args.root / "metrics/outer.json", metrics)
        self.family.release_final()
        self.checkpoint("encoded", recipe.LAYERS, None, [stage, *[f"{previous}-{s}" for s in SPLITS]])

    def run(self):
        if not self.frontier.exists():
            self.disk_admission()
            self.embed()
        point = read(self.frontier)
        self.cleanup(point)
        end = 2 if self.args.qualify_first_two_layers else recipe.LAYERS
        if self.args.qualify_first_two_layers and point["next_layer"] > end:
            raise ValueError("qualification requires the initial production layers")
        for index in range(point["next_layer"], end):
            self.layer(index, f"boundary-{index:03d}")
            self.allocator("layer-retired", release=True, layer=index)
        point = read(self.frontier)
        if self.args.qualify_first_two_layers:
            accepted = getattr(self, "accepted_identities", frozenset((self.key,)))
            if (point["phase"] != "layers" or point["next_layer"] != 2 or point["stage"] != "boundary-002"
                    or point["retire"] or point["identity_sha256"] not in accepted):
                raise ValueError("two-layer qualification lacks its durable causal boundary")
            atomic_json(self.args.root / "initial-layers-complete.json", dict(
                frontier=point, completed_at=now(), measured_operations=528,
                torch_budget_bytes=self.cuda_budget))
            self.event("initial_layers_complete", next_layer=2)
            return
        if point["phase"] == "head":
            self.head(point["stage"])
        point = read(self.frontier)
        if point["phase"] != "encoded" or point["retire"]:
            raise ValueError("Ergo encoding lacks a committed final frontier")
        operations = sum(len(read(self.args.root / "metrics" / f"layer-{i:03d}.json")) for i in range(recipe.LAYERS))
        operations += len(read(self.args.root / "metrics/outer.json"))
        if operations != self.source.audit["encode_operations"]:
            raise ValueError("final Ergo metrics disagree with the audited matrix inventory")
        atomic_json(self.args.root / "encoding-complete.json", dict(status="passed", identity_sha256=self.key,
                    source_revision=recipe.SOURCE_REVISION, layers=recipe.LAYERS, encode_operations=operations,
                    completed_at=now()))


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("snapshot", "reference", "corpus", "preflight", "down-qualification", "root", "remote-root", "remote-checkout", "extension"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--down-qualification-sha256", required=True,
                        help="Externally approved exact raw SHA of the fresh source-bound receipt")
    parser.add_argument("--qualify-first-two-layers", action="store_true",
                        help="Seal the first dense and routed layers, retaining the resumable production frontier")
    parser.add_argument("--diagnosis", type=Path)
    parser.add_argument("--resume-from-identity", default=None,
                        help="Explicit parent identity_sha256 for an audited orchestration-upgrade continuation (requires --diagnosis)")
    args = parser.parse_args()
    runtime_diagnostics = {
        "faulthandler": _enable_faulthandler(),
        "cuda_blocking_sync": _configure_wsl2_cuda_blocking_sync(),
    }
    subprocess.run(receiver_ssh(args.remote_checkout, ['true']), check=True)
    identity = frozen_identity(args)
    with session(args, identity):
        runner = Wavefront(args, identity, runtime_diagnostics=runtime_diagnostics)
        try:
            runner.run()
        except Exception:
            try:
                runner.event("failure_memory", **runner.memory())
            except (OSError, RuntimeError):
                pass  # Keep the original numerical, CUDA or I/O failure.
            raise


if __name__ == "__main__":
    main()
