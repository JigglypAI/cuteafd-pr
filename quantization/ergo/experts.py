"""Fit serialized K4 Ergo experts with multi-stream concurrency and async group commits."""
from __future__ import annotations

import math
import queue
import sys
import threading

import torch

from ernie55_flash.routing import recovered_covariance
from hy4_flash.storage import HostExpertStaging
from inkling2 import numerical
from .dataflow import ExpertPrefetcher, ExpertSource, SpillGate, _fadvise_stage_files
from .hessian import DEFAULT_BLOCK_ROWS, FastHessianAccumulator
from .production_core import _warmup_exl3_caches, is_slot_done, run_on_slot, slot_error, wait_slot
from .routing import collect_routes
from . import norm_objective, recipe


GROUP_SIZE = 8
DEFAULT_EXPERT_WORKERS = 4
SUFFIXES = ("trellis", "suh", "svh", "mul1")


def module_names(layer, expert):
    base = f"layers.{layer}.feed_forward.experts.{expert}."
    return base + "up_proj", base + "down_proj"


def decode(packed, native):
    # The fork consumes and returns [output, input]. The vendor stores both
    # matrices [input, output] and uses an ordinary (non-transposed) right operand.
    weight = numerical.reconstruct_projection(packed, list(reversed(native.shape)), device=native.device,
                                              dtype=torch.bfloat16, codebook="mul1")
    return weight.T.contiguous()


def fit_projection(name, native, covariance, evidence):
    packed, diagnostics, spec = numerical.quantize_projection(
        native.T, covariance, bits=4, seed=787, sigma=.025, device=native.device, codebook="mul1")
    if set(packed) != set(SUFFIXES) or spec["bits"] != 4:
        raise ValueError(f"invalid Ergo K4 encoding for {name}")
    size = sum(x.numel() * x.element_size() for x in packed.values())
    metric = dict(spec | diagnostics | evidence, module=name, bits=4,
                  effective_bits_per_weight=8 * size / native.numel())
    return {f"{name}.{k}": v for k, v in packed.items()}, decode(packed, native), metric


class ProjectionBuffers:
    """Single resident set of bounded GEMM, capture and gate buffers per expert pass."""
    def __init__(self, rows, hidden, intermediate, device):
        def new(width, dtype):
            return torch.empty((rows, width), dtype=dtype, device=device)

        self.inputs = new(hidden, torch.bfloat16)
        self.reference_up = new(intermediate, torch.bfloat16)
        self.quantized_up = new(intermediate, torch.bfloat16)
        self.reference_down = new(hidden, torch.bfloat16)
        self.quantized_down = new(hidden, torch.bfloat16)
        self.observations = new(max(hidden, intermediate), torch.float32)
        self.gain = new(1, torch.float32)
        self.error = new(max(hidden, intermediate), torch.float64)
        self.expected = torch.empty_like(self.error)
        self.rms = norm_objective.RMSWorkspace(rows, hidden, device)
        self.energy = torch.empty((3, 2), dtype=torch.float64, device=device)

    def add_energy(self, index, actual, expected, gain=None):
        n, width = expected.shape
        diff = self.error[:n, :width].copy_(actual)
        ref = self.expected[:n, :width].copy_(expected)
        diff.sub_(ref)
        if gain is not None:
            diff.mul_(gain)
            ref.mul_(gain)
        self.energy[index, 0].add_(diff.square_().sum())
        self.energy[index, 1].add_(ref.square_().sum())


class _WorkerStaging:
    """Per-worker double-buffered H2D expert row staging ordered on the worker's stream."""

    def __init__(self, latent, device, chunk_rows, max_bytes):
        if latent.device.type != "cpu":
            raise ValueError("expert staging requires host-resident calibration inputs")
        self.latent = latent
        self.device = torch.device(device)
        self.chunk_rows = int(chunk_rows)
        width = latent.shape[1]
        row_bytes = width * latent.element_size()
        capacity = min(len(latent), max_bytes // row_bytes)
        if capacity < min(len(latent), self.chunk_rows):
            raise ValueError("expert staging must fit one numerical chunk")
        self.staged = torch.empty((capacity, width), dtype=latent.dtype, device=self.device)
        is_cuda = self.device.type == "cuda"
        buf_rows = min(self.chunk_rows, capacity)
        self._hosts = [
            torch.empty((buf_rows, width), dtype=latent.dtype, device="cpu", pin_memory=is_cuda)
            for _ in range(2)
        ]
        self._events = [torch.cuda.Event() if is_cuda else None for _ in range(2)]
        self._used = [False, False]
        self._slot = 0

    def _copy_rows(self, selected, target):
        slot = self._slot
        self._slot ^= 1
        if self._used[slot] and self._events[slot] is not None:
            self._events[slot].synchronize()
        host = self._hosts[slot][:len(selected)]
        torch.index_select(self.latent, 0, selected, out=host)
        if self.device.type == "cuda":
            target.copy_(host, non_blocking=True)
            self._events[slot].record(torch.cuda.current_stream(self.device))
            self._used[slot] = True
        else:
            target.copy_(host)

    def select(self, rows):
        if len(rows) <= len(self.staged):
            for offset in range(0, len(rows), self.chunk_rows):
                part = rows[offset:offset + self.chunk_rows]
                self._copy_rows(part, self.staged[offset:offset + len(part)])
            return lambda count: self.staged[:count].split(self.chunk_rows)

        def stream(count):
            for part in rows[:count].split(self.chunk_rows):
                chunk = self.staged[:len(part)]
                self._copy_rows(part, chunk)
                yield chunk

        return stream


class _WorkerContext:
    """Thread-local GPU stream, staging, and reusable Hessian/GEMM workspaces."""

    def __init__(self, fit: ExpertFit, stage_bytes: int, block_rows: int):
        device = fit.device
        self.device = device
        self.block_rows = block_rows
        self.buffers = ProjectionBuffers(fit.chunk_rows, fit.hidden, fit.intermediate, device)
        self.train_bank = _WorkerStaging(fit.train.latent, device, fit.chunk_rows, stage_bytes)
        held_bytes = fit.chunk_rows * fit.held.latent.size(1) * fit.held.latent.element_size()
        self.held_bank = _WorkerStaging(fit.held.latent, device, fit.chunk_rows, held_bytes)
        self.up_ws = FastHessianAccumulator.allocate_workspace(fit.hidden, device, block_rows)
        self.down_ws = FastHessianAccumulator.allocate_workspace(fit.intermediate, device, block_rows)
        self.native_gpu = (
            torch.empty((fit.hidden, fit.intermediate), dtype=torch.bfloat16, device=device),
            torch.empty((fit.intermediate, fit.hidden), dtype=torch.bfloat16, device=device),
        )


class ExpertFit:
    def __init__(self, mlp, row_stream, token_counts, chunk_rows, stage_bytes, expert_source,
                 route_bank=None, *, allocate_buffers=True, hessian_block_rows=None):
        self.source = expert_source
        self.norm = mlp.experts.post_expert_norm
        device = self.norm.weight.device
        self.device = torch.device(device)
        self.chunk_rows = int(chunk_rows)
        _, hidden, intermediate = mlp.experts.up_proj.shape
        self.hidden = int(hidden)
        self.intermediate = int(intermediate)
        if hessian_block_rows is None:
            self.hessian_block_rows = DEFAULT_BLOCK_ROWS if self.device.type == "cuda" else 128
        else:
            self.hessian_block_rows = int(hessian_block_rows)
        if route_bank is None:
            self.train = collect_routes(mlp, row_stream("calibration"), token_counts["calibration"], calibration=True)
            self.held = collect_routes(mlp, row_stream("heldout"), token_counts["heldout"], calibration=False)
        else:
            self.train, self.held = route_bank
        # Each expert reuses the same device staging buffer for its up and down
        # captures. Charge the largest actual selection in this layer, capped
        # at the configured stream budget for exceptionally hot experts.
        counts = [last - first for first, last in zip(self.train.bounds, self.train.bounds[1:])]
        for expert, (added_rows, _, _) in self.train.recovery.items():
            counts[expert] += len(added_rows)
        self.largest_rows = max(counts) if counts else chunk_rows
        row_bytes = self.train.latent.shape[1] * self.train.latent.element_size()
        self.stage_bytes = min(stage_bytes, max(chunk_rows, self.largest_rows) * row_bytes)
        if allocate_buffers:
            self.train_bank = HostExpertStaging(self.train.latent, device, chunk_rows, self.stage_bytes)
            chunk_bytes = chunk_rows * self.held.latent.size(1) * self.held.latent.element_size()
            self.held_bank = HostExpertStaging(self.held.latent, device, chunk_rows, chunk_bytes)
            self.buffers = ProjectionBuffers(chunk_rows, hidden, intermediate, device)
            self._up_ws = FastHessianAccumulator.allocate_workspace(self.hidden, device, self.hessian_block_rows)
            self._down_ws = FastHessianAccumulator.allocate_workspace(self.intermediate, device, self.hessian_block_rows)
        else:
            self.train_bank = None
            self.held_bank = None
            self.buffers = None
            self._up_ws = None
            self._down_ws = None

    def make_worker_context(self, workers: int) -> _WorkerContext:
        min_bytes = self.chunk_rows * self.train.latent.shape[1] * self.train.latent.element_size()
        # Cap per-worker staging to 2 GiB so concurrent workers keep VRAM headroom generous.
        per_worker = max(min_bytes, min(self.stage_bytes, max(min_bytes, (2 << 30))))
        if workers > 1:
            per_worker = max(min_bytes, min(per_worker, self.stage_bytes))
        return _WorkerContext(self, per_worker, self.hessian_block_rows)

    def _score_with(self, expert, native, restored, metrics, buf, held_bank):
        rows, gamma = self.held.expert(expert)
        natural = len(rows)
        if not natural:
            end = len(self.held.latent)
            rows = torch.arange(max(0, end - 128), end)
        dev = native[0].device
        gamma_dev = gamma.to(dev, non_blocking=dev.type == "cuda" and gamma.is_pinned()) if natural else None
        buf.energy.zero_()
        offset = 0
        for chunk in held_bank.select(rows)(len(rows)):
            n = len(chunk)
            x = buf.inputs[:n].copy_(chunk)
            ref_up, quant_up = buf.reference_up[:n], buf.quantized_up[:n]
            torch.mm(x, native[0], out=ref_up)
            torch.mm(x, restored[0], out=quant_up)
            buf.add_energy(0, quant_up, ref_up)
            # The pinned Ergo branch applies ReLU then square in BF16.
            active = quant_up.relu_().square_()
            ref, quant = buf.reference_down[:n], buf.quantized_down[:n]
            torch.mm(active, native[1], out=ref)
            torch.mm(active, restored[1], out=quant)
            gain = buf.gain[:n].copy_(gamma_dev[offset:offset + n, None]) if natural else None
            buf.add_energy(2, quant, ref, gain)
            scale = self.norm.weight[expert]
            buf.rms.normalize_(ref, scale, self.norm.eps)
            buf.rms.normalize_(quant, scale, self.norm.eps)
            buf.add_energy(1, quant, ref, gain)
            offset += n
        up_sum, down_sum, raw_sum = buf.energy.tolist()
        for metric, (error, energy) in zip(metrics, (up_sum, down_sum), strict=True):
            if not (math.isfinite(error) and math.isfinite(energy) and energy > 0 and error / energy <= .01):
                raise ValueError(f"Ergo K4 held-out gate failed for {metric['module']}: error={error}, energy={energy}")
            metric.update(heldout_nmse=error / energy, heldout_bar=.01, heldout_passed=True,
                          heldout_reference_energy=energy, heldout_rows=len(rows), heldout_natural_rows=natural,
                          heldout_selection="natural" if natural else "heldout-tail-no-natural-route")
        raw_error, raw_energy = raw_sum
        if not (math.isfinite(raw_error) and math.isfinite(raw_energy) and raw_energy > 0):
            raise ValueError("invalid Ergo raw down-projection diagnostic")
        metrics[1].update(heldout_objective=recipe.DOWN_GATE, heldout_raw_nmse=raw_error / raw_energy,
                          heldout_raw_error_energy=raw_error, heldout_raw_reference_energy=raw_energy)

    def score(self, expert, native, restored, metrics):
        self._score_with(expert, native, restored, metrics, self.buffers, self.held_bank)

    def _fit_down_with(self, name, native_down, up, rows, gamma, evidence, chunks, buf, down_ws, block_rows):
        """Use only routed calibration rows and the native pre-norm down output."""
        acc = FastHessianAccumulator(native_down.shape[0], native_down.device,
                                     block_rows=block_rows, workspace=down_ws)
        offset = 0
        if len(rows):
            dev = native_down.device
            gamma_dev = gamma.to(dev, non_blocking=dev.type == "cuda" and gamma.is_pinned())
            for chunk in chunks(len(rows)):
                n = len(chunk)
                x = buf.inputs[:n].copy_(chunk)
                active = buf.quantized_up[:n]
                torch.mm(x, up, out=active)
                active.relu_().square_()
                reference = buf.reference_down[:n]
                torch.mm(active, native_down, out=reference)
                gain = buf.gain[:n].copy_(gamma_dev[offset:offset + n, None])
                gain.mul_(buf.rms.inverse(reference, self.norm.eps))
                obs = buf.observations[:n, :active.shape[1]].copy_(active)
                acc.add(obs.mul_(gain))
                offset += n
        raw = recovered_covariance(acc, evidence)
        del acc
        down_values, down, down_metric = fit_projection(name, native_down, raw, evidence)
        del raw
        down_metric.update(hessian_row_weight=recipe.DOWN_SENSITIVITY, hessian_route_gamma=True,
                           post_expert_rms_eps=self.norm.eps)
        return down_values, down, down_metric

    def fit_down(self, name, native_down, up, rows, gamma, evidence, chunks):
        block_rows = getattr(self, "hessian_block_rows", 128)
        ws = getattr(self, "_down_ws", None)
        return self._fit_down_with(name, native_down, up, rows, gamma, evidence, chunks,
                                   self.buffers, ws, block_rows)

    def encode_with_context(self, expert, names, native, ctx: _WorkerContext):
        rows, gamma, evidence = self.train.calibration(expert)
        chunks = ctx.train_bank.select(rows)
        buf = ctx.buffers
        acc = FastHessianAccumulator(native[0].shape[0], native[0].device,
                                     block_rows=ctx.block_rows, workspace=ctx.up_ws)
        if len(rows):
            for chunk in chunks(len(rows)):
                acc.add(chunk)
        raw = recovered_covariance(acc, evidence)
        del acc
        up_values, up, up_metric = fit_projection(names[0], native[0], raw, evidence)
        del raw
        down_values, down, down_metric = self._fit_down_with(
            names[1], native[1], up, rows, gamma, evidence, chunks,
            buf, ctx.down_ws, ctx.block_rows,
        )
        metrics = [up_metric, down_metric]
        self._score_with(expert, native, (up, down), metrics, buf, ctx.held_bank)
        return up_values | down_values, metrics

    def encode(self, expert, names):
        native = self.source(expert)
        rows, gamma, evidence = self.train.calibration(expert)
        chunks = self.train_bank.select(rows)
        block_rows = getattr(self, "hessian_block_rows", 128)
        up_ws = getattr(self, "_up_ws", None)
        acc = FastHessianAccumulator(native[0].shape[0], native[0].device,
                                     block_rows=block_rows, workspace=up_ws)
        if len(rows):
            for chunk in chunks(len(rows)):
                acc.add(chunk)
        raw = recovered_covariance(acc, evidence)
        del acc
        up_values, up, up_metric = fit_projection(names[0], native[0], raw, evidence)
        del raw
        down_values, down, down_metric = self.fit_down(names[1], native[1], up, rows, gamma, evidence, chunks)
        metrics = [up_metric, down_metric]
        self.score(expert, native, (up, down), metrics)
        return up_values | down_values, metrics


def validate_group(stages, stage, layer, start):
    manifest = stages.load(stage)
    for offset, entry in enumerate(manifest["entries"]):
        names = module_names(layer, start + offset)
        specs = entry["tensors"]
        if specs.keys() != {f"{name}.{s}" for name in names for s in SUFFIXES}:
            raise ValueError(f"incomplete Ergo expert record at {stage}/{start + offset}")
        for name in names:
            if specs[name + ".trellis"]["shape"][-1] != 4 * 16:
                raise ValueError(f"unexpected Ergo expert bitrate at {name}")


def _validate_and_deliver_group(stages, stage, layer_id, start, stop, manifest, on_group):
    refs = {f"{key}.{s}": stages.reference(stage, expert - start, f"{key}.{s}")
            for expert in range(start, stop) for key in module_names(layer_id, expert) for s in SUFFIXES}
    metrics = manifest["metadata"]["metrics"]
    expected = [key for expert in range(start, stop) for key in module_names(layer_id, expert)]
    if ([m["module"] for m in metrics] != expected or
            any(m["bits"] != 4 or m["heldout_passed"] is not True or not 0 <= m["heldout_nmse"] <= .01
                for m in metrics)):
        raise ValueError(f"invalid committed Ergo expert metrics at {stage}")
    on_group(layer_id, start, stop, refs, metrics)


class GroupCommitter:
    """Serialize stage writes and remote transfers on one background thread, fail-closed."""

    def __init__(self, stages, layer_id, on_group, *, max_pending=2):
        self._stages = stages
        self._layer_id = layer_id
        self._on_group = on_group
        self._queue = queue.Queue(maxsize=max(1, int(max_pending)))
        self._failed = threading.Event()
        self._error = None
        self._closed = False
        self._thread = threading.Thread(target=self._run, name="ergo-group-commit", daemon=True)
        self._thread.start()

    def has_error(self) -> bool:
        return self._failed.is_set()

    def check_error(self) -> None:
        if self._error is not None:
            raise self._error

    def _run(self):
        try:
            while True:
                item = self._queue.get()
                if item is None:
                    return
                stage, start, stop, records, metadata = item
                manifest = self._stages.write_batches(
                    stage, records, metadata,
                    segment_batches=GROUP_SIZE, segment_bytes=256 << 20,
                )
                try:
                    _validate_and_deliver_group(self._stages, stage, self._layer_id, start, stop, manifest, self._on_group)
                finally:
                    _fadvise_stage_files(self._stages, stage, manifest)
        except BaseException as exc:
            self._error = exc
            self._failed.set()

    def submit(self, stage, start, stop, records, metadata):
        self.check_error()
        while not self._failed.is_set():
            try:
                self._queue.put((stage, start, stop, records, metadata), timeout=0.05)
                return
            except queue.Full:
                continue
        self.check_error()

    def finish(self):
        if not self._closed:
            self._closed = True
            while not self._failed.is_set():
                try:
                    self._queue.put(None, timeout=0.05)
                    break
                except queue.Full:
                    continue
            self._thread.join()
        self.check_error()

    def abort(self):
        if not self._closed:
            self._closed = True
            # Drain unstarted queued groups so we do not commit extra groups after a worker failure.
            while True:
                try:
                    self._queue.get_nowait()
                except queue.Empty:
                    break
            try:
                self._queue.put(None, timeout=0.5)
            except queue.Full:
                pass
            self._thread.join()


def _cuda_group_metadata(device):
    if device.type != "cuda":
        return {}
    quant = sys.modules.get("gptqmodel.exllamav3.modules.quant.exl3_lib.quantize")
    workspaces = getattr(quant, "_workspace_buffers", {}) if quant is not None else {}
    return dict(
        cuda_allocated_bytes=torch.cuda.memory_allocated(device),
        cuda_reserved_bytes=torch.cuda.memory_reserved(device),
        trellis_workspace_count=len(workspaces),
    )


def _spill_gate_has_error(spill_gate) -> bool:
    if spill_gate is None:
        return False
    has_err = getattr(spill_gate, "has_error", None)
    return bool(has_err()) if has_err is not None else False


def _spill_gate_check_error(spill_gate) -> None:
    if spill_gate is None:
        return
    check_err = getattr(spill_gate, "check_error", None)
    if check_err is not None:
        check_err()


def _run_uncommitted_span(layer_id, groups, worker, expert_source, stages, on_group, *,
                          workers, async_commit, spill_gate=None):
    """Fit a contiguous list of uncommitted (start, stop, stage) groups concurrently."""
    use_context = isinstance(ExpertFit, type) and isinstance(worker, ExpertFit)
    device = worker.device if use_context else torch.device("cpu")
    is_cuda = device.type == "cuda"
    expert_ids = [e for start, stop, _ in groups for e in range(start, stop)]
    if not expert_ids:
        return
    workers = max(1, min(int(workers), len(expert_ids)))
    if is_cuda and use_context:
        quant = _warmup_exl3_caches(device)
        cache_ready = torch.cuda.Event()
        cache_ready.record(torch.cuda.current_stream(device))
    else:
        quant = None
        cache_ready = None

    use_prefetch = use_context and isinstance(expert_source, ExpertSource)
    lookahead = max(GROUP_SIZE, workers * 2)
    inflight_sem = threading.Semaphore(lookahead)
    cv = threading.Condition()
    completed_results = {}
    failed_experts = {}
    fatal_error = [None]
    cancel_after = [expert_ids[-1] + 1]
    active_workers = [workers]
    stop_all = threading.Event()

    committer = GroupCommitter(stages, layer_id, on_group) if async_commit else None

    if use_prefetch:
        prefetcher = ExpertPrefetcher(expert_source, expert_ids, slots=workers + 2)
    else:
        prefetcher = None
        source_lock = threading.Lock()
        idx_cursor = [0]

    def worker_fn(slot):
        ctx = None
        stream = None
        host_pair = None
        sem_acquired = False
        try:
            # While an active ResidualSpill holds boundary_gpu (~71 GB), throttle
            # extra workers above 2 until spill completes and releases VRAM.
            if spill_gate is not None and slot >= 2:
                while not stop_all.is_set():
                    _spill_gate_check_error(spill_gate)
                    if spill_gate.wait(timeout=0.05):
                        break
                _spill_gate_check_error(spill_gate)
                if stop_all.is_set():
                    return
            if is_cuda:
                torch.cuda.set_device(device)
                stream = quant.get_quant_stream(device) if quant is not None else torch.cuda.Stream(device=device)
                if cache_ready is not None:
                    stream.wait_event(cache_ready)
            if use_context:
                if is_cuda:
                    with torch.cuda.stream(stream):
                        ctx = worker.make_worker_context(workers)
                else:
                    ctx = worker.make_worker_context(workers)

            while not stop_all.is_set():
                _spill_gate_check_error(spill_gate)
                # Respect bounded lookahead before claiming the next expert.
                while not stop_all.is_set():
                    if inflight_sem.acquire(timeout=0.05):
                        sem_acquired = True
                        break
                    _spill_gate_check_error(spill_gate)
                else:
                    return
                if stop_all.is_set():
                    inflight_sem.release()
                    sem_acquired = False
                    return

                host_pair = None
                try:
                    if use_prefetch:
                        item = prefetcher.next_expert()
                        if item is None:
                            inflight_sem.release()
                            sem_acquired = False
                            return
                        expert, host_pair = item
                    else:
                        with source_lock:
                            if idx_cursor[0] >= len(expert_ids):
                                inflight_sem.release()
                                sem_acquired = False
                                return
                            expert = expert_ids[idx_cursor[0]]
                            idx_cursor[0] += 1
                    with cv:
                        if expert >= cancel_after[0]:
                            if host_pair is not None:
                                prefetcher.release(host_pair, None)
                                host_pair = None
                            inflight_sem.release()
                            sem_acquired = False
                            return
                except BaseException as exc:
                    if host_pair is not None:
                        prefetcher.release(host_pair, None)
                        host_pair = None
                    inflight_sem.release()
                    sem_acquired = False
                    with cv:
                        if fatal_error[0] is None:
                            fatal_error[0] = exc
                        stop_all.set()
                        cv.notify_all()
                    return

                try:
                    names = module_names(layer_id, expert)
                    if use_context:
                        if is_cuda:
                            with torch.inference_mode(), torch.cuda.stream(stream):
                                if host_pair is not None:
                                    ctx.native_gpu[0].copy_(host_pair[0], non_blocking=True)
                                    ctx.native_gpu[1].copy_(host_pair[1], non_blocking=True)
                                    ev = torch.cuda.Event()
                                    ev.record(stream)
                                    prefetcher.release(host_pair, ev)
                                    host_pair = None
                                    native = ctx.native_gpu
                                else:
                                    with source_lock:
                                        src_pair = expert_source(expert)
                                        ctx.native_gpu[0].copy_(src_pair[0])
                                        ctx.native_gpu[1].copy_(src_pair[1])
                                        torch.cuda.current_stream(device).synchronize()
                                    native = ctx.native_gpu
                                values, pair = worker.encode_with_context(expert, names, native, ctx)
                            stream.synchronize()
                        else:
                            with torch.inference_mode():
                                if host_pair is not None:
                                    ctx.native_gpu[0].copy_(host_pair[0])
                                    ctx.native_gpu[1].copy_(host_pair[1])
                                    prefetcher.release(host_pair, None)
                                    host_pair = None
                                    native = ctx.native_gpu
                                else:
                                    with source_lock:
                                        native = tuple(t.clone() for t in expert_source(expert))
                                values, pair = worker.encode_with_context(expert, names, native, ctx)
                    else:
                        values, pair = worker.encode(expert, names)
                    with cv:
                        completed_results[expert] = (values, pair)
                        sem_acquired = False
                        cv.notify_all()
                except BaseException as exc:
                    if host_pair is not None:
                        can_release = True
                        if is_cuda and stream is not None:
                            # Fence any partial non-blocking H2D DMA on `stream` before
                            # returning `host_pair` to the prefetcher free pool.
                            try:
                                stream.synchronize()
                            except BaseException:
                                can_release = False
                                stream = None
                        if can_release:
                            prefetcher.release(host_pair, None)
                        host_pair = None
                    with cv:
                        failed_experts[expert] = exc
                        if expert < cancel_after[0]:
                            cancel_after[0] = expert
                        cv.notify_all()
                    if sem_acquired:
                        inflight_sem.release()
                        sem_acquired = False
                    return
        except BaseException as exc:
            if host_pair is not None:
                can_release = True
                if is_cuda and stream is not None:
                    try:
                        stream.synchronize()
                    except BaseException:
                        can_release = False
                        stream = None
                if can_release:
                    prefetcher.release(host_pair, None)
                host_pair = None
            if sem_acquired:
                inflight_sem.release()
                sem_acquired = False
            with cv:
                if fatal_error[0] is None:
                    fatal_error[0] = exc
                stop_all.set()
                cv.notify_all()
        finally:
            if stream is not None:
                try:
                    stream.synchronize()
                except BaseException as sync_exc:
                    with cv:
                        if fatal_error[0] is None:
                            fatal_error[0] = sync_exc
                        stop_all.set()
                        cv.notify_all()
            ctx = None
            with cv:
                active_workers[0] -= 1
                cv.notify_all()

    handles = [run_on_slot(i, worker_fn, i) for i in range(workers)]

    try:
        for start, stop, stage in groups:
            group_records = []
            group_metrics = []
            for expert in range(start, stop):
                with cv:
                    while (expert not in completed_results and expert not in failed_experts
                           and fatal_error[0] is None):
                        if committer is not None and committer.has_error():
                            stop_all.set()
                            cv.notify_all()
                            break
                        if _spill_gate_has_error(spill_gate):
                            stop_all.set()
                            cv.notify_all()
                            break
                        handle_err = next((err for h in handles if (err := slot_error(h)) is not None), None)
                        if handle_err is not None:
                            if fatal_error[0] is None:
                                fatal_error[0] = handle_err
                            stop_all.set()
                            cv.notify_all()
                            break
                        if active_workers[0] == 0 or all(is_slot_done(h) for h in handles):
                            if (expert not in completed_results and expert not in failed_experts
                                    and fatal_error[0] is None):
                                fatal_error[0] = RuntimeError(
                                    f"Ergo expert workers exited before completing expert {expert}"
                                )
                                stop_all.set()
                                cv.notify_all()
                            break
                        cv.wait(timeout=0.05)
                    if committer is not None and committer.has_error():
                        stop_all.set()
                        cv.notify_all()
                        committer.check_error()
                    if _spill_gate_has_error(spill_gate):
                        stop_all.set()
                        cv.notify_all()
                        _spill_gate_check_error(spill_gate)
                    if fatal_error[0] is not None:
                        stop_all.set()
                        cv.notify_all()
                        raise fatal_error[0]
                    if expert in failed_experts:
                        stop_all.set()
                        cv.notify_all()
                        raise failed_experts[expert]
                    values, pair = completed_results.pop(expert)
                inflight_sem.release()
                group_metrics.extend(pair)
                group_records.append((expert - start, values))

            _spill_gate_check_error(spill_gate)
            metadata = {"metrics": group_metrics}
            metadata.update(_cuda_group_metadata(device))
            if committer is not None:
                committer.submit(stage, start, stop, group_records, metadata)
            else:
                manifest = stages.write_batches(
                    stage, group_records, metadata,
                    segment_batches=GROUP_SIZE, segment_bytes=256 << 20,
                )
                try:
                    _validate_and_deliver_group(stages, stage, layer_id, start, stop, manifest, on_group)
                finally:
                    _fadvise_stage_files(stages, stage, manifest)
        _spill_gate_check_error(spill_gate)
    except BaseException:
        stop_all.set()
        if prefetcher is not None:
            prefetcher.close()
        for h in handles:
            try:
                wait_slot(h)
            except BaseException:
                pass
        if committer is not None:
            committer.abort()
        raise
    else:
        stop_all.set()
        if prefetcher is not None:
            prefetcher.close()
        for h in handles:
            wait_slot(h)
        if committer is not None:
            committer.finish()


def fit_experts(layer_id, mlp, row_stream, token_counts, stages, on_group, *, expert_source,
                route_bank=None, chunk_rows=2048, stage_bytes=8 << 30,
                workers=None, async_commit=None, spill_gate=None, hessian_block_rows=None):
    """Call on_group(layer_id, start, stop, packed_refs, metrics) after each group commits.

    Input iterators yield ordered (ordinal, [tokens, hidden] BF16) pairs. Native
    weights must be loaded afresh on retry. The caller runs the vendor MoE on
    subsequent wavefront replay, including per-expert RMS, native route weights,
    slot reduction, output cast, and shared branch addition.
    """
    up, down = mlp.experts.up_proj, mlp.experts.down_proj
    if (up.ndim != 3 or down.shape != (up.shape[0], up.shape[2], up.shape[1]) or up.device != down.device
            or up.dtype != torch.bfloat16 or down.dtype != torch.bfloat16 or not 1 <= layer_id <= 63):
        raise ValueError("invalid native Ergo expert geometry")
    is_cuda = mlp.experts.post_expert_norm.weight.is_cuda
    effective_workers = (DEFAULT_EXPERT_WORKERS if is_cuda else 1) if workers is None else int(workers)
    effective_async = is_cuda if async_commit is None else bool(async_commit)
    if effective_workers < 1:
        raise ValueError("Ergo expert worker count must be positive")

    worker = None
    completed = []
    pending_uncommitted = []

    def flush_uncommitted():
        nonlocal worker
        if not pending_uncommitted:
            return
        if worker is None:
            if effective_workers == 1 and not effective_async:
                worker = ExpertFit(mlp, row_stream, token_counts, chunk_rows, stage_bytes,
                                   expert_source, route_bank,
                                   hessian_block_rows=hessian_block_rows)
            else:
                worker = ExpertFit(mlp, row_stream, token_counts, chunk_rows, stage_bytes,
                                   expert_source, route_bank, allocate_buffers=False,
                                   hessian_block_rows=hessian_block_rows)
        if effective_workers == 1 and not effective_async:
            for start, stop, stage in pending_uncommitted:
                metrics = []
                metadata = {"metrics": metrics}

                def records(start=start, stop=stop):
                    for expert in range(start, stop):
                        _spill_gate_check_error(spill_gate)
                        values, pair = worker.encode(expert, module_names(layer_id, expert))
                        metrics.extend(pair)
                        yield expert - start, values
                    _spill_gate_check_error(spill_gate)
                    metadata.update(_cuda_group_metadata(mlp.experts.post_expert_norm.weight.device))

                manifest = stages.write_batches(stage, records(), metadata,
                                                segment_batches=GROUP_SIZE, segment_bytes=256 << 20)
                try:
                    _validate_and_deliver_group(stages, stage, layer_id, start, stop, manifest, on_group)
                finally:
                    _fadvise_stage_files(stages, stage, manifest)
                completed.append(stage)
        else:
            _run_uncommitted_span(
                layer_id, pending_uncommitted, worker, expert_source, stages, on_group,
                workers=effective_workers, async_commit=effective_async, spill_gate=spill_gate,
            )
            completed.extend(stage for _, _, stage in pending_uncommitted)
        pending_uncommitted.clear()

    for start in range(0, len(up), GROUP_SIZE):
        stop = min(start + GROUP_SIZE, len(up))
        stage = f"ergo-l{layer_id:02d}-experts-{start:03d}"
        manifest = stages.load(stage, checksum=True)
        if manifest is None:
            pending_uncommitted.append((start, stop, stage))
        else:
            flush_uncommitted()
            if len(manifest["entries"]) != stop - start:
                raise ValueError(f"incomplete Ergo expert group {stage}")
            validate_group(stages, stage, layer_id, start)
            _validate_and_deliver_group(stages, stage, layer_id, start, stop, manifest, on_group)
            completed.append(stage)
    flush_uncommitted()
    return completed
