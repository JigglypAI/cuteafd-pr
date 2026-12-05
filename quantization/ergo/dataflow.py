"""Bounded Ergo host inputs, source expert extents, and native-slot replay.

Source-native expert storage is a single reusable pair during fitting. Replay
owns a separate reconstructed-only layer arena after that pair and the Hessian
staging banks retire. The vendor reduces unsorted top-k *slots*, not ascending
expert ids: a bounded tile of weighted FP32 slots preserves that reduction.
No unsummed output is written to disk.
"""
from __future__ import annotations

import collections
import importlib
import math
import os
from pathlib import Path
import queue
import threading

import torch

from . import recipe


class _BoundedChannel:
    """Stop-aware bounded SPSC channel with non-blocking close, fail, and abort."""

    def __init__(self, maxsize: int):
        self._maxsize = max(1, int(maxsize))
        self._cv = threading.Condition()
        self._buf = collections.deque()
        self._closed = False
        self._aborted = False
        self._error: BaseException | None = None

    def is_aborted(self) -> bool:
        with self._cv:
            return self._aborted

    def put(self, item) -> bool:
        """Enqueue item, blocking while full unless aborted/closed. Returns False if stopped."""
        with self._cv:
            while len(self._buf) >= self._maxsize and not self._aborted and not self._closed:
                self._cv.wait()
            if self._aborted or self._closed:
                return False
            self._buf.append(item)
            self._cv.notify_all()
            return True

    def close(self) -> None:
        """Signal normal EOF without blocking, even when buffer is full."""
        with self._cv:
            self._closed = True
            self._cv.notify_all()

    def fail(self, exc: BaseException, *, drop_buffered: bool = False) -> None:
        """Record a terminal error without blocking, even when buffer is full."""
        with self._cv:
            if self._error is None:
                self._error = exc
            if drop_buffered:
                self._buf.clear()
                self._aborted = True
            self._closed = True
            self._cv.notify_all()

    def abort(self) -> None:
        """Stop both sides immediately, clearing buffered items and waking all waiters."""
        with self._cv:
            self._aborted = True
            self._buf.clear()
            self._cv.notify_all()

    def get(self):
        """Return (True, item), (False, None) on clean EOF/abort, or raise recorded error."""
        with self._cv:
            while not self._buf and not self._closed and not self._aborted and self._error is None:
                self._cv.wait()
            if self._buf:
                item = self._buf.popleft()
                self._cv.notify_all()
                return True, item
            if self._error is not None:
                raise self._error
            return False, None


class SpillGate:
    """Gate extra expert workers behind ResidualSpill completion; fail-closed on spill error."""

    def __init__(self):
        self._cv = threading.Condition()
        self._ready = False
        self._error: BaseException | None = None

    def set(self) -> None:
        """Enable extra worker slots only after spill succeeded and VRAM was released."""
        with self._cv:
            if self._error is None:
                self._ready = True
                self._cv.notify_all()

    def fail(self, exc: BaseException) -> None:
        """Record spill failure without enabling extra worker slots."""
        with self._cv:
            if self._error is None:
                self._error = exc
            self._ready = False
            self._cv.notify_all()

    def is_set(self) -> bool:
        with self._cv:
            return self._ready and self._error is None

    def has_error(self) -> bool:
        with self._cv:
            return self._error is not None

    def check_error(self) -> None:
        with self._cv:
            err = self._error
        if err is not None:
            raise err

    def wait(self, timeout: float | None = None) -> bool:
        """Return True only when enabled without error; False on timeout or error."""
        with self._cv:
            if not self._ready and self._error is None:
                self._cv.wait(timeout=timeout)
            return self._ready and self._error is None


def _fadvise_dontneed(fd: int, offset: int = 0, length: int = 0) -> None:
    """Advise the kernel to drop streamed scratch pages to protect cgroup caps."""
    fadvise = getattr(os, "posix_fadvise", None)
    flag = getattr(os, "POSIX_FADV_DONTNEED", None)
    if fadvise is None or flag is None:
        return
    try:
        fadvise(fd, offset, length, flag)
    except OSError:
        pass


def _fadvise_stage_files(stages, stage: str, manifest) -> None:
    """Advise the kernel to drop committed StageStore segment pages from page cache."""
    if not isinstance(manifest, dict):
        return
    directory_fn = getattr(stages, "directory", None)
    if directory_fn is None:
        return
    try:
        stage_dir = directory_fn(stage)
    except (OSError, ValueError):
        return
    for fname in sorted({e["filename"] for e in manifest.get("entries", ()) if "filename" in e}):
        try:
            fd = os.open(stage_dir / fname, os.O_RDONLY)
            try:
                _fadvise_dontneed(fd, 0, 0)
            finally:
                os.close(fd)
        except OSError:
            pass


class InputBank:
    """One CPU BF16 bank, immutable ordered record boundaries, reusable transfer."""

    def __init__(self, tokens, width):
        if tokens <= 0 or width <= 0:
            raise ValueError("empty Ergo input bank")
        self.latent = torch.empty((tokens, width), dtype=torch.bfloat16, device="cpu")
        self.offsets = [0]
        self._transfer = None

    def append(self, ordinal, x):
        start = self.offsets[-1]
        end = start + len(x)
        if ordinal != len(self.offsets) - 1 or x.ndim != 2 or x.shape[1] != self.latent.shape[1] or not len(x) or end > len(self.latent):
            raise ValueError("invalid Ergo input bank record")
        if x.dtype != torch.bfloat16:
            raise ValueError("Ergo input bank requires native BF16 rows")
        self.latent[start:end].copy_(x)
        self.offsets.append(end)

    def seal(self):
        if self.offsets[-1] != len(self.latent):
            raise ValueError("incomplete Ergo input bank")
        return self

    @classmethod
    def collect(cls, inputs, tokens, width):
        bank = cls(tokens, width)
        for ordinal, x in inputs:
            bank.append(ordinal, x)
        return bank.seal()

    def records(self, device, *, start=0):
        """Views remain valid until the next record; never retain a device view."""
        capacity = max(b - a for a, b in zip(self.offsets, self.offsets[1:]))
        if self._transfer is None:
            self._transfer = RowTransfer(capacity, self.latent.shape[1], device)
        if self._transfer.device != torch.device(device):
            raise ValueError("Ergo record stream device changed")
        for ordinal in range(start, len(self.offsets) - 1):
            first, last = self.offsets[ordinal:ordinal + 2]
            yield ordinal, self._transfer.copy(self.latent[first:last])

    def release_transfer(self):
        self._transfer = None

    def windows(self, capacity, *, start=0):
        """Whole original records in bounded contiguous windows."""
        ordinal = start
        while ordinal < len(self.offsets) - 1:
            first = self.offsets[ordinal]
            end = ordinal + 1
            if self.offsets[end] - first > capacity:
                raise ValueError("Ergo record exceeds replay tile capacity")
            while end < len(self.offsets) - 1 and self.offsets[end + 1] - first <= capacity:
                end += 1
            yield ordinal, end, first, self.offsets[end]
            ordinal = end


class RowTransfer:
    def __init__(self, capacity, width, device, *, chunk_rows=2048):
        self.device = torch.device(device)
        self.rows = torch.empty((capacity, width), dtype=torch.bfloat16, device=device)
        self.host = torch.empty((min(capacity, chunk_rows), width), dtype=torch.bfloat16,
                                device="cpu", pin_memory=self.device.type == "cuda")

    def copy(self, source):
        if len(source) > len(self.rows) or source.dtype != torch.bfloat16:
            raise ValueError("invalid Ergo transfer extent")
        chunk = len(self.host)
        for offset in range(0, len(source), chunk):
            part = source[offset:offset + chunk]
            pinned = self.host[:len(part)]
            pinned.copy_(part)
            # Blocking transfer: the host chunk may be reused immediately.
            self.rows[offset:offset + len(part)].copy_(pinned)
        return self.rows[:len(source)]


class ExpertSource:
    """Read the two contiguous native expert extents exactly once per fit.

    Checkpoint descriptors already verify the full source inventory. Pread
    directly into pinned reusable tensors: no 16-GiB source tensor, mmap
    materialization or transient bytearray of a whole expert pair.
    """

    def __init__(self, family, index):
        checkpoint = family.checkpoint
        self.device = torch.device(family.device)
        self.extents = []
        self.host = []
        self.gpu = []
        self.shapes = ((recipe.HIDDEN, 4096), (4096, recipe.HIDDEN))
        self.read_bytes = 0
        self.last = -1
        self._lock = threading.Lock()
        try:
            for leaf, shape in (("up_proj", self.shapes[0]), ("down_proj", self.shapes[1])):
                key = f"layers.{index}.feed_forward.{leaf}"
                desc = checkpoint.descriptor(key)
                shard = checkpoint.index[key]
                first, last = desc["data_offsets"]
                nbytes = math.prod(shape) * 2
                if (desc["shape"] != [recipe.EXPERTS, *shape] or desc["dtype"] != "BF16"
                        or last - first != recipe.EXPERTS * nbytes):
                    raise ValueError(f"invalid Ergo native expert extent {key}")
                fd = os.open(checkpoint.snapshot / shard, os.O_RDONLY)
                self.extents.append((fd, checkpoint.header_offsets[shard] + first, nbytes))
        except BaseException:
            self.close()
            raise

    def _ensure_direct_buffers(self):
        if not self.host:
            pin = self.device.type == "cuda"
            self.host = [
                torch.empty(shape, dtype=torch.bfloat16, device="cpu", pin_memory=pin)
                for shape in self.shapes
            ]
        if not self.gpu:
            self.gpu = [
                torch.empty(shape, dtype=torch.bfloat16, device=self.device)
                for shape in self.shapes
            ]

    def _pread_pair(self, expert, host_pair):
        if not self.last < expert < recipe.EXPERTS:
            raise ValueError("native experts must be read once, in ascending order")
        for (fd, base, nbytes), host in zip(self.extents, host_pair, strict=True):
            buffer = memoryview(host.view(torch.uint8).numpy()).cast("B")
            start = base + expert * nbytes
            read = 0
            while read < nbytes:
                end = min(read + (16 << 20), nbytes)
                length = os.preadv(fd, [buffer[read:end]], start + read)
                if length <= 0:
                    raise OSError("truncated Ergo native expert")
                read += length
            _fadvise_dontneed(fd, start, nbytes)
            self.read_bytes += nbytes
        self.last = expert

    def read_host(self, expert, host_pair):
        """Read one native expert pair into caller-owned host tensors in ascending order."""
        with self._lock:
            self._pread_pair(expert, host_pair)
        return host_pair

    def __call__(self, expert):
        with self._lock:
            self._ensure_direct_buffers()
            self._pread_pair(expert, self.host)
            for host, gpu in zip(self.host, self.gpu, strict=True):
                gpu.copy_(host)
        return tuple(self.gpu)

    def close(self):
        for fd, _, _ in self.extents:
            os.close(fd)
        self.extents.clear()
        self.host.clear()
        self.gpu.clear()

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()


class ExpertPrefetcher:
    """Read native experts sequentially on a background thread into reusable pinned slots."""

    def __init__(self, source, expert_ids, *, slots=5):
        self.source = source
        self.expert_ids = list(expert_ids)
        self.device = torch.device(source.device)
        pin = self.device.type == "cuda"
        self._slots = max(1, min(int(slots), max(1, len(self.expert_ids))))
        self._free = queue.Queue()
        self._ready = queue.Queue()
        self._stop = threading.Event()
        self._error = None
        for _ in range(self._slots):
            pair = tuple(
                torch.empty(shape, dtype=torch.bfloat16, device="cpu", pin_memory=pin)
                for shape in source.shapes
            )
            self._free.put((pair, None))
        self._thread = threading.Thread(target=self._run, name="ergo-expert-prefetch", daemon=True)
        self._thread.start()

    def _run(self):
        try:
            for expert in self.expert_ids:
                while not self._stop.is_set():
                    try:
                        host_pair, event = self._free.get(timeout=0.05)
                        break
                    except queue.Empty:
                        continue
                else:
                    return
                if event is not None:
                    event.synchronize()
                if self._stop.is_set():
                    return
                self.source.read_host(expert, host_pair)
                self._ready.put((expert, host_pair))
        except BaseException as exc:
            self._error = exc
            self._ready.put(exc)
        finally:
            self._ready.put(None)

    def next_expert(self):
        """Return (expert, host_pair) or None when exhausted; re-raises reader errors."""
        item = self._ready.get()
        if item is None:
            self._ready.put(None)
            return None
        if isinstance(item, BaseException):
            self._ready.put(item)
            raise item
        return item

    def release(self, host_pair, event=None):
        """Return host_pair to the free pool once H2D copy event completes."""
        self._free.put((host_pair, event))

    def close(self):
        self._stop.set()
        self._thread.join()

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()


class ResidualSpill:
    """Async GPU-to-raw-disk spill and prefetched reader for intra-layer FP32 residuals.

    Eliminates per-256MB fsync stalls, safetensors re-encoding, and page-cache
    bloat for transient within-layer residuals while preserving exact FP32 bits.
    Layer-boundary crash recovery still rests on atomic StageStore boundaries.
    """

    def __init__(self, directory, tensor, offsets_by_split, *, chunk_rows=2048):
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True)
        self.path = self.directory / "residual.raw"
        self.width = tensor.shape[1]
        self.total_rows = tensor.shape[0]
        self.dtype = tensor.dtype
        self.element_size = tensor.element_size()
        self.offsets_by_split = {s: list(off) for s, off in offsets_by_split.items()}
        self._device = tensor.device
        self._tensor = tensor
        self._chunk_rows = int(chunk_rows)
        self._done = threading.Event()
        self._error = None
        self._ready_event = (
            torch.cuda.Event() if self._device.type == "cuda" else None
        )
        if self._ready_event is not None:
            self._ready_event.record(torch.cuda.current_stream(self._device))
        self._thread = threading.Thread(target=self._write, name="ergo-residual-spill", daemon=True)
        self._thread.start()

    def _write(self):
        fd = None
        copy_stream = None
        host_bufs = None
        try:
            is_cuda = self._device.type == "cuda"
            if is_cuda:
                torch.cuda.set_device(self._device)
                copy_stream = torch.cuda.Stream(device=self._device)
                copy_stream.wait_event(self._ready_event)
                if self._tensor is not None:
                    self._tensor.record_stream(copy_stream)
            host_bufs = [
                torch.empty((self._chunk_rows, self.width), dtype=self.dtype,
                            device="cpu", pin_memory=is_cuda)
                for _ in range(2)
            ]
            events = [torch.cuda.Event() if is_cuda else None for _ in range(2)]
            fd = os.open(self.path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
            written = 0
            advised = 0
            advise_stride = 256 << 20
            pending = None

            def write_buf(buf, rows):
                nonlocal written, advised
                nbytes = rows * self.width * self.element_size
                view = memoryview(buf[:rows].view(torch.uint8).numpy()).cast("B")
                pos = 0
                while pos < nbytes:
                    n = os.write(fd, view[pos:pos + min(16 << 20, nbytes - pos)])
                    if n <= 0:
                        raise OSError("short write in Ergo residual spill")
                    pos += n
                written += nbytes
                if written - advised >= advise_stride:
                    _fadvise_dontneed(fd, advised, written - advised)
                    advised = written

            slot = 0
            for start in range(0, self.total_rows, self._chunk_rows):
                stop = min(start + self._chunk_rows, self.total_rows)
                rows = stop - start
                if is_cuda:
                    with torch.cuda.stream(copy_stream):
                        host_bufs[slot][:rows].copy_(self._tensor[start:stop], non_blocking=True)
                        events[slot].record(copy_stream)
                else:
                    host_bufs[slot][:rows].copy_(self._tensor[start:stop])
                if pending is not None:
                    prev_slot, prev_rows = pending
                    if is_cuda:
                        events[prev_slot].synchronize()
                    write_buf(host_bufs[prev_slot], prev_rows)
                pending = (slot, rows)
                slot ^= 1
            if pending is not None:
                prev_slot, prev_rows = pending
                if is_cuda:
                    events[prev_slot].synchronize()
                write_buf(host_bufs[prev_slot], prev_rows)
            if written > advised:
                _fadvise_dontneed(fd, advised, written - advised)
            expected = self.total_rows * self.width * self.element_size
            if written != expected:
                raise OSError(f"incomplete Ergo residual spill: {written} != {expected}")
        except BaseException as exc:
            self._error = exc
        finally:
            # Drain any in-flight D2H copies on copy_stream BEFORE closing/releasing
            # pinned host buffers, dropping self._tensor, or signalling completion.
            if copy_stream is not None:
                try:
                    copy_stream.synchronize()
                except BaseException as sync_exc:
                    if self._error is None:
                        self._error = sync_exc
            if fd is not None:
                try:
                    os.close(fd)
                except OSError:
                    pass
            host_bufs = None
            # Drop GPU tensor reference only after copy_stream is fully drained.
            self._tensor = None
            self._done.set()

    def is_done(self) -> bool:
        return self._done.is_set()

    def wait(self) -> None:
        self._done.wait()
        if self._error is not None:
            raise self._error

    def records(self, split: str, device, *, start: int = 0):
        """Stream FP32 [1, L, HIDDEN] records for split with background pinned prefetch."""
        self.wait()
        dev = torch.device(device)
        is_cuda = dev.type == "cuda"
        offsets = self.offsets_by_split[split]
        count = len(offsets) - 1
        if start >= count:
            return
        max_rows = max(offsets[i + 1] - offsets[i] for i in range(start, count))
        row_bytes = self.width * self.element_size
        free_q = queue.Queue()
        ready_q = queue.Queue()
        stop = threading.Event()
        for _ in range(2):
            buf = torch.empty((max_rows, self.width), dtype=self.dtype, device="cpu", pin_memory=is_cuda)
            free_q.put((buf, None))

        def reader():
            fd = None
            try:
                fd = os.open(self.path, os.O_RDONLY)
                advised = offsets[start] * row_bytes
                advise_stride = 256 << 20
                for ordinal in range(start, count):
                    while not stop.is_set():
                        try:
                            buf, event = free_q.get(timeout=0.05)
                            break
                        except queue.Empty:
                            continue
                    else:
                        return
                    if event is not None:
                        event.synchronize()
                    if stop.is_set():
                        return
                    lo, hi = offsets[ordinal], offsets[ordinal + 1]
                    rows = hi - lo
                    nbytes = rows * row_bytes
                    file_pos = lo * row_bytes
                    view = memoryview(buf[:rows].view(torch.uint8).numpy()).cast("B")
                    got = 0
                    while got < nbytes:
                        end = min(got + (16 << 20), nbytes)
                        n = os.preadv(fd, [view[got:end]], file_pos + got)
                        if n <= 0:
                            raise OSError("truncated Ergo residual spill read")
                        got += n
                    end_pos = file_pos + nbytes
                    if end_pos - advised >= advise_stride:
                        _fadvise_dontneed(fd, advised, end_pos - advised)
                        advised = end_pos
                    ready_q.put((ordinal, rows, buf))
            except BaseException as exc:
                ready_q.put(exc)
            finally:
                if fd is not None:
                    _fadvise_dontneed(fd, 0, 0)
                    os.close(fd)
                ready_q.put(None)

        thread = threading.Thread(target=reader, name="ergo-residual-read", daemon=True)
        thread.start()
        copy_stream = torch.cuda.Stream(device=dev) if is_cuda else None
        gpu_bufs = (
            [torch.empty((max_rows, self.width), dtype=self.dtype, device=dev) for _ in range(2)]
            if is_cuda else None
        )
        gslot = 0
        try:
            while True:
                item = ready_q.get()
                if item is None:
                    break
                if isinstance(item, BaseException):
                    raise item
                ordinal, rows, host_buf = item
                if is_cuda:
                    target = gpu_bufs[gslot][:rows]
                    gslot ^= 1
                    copy_stream.wait_stream(torch.cuda.current_stream(dev))
                    with torch.cuda.stream(copy_stream):
                        target.copy_(host_buf[:rows], non_blocking=True)
                        done_ev = torch.cuda.Event()
                        done_ev.record(copy_stream)
                    torch.cuda.current_stream(dev).wait_stream(copy_stream)
                    free_q.put((host_buf, done_ev))
                    yield ordinal, target.unsqueeze(0)
                else:
                    out = host_buf[:rows].clone().unsqueeze(0)
                    free_q.put((host_buf, None))
                    yield ordinal, out
        finally:
            stop.set()
            thread.join()
            if copy_stream is not None:
                try:
                    copy_stream.synchronize()
                except RuntimeError:
                    pass

    def cleanup(self):
        self._done.wait()
        try:
            if self.path.exists():
                self.path.unlink()
            if self.directory.exists():
                try:
                    self.directory.rmdir()
                except OSError:
                    pass
        finally:
            if self._error is not None:
                raise self._error


def prefetch_stage_records(stages, stage_name, device, *, start=0, depth=2):
    """Stream StageStore activation records with background read-ahead and page-cache eviction."""
    manifest = stages.load(stage_name)
    if manifest is None:
        raise ValueError(f"Ergo stage is missing: {stage_name}")
    entries = manifest["entries"]
    total = len(entries)
    if start >= total:
        return
    dev = torch.device(device)
    is_cuda = dev.type == "cuda"
    ch = _BoundedChannel(maxsize=max(1, int(depth)))
    stage_dir = stages.directory(stage_name)

    def reader():
        last_file = None
        try:
            for index in range(start, total):
                if ch.is_aborted():
                    return
                entry = entries[index]
                filename = entry["filename"]
                if last_file is not None and filename != last_file:
                    try:
                        fd = os.open(stage_dir / last_file, os.O_RDONLY)
                        try:
                            _fadvise_dontneed(fd, 0, 0)
                        finally:
                            os.close(fd)
                    except OSError:
                        pass
                last_file = filename
                payload = stages.read_batch(stage_name, index, device="cpu")
                state = payload["state"]
                if not ch.put((index, state)):
                    return
            if last_file is not None:
                try:
                    fd = os.open(stage_dir / last_file, os.O_RDONLY)
                    try:
                        _fadvise_dontneed(fd, 0, 0)
                    finally:
                        os.close(fd)
                except OSError:
                    pass
        except BaseException as exc:
            ch.fail(exc)
        finally:
            ch.close()

    thread = threading.Thread(target=reader, name="ergo-stage-prefetch", daemon=True)
    thread.start()
    try:
        while True:
            ok, item = ch.get()
            if not ok:
                break
            index, state = item
            yield index, state.to(dev, non_blocking=is_cuda)
    finally:
        ch.abort()
        thread.join()


def async_write_activations(stages, name, produce, count, *,
                            segment_bytes=1 << 30, segment_batches=128, depth=2):
    """Overlap GPU activation production with background StageStore serialization & fsync.

    Strictly fail-closed: any producer or writer exception aborts immediately and
    re-raises on the caller thread before returning.
    """
    prior = stages.load(name)
    if prior is not None:
        if len(prior["entries"]) != count:
            raise ValueError("committed activation count differs from the frozen prompt count")
        return prior

    ch = _BoundedChannel(maxsize=max(1, int(depth)))
    free_q = queue.Queue()
    start_ready = threading.Event()
    consumer_started = [False]
    writer_error = []
    start_box = []
    result_box = []
    stop = threading.Event()

    def writer():
        def consumer(first):
            start_box.append(first)
            consumer_started[0] = True
            start_ready.set()
            while True:
                ok, item = ch.get()
                if not ok:
                    break
                index, cpu_state, ev, buf, fin_cpu = item
                if ev is not None:
                    ev.synchronize()
                if fin_cpu is not None and not bool(fin_cpu.item()):
                    if buf is not None:
                        free_q.put(buf)
                    raise ValueError(f"non-finite Ergo activation in {name}/{index}")
                try:
                    yield index, {"state": cpu_state}
                finally:
                    if buf is not None:
                        free_q.put(buf)

        try:
            res = stages.write_activations(
                name, consumer, count,
                segment_bytes=segment_bytes, segment_batches=segment_batches,
            )
            # Advise the kernel to drop committed segment pages from cgroup cache.
            _fadvise_stage_files(stages, name, res)
            result_box.append(res)
        except BaseException as exc:
            writer_error.append(exc)
            stop.set()
            ch.abort()
        finally:
            stop.set()
            ch.abort()
            start_ready.set()

    thread = threading.Thread(target=writer, name="ergo-stage-writer", daemon=True)
    thread.start()
    start_ready.wait()
    if writer_error:
        thread.join()
        raise writer_error[0]
    if not consumer_started[0]:
        # Full resumed journal lacked manifest.json; write_activations committed it
        # directly without invoking consumer(first), so no producer run is needed.
        thread.join()
        if writer_error:
            raise writer_error[0]
        return result_box[0]
    first = start_box[0]

    copy_stream = None
    pool_initialized = False
    pool_slots = max(2, int(depth) + 1)
    gen = None
    try:
        try:
            if first < count:
                gen = iter(produce(first))
                for index, state in gen:
                    if stop.is_set():
                        break
                    if state.is_cuda:
                        if copy_stream is None:
                            copy_stream = torch.cuda.Stream(device=state.device)
                        if not pool_initialized:
                            # Reuse a bounded pool of pinned host buffers (max 2048 tokens)
                            # to avoid per-record cudaHostAlloc syscalls.
                            cap = max(2048, state.shape[-2] if state.ndim >= 2 else state.numel())
                            width = state.shape[-1]
                            for _ in range(pool_slots):
                                free_q.put((
                                    torch.empty((cap, width), dtype=state.dtype, device="cpu", pin_memory=True),
                                    torch.empty((), dtype=torch.bool, device="cpu", pin_memory=True),
                                ))
                            pool_initialized = True
                        while not stop.is_set():
                            try:
                                buf = free_q.get(timeout=0.05)
                                break
                            except queue.Empty:
                                continue
                        else:
                            break
                        host_tensor, fin_cpu = buf
                        flat = state.reshape(-1, state.shape[-1])
                        if len(flat) > len(host_tensor):
                            host_tensor = torch.empty((len(flat), state.shape[-1]), dtype=state.dtype,
                                                      device="cpu", pin_memory=True)
                            buf = (host_tensor, fin_cpu)
                        fin_gpu = torch.isfinite(state).all()
                        state.record_stream(copy_stream)
                        fin_gpu.record_stream(copy_stream)
                        copy_stream.wait_stream(torch.cuda.current_stream(state.device))
                        with torch.cuda.stream(copy_stream):
                            cpu_view = host_tensor[:len(flat)].reshape(state.shape)
                            cpu_view.copy_(state, non_blocking=True)
                            fin_cpu.copy_(fin_gpu, non_blocking=True)
                            ev = torch.cuda.Event()
                            ev.record(copy_stream)
                        payload = (index, cpu_view, ev, buf, fin_cpu)
                    else:
                        if not torch.isfinite(state).all().item():
                            raise ValueError(f"non-finite Ergo activation in {name}/{index}")
                        payload = (index, state.detach().cpu().contiguous(), None, None, None)
                    if not ch.put(payload):
                        break
            ch.close()
        except BaseException as exc:
            stop.set()
            ch.fail(exc, drop_buffered=True)
            raise
        finally:
            try:
                if gen is not None and hasattr(gen, "close"):
                    gen.close()
            except BaseException as close_exc:
                stop.set()
                ch.fail(close_exc, drop_buffered=True)
                raise
            finally:
                thread.join()
    finally:
        if copy_stream is not None:
            try:
                copy_stream.synchronize()
            except RuntimeError:
                pass
    if writer_error:
        raise writer_error[0]
    return result_box[0]


def load_core_layer(family, index):
    """The pinned official mixed-dtype mapping, without resident routed weights."""
    if index == 0:
        return family.load_layer(index)
    native_state_entry = importlib.import_module(type(family).__module__).native_state_entry
    with torch.device("meta"):
        layer = family.vendor.ErgoDecoderLayer(family.config, index)
    state = {}
    prefix = f"layers.{index}."
    for key in family.tensors(index):
        name = key.removeprefix(prefix)
        if name in ("feed_forward.up_proj", "feed_forward.down_proj"):
            continue
        target, tensor = native_state_entry(name, family.checkpoint.load(key, native=True))
        state[target] = tensor
    missing, unexpected = layer.load_state_dict(state, strict=False, assign=True)
    if set(missing) != {"mlp.experts.up_proj", "mlp.experts.down_proj"} or unexpected:
        raise ValueError("Ergo core-only load differs from vendor state inventory")
    if not layer.mlp.experts.up_proj.is_meta or not layer.mlp.experts.down_proj.is_meta:
        raise ValueError("Ergo streamed fit must not allocate native expert matrices")
    # The reference explicitly constructs modules with default FP32. Give the
    # two omitted meta Parameters their checkpoint dtype without materializing
    # either stack. All remaining tensors took their native dtype from state.
    for name in ("up_proj", "down_proj"):
        param = getattr(layer.mlp.experts, name)
        setattr(layer.mlp.experts, name, torch.nn.Parameter(param.to(torch.bfloat16), requires_grad=False))
    return layer.eval()


REPLAY_ROWS = 32768
EXPERT_CHUNK_ROWS = 2048


def replay_owner_bytes(tile_rows=REPLAY_ROWS, chunk_rows=EXPERT_CHUNK_ROWS):
    """Named persistent allocations plus the single mandatory native RMS result."""
    h, i = recipe.HIDDEN, 4096
    return {
        "reconstructed_k4_bf16_layer": 2 * recipe.EXPERTS * h * i * 2,
        "native_slot_tile_fp32": tile_rows * 8 * h * 4,
        "sum_tile_fp32": tile_rows * h * 4,
        "sum_tile_bf16": tile_rows * h * 2,
        "input_transfer_tile_bf16": tile_rows * h * 2,
        "selected_rows_bf16": chunk_rows * h * 2,
        "relu2_rows_bf16": chunk_rows * i * 2,
        "down_rows_bf16": chunk_rows * h * 2,
        "norm_input_fp32": chunk_rows * h * 4,
        # Native torch.nn.functional.rms_norm has no out overload. Preserve
        # the actual pinned operation, charge exactly one bounded result
        # (the previous result is retired before the next chunk).
        "native_rms_result_fp32_peak_transient": chunk_rows * h * 4,
        "weighted_rows_fp32": chunk_rows * h * 4,
        "slot_position_indices": chunk_rows * 2 * 8,
        "slot_coefficients": chunk_rows * 4,
    }


def _iter_replay_batches(stages, items, *, depth=4):
    """Read SlotReplay stage batches ahead on a background thread using a stop-aware channel."""
    ch = _BoundedChannel(maxsize=max(1, int(depth)))

    def _reader():
        try:
            for name, offset, e in items:
                if ch.is_aborted():
                    return
                values = stages.read_batch(name, offset)
                if not ch.put((name, e, values)):
                    return
        except BaseException as exc:
            ch.fail(exc, drop_buffered=True)
        finally:
            ch.close()

    reader = threading.Thread(target=_reader, name="ergo-replay-load", daemon=True)
    reader.start()
    try:
        while True:
            ok, item = ch.get()
            if not ok:
                break
            yield item
    finally:
        ch.abort()
        reader.join()


class SlotReplay:
    """Bounded, native-order causal replay of serialized K4 expert matrices.

    All reconstructed matrices belong to this replay phase only. The source
    pair and expert calibration staging are already retired. Native top-k is
    unsorted; slot placement (not expert execution order) determines the
    vendor FP32 sum before the BF16 cast and shared branch addition.
    """

    def __init__(self, experts, stages, names, layer, *, device, tile_rows=REPLAY_ROWS, chunk_rows=EXPERT_CHUNK_ROWS):
        from .experts import GROUP_SIZE, SUFFIXES, decode, module_names
        if len(names) != math.ceil(recipe.EXPERTS / GROUP_SIZE):
            raise ValueError("incomplete Ergo replay expert inventory")
        self.experts = experts
        self.device = torch.device(device)
        self.tile_rows = tile_rows
        self.chunk_rows = chunk_rows
        h, i = recipe.HIDDEN, 4096
        self.owners = replay_owner_bytes(tile_rows, chunk_rows)
        if self.device.type == "cuda":
            free, total = torch.cuda.mem_get_info(self.device)
            need = sum(self.owners.values())
            if need > free:
                raise MemoryError(f"Ergo replay needs {need} named resident bytes, device free={free}, total={total}")
        self.up = torch.empty((recipe.EXPERTS, h, i), dtype=torch.bfloat16, device=device)
        self.down = torch.empty((recipe.EXPERTS, i, h), dtype=torch.bfloat16, device=device)
        # Pipeline stage disk reads ahead of GPU EXL3 Hadamard reconstruction.
        items = [
            (name, e - start, e)
            for start, name in zip(range(0, recipe.EXPERTS, GROUP_SIZE), names, strict=True)
            for e in range(start, min(start + GROUP_SIZE, recipe.EXPERTS))
        ]
        if self.device.type == "cuda":
            source = _iter_replay_batches(stages, items, depth=4)
        else:
            source = ((name, e, stages.read_batch(name, offset)) for name, offset, e in items)
        try:
            for name, e, values in source:
                keys = module_names(layer, e)
                if values.keys() != {f"{k}.{s}" for k in keys for s in SUFFIXES}:
                    raise ValueError(f"invalid Ergo replay record {name}/{e}")
                for key, target in zip(keys, (self.up[e], self.down[e]), strict=True):
                    packed = {suffix: values[f"{key}.{suffix}"] for suffix in SUFFIXES}
                    target.copy_(decode(packed, target))
        finally:
            source.close()
        self.allocate_scratch()

    def allocate_scratch(self):
        h, i = self.up.shape[1:]
        tile_rows, chunk_rows, device = self.tile_rows, self.chunk_rows, self.device
        self.transfer = RowTransfer(tile_rows, h, device)
        self.slots = torch.empty((tile_rows, 8, h), dtype=torch.float32, device=device)
        self.summed = torch.empty((tile_rows, h), dtype=torch.float32, device=device)
        self.output = torch.empty((tile_rows, h), dtype=torch.bfloat16, device=device)
        self.selected = torch.empty((chunk_rows, h), dtype=torch.bfloat16, device=device)
        self.lifted = torch.empty((chunk_rows, i), dtype=torch.bfloat16, device=device)
        self.projected = torch.empty((chunk_rows, h), dtype=torch.bfloat16, device=device)
        self.norm_input = torch.empty((chunk_rows, h), dtype=torch.float32, device=device)
        self.weighted = torch.empty((chunk_rows, h), dtype=torch.float32, device=device)
        self.positions = torch.empty((chunk_rows,), dtype=torch.int64, device=device)
        self.rows = torch.empty_like(self.positions)
        self.coefficients = torch.empty((chunk_rows,), dtype=torch.float32, device=device)
        self.host_coefficients = torch.empty((chunk_rows,), dtype=torch.float32, device="cpu",
                                             pin_memory=self.device.type == "cuda")

    def window(self, inputs, ids, gamma):
        from torch.nn.functional import rms_norm
        if ids.shape != (len(inputs), 8) or gamma.shape != ids.shape:
            raise ValueError("invalid Ergo native slot tile")
        # Each flattened slot is written exactly once; stable argsort groups
        # native slot positions by expert without changing the reduction order.
        if self.device.type == "cuda":
            flat = ids.to(self.device, non_blocking=True).flatten()
            weights = gamma.to(self.device, non_blocking=True).flatten()
            order = torch.argsort(flat, stable=True)
            counts = torch.bincount(flat, minlength=self.up.shape[0]).tolist()
            if len(counts) != self.up.shape[0]:
                raise ValueError("invalid Ergo expert id in slot tile")
            slots = self.slots[:len(inputs)].flatten(0, 1)
            offset = 0
            for expert, count in enumerate(counts):
                if not count:
                    continue
                positions = order[offset:offset + count]
                offset += count
                for part in positions.split(self.chunk_rows):
                    n = len(part)
                    rows, coefficients = self.rows[:n], self.coefficients[:n]
                    torch.div(part, 8, rounding_mode="floor", out=rows)
                    torch.index_select(weights, 0, part, out=coefficients)
                    x, lift = self.selected[:n], self.lifted[:n]
                    projected, weighted = self.projected[:n], self.weighted[:n]
                    torch.index_select(inputs, 0, rows, out=x)
                    torch.mm(x, self.up[expert], out=lift)
                    lift.relu_().square_()
                    torch.mm(lift, self.down[expert], out=projected)
                    norm_input = self.norm_input[:n]
                    norm_input.copy_(projected)
                    norm = rms_norm(norm_input, (projected.shape[-1],), eps=self.experts.post_expert_norm.eps)
                    norm.mul_(self.experts.post_expert_norm.weight[expert])
                    projected.copy_(norm)
                    del norm
                    torch.mul(projected, coefficients[:, None], out=weighted)
                    slots.index_copy_(0, part, weighted)
            torch.sum(self.slots[:len(inputs)], dim=1, out=self.summed[:len(inputs)])
            self.output[:len(inputs)].copy_(self.summed[:len(inputs)])
            return self.output[:len(inputs)]
        flat = ids.flatten()
        order = torch.argsort(flat, stable=True)
        counts = torch.bincount(flat, minlength=self.up.shape[0]).tolist()
        if len(counts) != self.up.shape[0]:
            raise ValueError("invalid Ergo expert id in slot tile")
        weights = gamma.flatten()
        slots = self.slots[:len(inputs)].flatten(0, 1)
        offset = 0
        for expert, count in enumerate(counts):
            positions = order[offset:offset + count]
            offset += count
            for part in positions.split(self.chunk_rows):
                n = len(part)
                if not n:
                    continue
                position, rows, coefficients = self.positions[:n], self.rows[:n], self.coefficients[:n]
                position.copy_(part)
                torch.div(position, 8, rounding_mode="floor", out=rows)
                torch.index_select(weights, 0, part, out=self.host_coefficients[:n])
                coefficients.copy_(self.host_coefficients[:n])
                x, lift = self.selected[:n], self.lifted[:n]
                projected, weighted = self.projected[:n], self.weighted[:n]
                torch.index_select(inputs, 0, rows, out=x)
                torch.mm(x, self.up[expert], out=lift)
                # Pinned vendor ReLU squared, in reusable private storage.
                lift.relu_().square_()
                torch.mm(lift, self.down[expert], out=projected)
                norm_input = self.norm_input[:n]
                norm_input.copy_(projected)
                norm = rms_norm(norm_input, (projected.shape[-1],), eps=self.experts.post_expert_norm.eps)
                norm.mul_(self.experts.post_expert_norm.weight[expert])
                projected.copy_(norm)  # vendor normalizes in FP32, then casts BF16
                del norm
                torch.mul(projected, coefficients[:, None], out=weighted)
                slots.index_copy_(0, position, weighted)
        torch.sum(self.slots[:len(inputs)], dim=1, out=self.summed[:len(inputs)])
        self.output[:len(inputs)].copy_(self.summed[:len(inputs)])  # vendor casts before shared add
        return self.output[:len(inputs)]

    def records(self, bank, *, start=0):
        for first, last, begin, end in bank.windows(self.tile_rows, start=start):
            inputs = self.transfer.copy(bank.latent[begin:end])
            routed = self.window(inputs, bank.ids[begin:end], bank.weights[begin:end])
            for ordinal in range(first, last):
                lo, hi = bank.offsets[ordinal] - begin, bank.offsets[ordinal + 1] - begin
                yield ordinal, inputs[lo:hi], routed[lo:hi]
