"""Placement identity primitives, independent of the compiler and worker environment."""
from __future__ import annotations

import ctypes as c
import json
from pathlib import PurePosixPath
import re


class _Hash128(c.Structure):
    _fields_ = [("low", c.c_uint64), ("high", c.c_uint64)]

    def hex(self):
        return f"{self.high:016x}{self.low:016x}"


_lib = c.CDLL("libxxhash.so.0")


def _function(name, result, *arguments):
    function = getattr(_lib, name)
    function.restype = result
    function.argtypes = arguments
    return function


if _function("XXH_versionNumber", c.c_uint)() < 802:
    raise RuntimeError("placement requires libxxhash.so.0 >= 0.8.2")
_hash = _function("XXH3_128bits", _Hash128, c.c_char_p, c.c_size_t)
_create = _function("XXH3_createState", c.c_void_p)
_reset = _function("XXH3_128bits_reset", c.c_int, c.c_void_p)
_update = _function("XXH3_128bits_update", c.c_int, c.c_void_p, c.c_char_p, c.c_size_t)
_digest = _function("XXH3_128bits_digest", _Hash128, c.c_void_p)
_free = _function("XXH3_freeState", c.c_int, c.c_void_p)


def xxh128(data: bytes) -> str:
    return _hash(data, len(data)).hex()


def stream_xxh128(chunks) -> str:
    state = _create()
    if not state:
        raise MemoryError("XXH3_createState failed")
    try:
        if _reset(state):
            raise RuntimeError("XXH3_128bits_reset failed")
        for chunk in chunks:
            if _update(state, chunk, len(chunk)):
                raise RuntimeError("XXH3_128bits_update failed")
        result = _digest(state).hex()
    finally:
        failed = _free(state)
    if failed:
        raise RuntimeError("XXH3_freeState failed")
    return result


if xxh128(b"abc") != "06b05ab6733a618578af5f94892f3950" or stream_xxh128([b"a", b"bc"]) != xxh128(b"abc"):
    raise RuntimeError("unexpected XXH3-128 implementation")


def _object(pairs):
    obj = dict(pairs)
    if len(obj) != len(pairs):
        raise ValueError("duplicate JSON field")
    return obj


def _invalid(value):
    raise ValueError(f"unsupported placement value {value!r}")


def parse(data: bytes):
    return json.loads(data.decode("utf-8"), object_pairs_hook=_object, parse_constant=_invalid)


def _validate(value):
    if type(value) is dict:
        for name, item in value.items():
            if type(name) is not str:
                _invalid(name)
            _validate(item)
    elif type(value) is list:
        for item in value:
            _validate(item)
    elif type(value) is int:
        if not -(2**63) <= value < 2**64:
            _invalid(value)
    elif value is not None and type(value) not in (str, bool):
        _invalid(value)


def canonical(value) -> bytes:
    _validate(value)
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode()


def key(purpose: str, value) -> str:
    if not re.fullmatch(r"[a-z][a-z0-9-]*", purpose):
        raise ValueError("invalid placement key domain")
    return xxh128(b"placement-v1\0" + purpose.encode() + b"\0" + canonical(value))


def hexdigest(value, length=32):
    if type(value) is not str or len(value) != length or not re.fullmatch("[0-9a-f]+", value):
        raise ValueError(f"invalid {length}-digit placement digest")
    return value


def relative(path: str) -> str:
    if (type(path) is not str or not path or "\\" in path or "\0" in path
            or path.startswith("/") or any(p in ("", ".", "..") for p in path.split("/"))
            or PurePosixPath(path).as_posix() != path):
        raise ValueError(f"invalid placement path {path!r}")
    return path
