"""Build the pinned EXL3 torch.ops extension for MaxQ without a GPU lease."""
import argparse
import os
from pathlib import Path

import torch
from torch.utils.cpp_extension import load
from ernie55_flash.identity import fork_identity
from inkling2.numerical import fork_module
from kimi_k3.uniform_k2.storage import atomic_json, sha256_file


def build(directory):
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "" or os.environ.get("TORCH_CUDA_ARCH_LIST") != "12.0":
        raise ValueError("offline build requires CUDA devices hidden and explicit SM120 architecture")
    fork = fork_identity(Path(__file__).resolve().parents[2])
    directory.mkdir(parents=True, exist_ok=True)
    # Reuse the pinned fork's source/flags specification. Its ordinary JIT
    # loader first requires a live device even when the build needs none.
    spec = fork_module("exllamav3.ext")._EXLLAMAV3_TORCH_OPS_EXTENSION
    path = Path(load(name=spec.name, sources=spec._resolve_sequence(spec.sources),
                     build_directory=str(directory), is_python_module=False,
                     extra_cflags=spec._resolved_extra_cflags(), extra_cuda_cflags=spec._resolved_extra_cuda_cflags(),
                     extra_include_paths=spec._resolved_extra_include_paths(), extra_ldflags=spec._resolved_extra_ldflags()))
    namespace = getattr(torch.ops, spec.namespace)
    if any(not hasattr(namespace, op) for op in spec.required_ops):
        raise ValueError("offline extension did not register every pinned EXL3 operation")
    atomic_json(directory / "extension.json", dict(library=path.name, sha256=sha256_file(path),
                architecture="12.0", torch=torch.__version__, cuda=torch.version.cuda, fork=fork["revision"]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    build(parser.parse_args().directory)
