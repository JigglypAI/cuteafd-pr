"""Host identity and in-image measurements for placement. No compiler imports or CUDA calls."""
from __future__ import annotations

import argparse
import base64
import csv
import hashlib
import importlib.metadata
import importlib.util
import os
from pathlib import Path
import platform
import re
import subprocess
import sys
import sysconfig

from .identity import canonical, hexdigest, key, parse

ROOT = Path(__file__).resolve().parents[3]
TARGETS = [{"sm": 120, "sms": 170, "l2_bytes": 96 << 20}, {"sm": 120, "sms": 188, "l2_bytes": 128 << 20}]
DISTRIBUTIONS = ("torch", "triton", "nvidia-cutlass-dsl", "nvidia-cutlass-dsl-libs-base",
                 "nvidia-cutlass-dsl-libs-core", "nvidia-cutlass-dsl-libs-cu12", "nvidia-cutlass-dsl-libs-cu13",
                 "cuda-python", "cuda-bindings")
FLAGS = ("CC", "CXX", "CUDACXX", "CUDA_HOME", "CUDA_PATH", "CUDA_TOOLKIT_PATH", "CUTE_DSL_ARCH",
         "CUTLASS_DSL_VERSION", "NVCC_PREPEND_FLAGS", "NVCC_APPEND_FLAGS")


def environment(build_kind="development"):
    """Canonical semantic values, independent of the process invoking the lookup."""
    if build_kind not in ("development", "release"):
        raise ValueError("unknown placement build kind")
    return dict(CUTEAFD_BUILD_KIND=build_kind, PYTHONHASHSEED="0", PYTHONDONTWRITEBYTECODE="1",
                PATH="/usr/local/cuda/bin:/usr/local/bin:/usr/bin:/bin", LANG="C.UTF-8", LC_ALL="C.UTF-8",
                CUDA_VISIBLE_DEVICES="", CUDA_HOME="/usr/local/cuda", CUTLASS_DSL_VERSION="4.4.2",
                B12X_COMPILE_MEMORY_CACHE="0", B12X_COMPILE_DISK_CACHE="0", TRITON_DISABLE_LINE_INFO="1",
                CUTEAFD_EXPORT_HC_LAGGED="1", CUTEAFD_EXPORT_NARROW_AOT="1",
                HOME="<scratch>", TMPDIR="<scratch>", TRITON_CACHE_DIR="<scratch>/triton",
                CUTEAFD_EXPORT_CACHE="<scratch>/export", CUTEAFD_SOURCE_ROOT="<engine>",
                CUTEAFD_SPARKINFER_SOURCE_DIR="<fork>",
                CUTEAFD_SPARKINFER_LOCK_FILE="<engine>/third_party/sparkinfer.lock.json")


def _sha(data):
    return hashlib.sha256(data).hexdigest()


def _file(path):
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def source_identity(root, architecture="amd64"):
    root = Path(root)
    spec = importlib.util.spec_from_file_location("placement_dev_toolchain", ROOT / "scripts/build/dev-toolchain.py")
    dev = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(dev)
    if (root / "scripts/build/dev-toolchain.py").read_bytes() != Path(spec.origin).read_bytes():
        raise ValueError("different toolchain identity implementation")
    return dict(dev_toolchain=dev.identity(root), base=dev.BASE + dev.BASE_DIGESTS[architecture], arch=architecture,
                inputs_sha256={name: _file(root / name) for name in dev.INPUTS})


def _bytecode(path):
    return "__pycache__" in path.parts or path.suffix in (".pyc", ".pyo")


def python_inventory(sites, allowed):
    """Bind both upstream RECORD and the installed tree, including vendor modifications.

    An absent RECORD falls back to the entire site tree. Unhashed rows still
    get actual hashes. Exclude bytecode from execution and file measurements.
    Missing files and RECORD mismatches are pinned exceptions, never silent hits.
    """
    allowed = tuple(Path(p).resolve(strict=True) for p in allowed)
    files, distributions, exceptions = {}, [], []
    def observe(path):
        path = Path(os.path.normpath(path))
        if path in files:
            return files[path]
        resolved = path.resolve()
        if not any(resolved.is_relative_to(base) and path.is_relative_to(base) for base in allowed):
            raise ValueError(f"distribution path outside installation: {path}")
        if not path.exists():
            result = ["missing", None, None]
        elif path.is_file():
            result = [str(resolved), path.stat().st_size, _file(path)]
        else:
            raise ValueError(f"unsupported distribution entry: {path}")
        files[path] = result
        return result

    for site in sorted(set(map(Path, sites))):
        for path in sorted(site.rglob("*")):
            if not _bytecode(path) and (path.is_file() or path.is_symlink() and not path.is_dir()):
                observe(path)
        for dist in sorted([*site.glob("*.dist-info"), *site.glob("*.egg-info")]):
            record = dist / "RECORD"
            if not record.is_file():
                distributions.append([str(dist), None])
                exceptions.append([str(dist), "no-RECORD"])
                continue
            distributions.append([str(dist), observe(record)[2]])
            seen = set()
            with record.open(encoding="utf-8", newline="") as rows:
                for name, claimed, size in csv.reader(rows, strict=True):
                    if not name or Path(name).is_absolute() or name in seen:
                        raise ValueError(f"invalid RECORD path: {name}")
                    seen.add(name)
                    if _bytecode(Path(name)):
                        continue
                    _, length, digest = observe(site / name)
                    if not digest:
                        reason = "absent"
                    elif not claimed:
                        reason = "unhashed"
                    else:
                        actual = base64.urlsafe_b64encode(bytes.fromhex(digest)).decode().rstrip("=")
                        if not claimed.startswith("sha256="):
                            raise ValueError(f"unsupported RECORD digest for {name}")
                        if claimed == "sha256=" + actual and (not size or int(size) == length):
                            continue
                        reason = "modified"
                    exceptions.append([str(dist), name, reason])
    rows = [[str(p), *v] for p, v in sorted(files.items())]
    if not distributions or not rows:
        raise ValueError("empty Python distribution inventory")
    return dict(files=len(rows), distributions=len(distributions), installed_sha256=_sha(canonical(rows)),
                records_sha256=_sha(canonical(distributions)), exceptions_sha256=_sha(canonical(exceptions)),
                **{reason.replace("-", "_"): sum(row[-1] == reason for row in exceptions)
                   for reason in ("no-RECORD", "absent", "unhashed", "modified")})


def _version(path):
    return subprocess.check_output([str(path), "--version"], text=True, timeout=30,
                                   env={"LC_ALL": "C", "PATH": "/usr/bin:/bin"}).strip()


def compiler_release(binaries, manifest):
    """NGC images can omit version.json. Require independent compiler evidence either way."""
    versions = set()
    for name in ("ptxas", "nvdisasm", "nvcc"):
        match = re.search(r"release ([0-9]+\.[0-9]+), V([0-9]+\.[0-9]+)\.([0-9]+)\b",
                          binaries.get(name, {}).get("version", ""))
        if not match or match[1] != match[2]:
            raise ValueError(f"missing or inconsistent CUDA version for {name}")
        versions.add((match[1], match[3]))
    if len(versions) != 1:
        raise ValueError("inconsistent CUDA compiler versions")
    release, _ = versions.pop()
    if manifest is not None and manifest.exists():
        reported = parse(manifest.read_bytes()).get("cuda", {}).get("version")
        if not isinstance(reported, str) or not re.fullmatch(re.escape(release) + r"(?:\.[0-9]+)?", reported):
            raise ValueError("CUDA version.json disagrees with compiler evidence")
    return release


def measure(root, build_kind):
    """Run once in the admitted CPU compiler image before accepting any jobs."""
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "":
        raise ValueError("placement toolchain must be measured with CUDA disabled")
    arch = {"x86_64": "amd64", "aarch64": "arm64"}[platform.machine()]
    packages = subprocess.check_output(
        ["dpkg-query", "-W", "-f=${binary:Package}\t${Version}\n"], text=True,
        env={"LC_ALL": "C", "PATH": "/usr/bin:/bin"}).splitlines()
    if not any(p.startswith(("libxxhash0:", "libxxhash0\t")) for p in packages):
        raise ValueError("libxxhash0 is missing")
    sites = {Path(p).resolve() for p in sys.path if Path(p).name in ("dist-packages", "site-packages")}
    versions = {name: importlib.metadata.version(name) for name in DISTRIBUTIONS}
    cuda = Path("/usr/local/cuda")
    binaries = {}
    for name in ("ptxas", "nvdisasm", "nvcc"):
        path = cuda / "bin" / name
        binaries[name] = dict(version=_version(path), sha256=_file(path))
    cuda_version = compiler_release(binaries, cuda / "version.json")
    libraries = {p.resolve() for p in (cuda / "lib64").glob("libnvrtc*.so*") if p.is_file()}
    libraries.update(p.resolve() for site in sites for p in (site / "nvidia_cutlass_dsl").rglob("*.so*")
                     if p.is_file() and "stubs" not in p.parts)
    for required in ("libnvrtc.so", "libcute_dsl_runtime", "mlir"):
        if not any(required in str(path).lower() for path in libraries):
            raise ValueError(f"required compiler library missing: {required}")
    env = environment(build_kind)
    return dict(schema=1, source=source_identity(root, arch), targets=TARGETS, build_kind=build_kind,
                worker_environment=env, compiler_flags={k: env.get(k, "") for k in FLAGS},
                python_abi=sysconfig.get_config_var("SOABI"), python_version=platform.python_version(),
                dpkg_sha256=_sha(canonical(sorted(packages))), versions=versions,
                python=python_inventory(sites, [Path("/usr")]), binaries=binaries,
                cuda_version=cuda_version,
                libraries_sha256=_sha(canonical([[str(p), _file(p)] for p in sorted(libraries)])))


def host_identity(root, lock, build_kind):
    """Validate a source-bound lock without consulting a Docker daemon or ambient flags."""
    if not isinstance(lock, dict) or set(lock) != {"schema", "source", "targets", "build_kind", "worker_environment",
            "compiler_flags", "python_abi", "python_version", "dpkg_sha256", "versions", "python", "binaries",
            "cuda_version", "libraries_sha256"}:
        raise ValueError("unexpected toolchain lock schema")
    env = environment(build_kind)
    expected = dict(schema=1, source=source_identity(root), targets=TARGETS, build_kind=build_kind,
                    worker_environment=env, compiler_flags={k: env.get(k, "") for k in FLAGS})
    if canonical(expected) != canonical({k: lock[k] for k in expected}):
        raise ValueError("placement toolchain source, target or build kind drift")
    for field in ("dpkg_sha256", "libraries_sha256"):
        hexdigest(lock[field], 64)
    hashes = {"installed_sha256", "records_sha256", "exceptions_sha256"}
    counts = {"files", "distributions", "unhashed", "absent", "modified", "no_RECORD"}
    inventory = lock["python"]
    if (set(inventory) != hashes | counts or any(type(inventory[k]) is not int or inventory[k] < 0 for k in counts)
            or not inventory["files"] or not inventory["distributions"]):
        raise ValueError("incomplete Python file inventory")
    for field in hashes:
        hexdigest(inventory[field], 64)
    binaries = lock["binaries"]
    if set(binaries) != {"ptxas", "nvdisasm", "nvcc"} or compiler_release(binaries, None) != lock["cuda_version"]:
        raise ValueError("incomplete or inconsistent CUDA compiler inventory")
    for binary in binaries.values():
        if set(binary) != {"sha256", "version"}:
            raise ValueError("invalid CUDA compiler entry")
        hexdigest(binary["sha256"], 64)
    if set(lock["versions"]) != set(DISTRIBUTIONS) or not all(
            isinstance(s, str) and s for s in [lock["python_abi"], lock["python_version"], *lock["versions"].values()]):
        raise ValueError("incomplete package versions")
    return key("toolchain", lock)


def attest(root, lock, build_kind, image_id):
    if not re.fullmatch(r"sha256:[0-9a-f]{64}", image_id) or image_id != os.getenv("CUTEAFD_EXPORT_IMAGE_ID"):
        raise ValueError("missing immutable local image identity")
    identity = host_identity(root, lock, build_kind)
    if canonical(lock) != canonical(measure(root, build_kind)):
        raise ValueError("compiler image differs from placement toolchain lock")
    return {"toolchain_xxh128": identity, "image_id": image_id}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--build-kind", default="development", choices=("development", "release"))
    parser.add_argument("--verify", type=Path)
    parser.add_argument("--image-id")
    args = parser.parse_args()
    result = (attest(ROOT, parse(args.verify.read_bytes()), args.build_kind, args.image_id or "")
              if args.verify else measure(ROOT, args.build_kind))
    print(canonical(result).decode())
