"""Release images carry the Qwen4 MoE ProgramKit and the FITQ expert packages (#875)."""
import hashlib
import importlib.util
import json
from pathlib import Path
import subprocess
import sys

import pytest

ROOT = Path(__file__).resolve().parents[2]
SCOPE = ROOT / "scripts/build/release-scope.py"
MATRIX = ROOT / "scripts/bench/release-smoke-v7.json"
PREFIX = "CUTEAFD_RELEASE_"


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def release():
    return _load("release_scope_qwen4_moe", SCOPE)


@pytest.fixture(scope="module")
def packager():
    return _load("qwen4_moe_packager", ROOT / "scripts/build/package-qwen4moe-program-kit.py")


def _image(root, role, contract, programs=None):
    """A copied image inventory whose kit binds exactly the files beside it."""
    share, lib = root / "share", root / "lib"
    (share / "qwen4moe").mkdir(parents=True)
    lib.mkdir()
    (lib / "libcuteafd_native.so").write_bytes(b"native")
    if programs is None:
        programs = [f"{contract['routed_prefix']}{n}" for n in range(contract["routed"])]
        programs += contract["core"] if role == "coordinator" else []
    (share / "PROGRAMS.json").write_text(json.dumps(
        {"schema": 1, "programs": [{"name": name, "family": "qwen4moe"} for name in programs]}))
    digest = lambda path: hashlib.sha256(path.read_bytes()).hexdigest()

    def receipt(name):
        path = share / "qwen4moe" / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps({"receipt": name}))
        return {"receipt": name, "receipt_sha256": digest(path)}

    (share / "qwen4moe/kit.json").write_text(json.dumps({
        "schema": contract["schema"], "role": role, "sm": contract["sm"][role],
        "manifest_sha256": digest(share / "PROGRAMS.json"),
        "library_sha256": digest(lib / "libcuteafd_native.so"),
        "roles": {role: receipt(f"roles/{role}/role-receipt.json")},
        "core": receipt("core/core-receipt.json") if role == "coordinator" else None}))
    return root


def _entry(contract):
    return dict(name="qwen", family="qwen4_moe", programs=["qwen4moe"], experts=[], spark_experts=[],
                spark_layouts={}, spark_count=1, spark_tp=1, dual=False, audio=False, context_split=False,
                qwen4_moe_kit=contract)


def test_kit_contract_is_the_packagers_inventory(release, packager):
    contract = release.scopes_module(ROOT).qwen4_moe_kit_contract()
    assert contract["routed"] == len(packager.WIDENED_GEOMETRIES)
    assert set(contract["core"]) == packager.EXPECTED_CORE_SET
    assert contract["sm"] == {"coordinator": 120, "spark": 121} and contract["schema"] == packager.KIT_SCHEMA


def test_release_scope_adds_only_the_fitq_packages(release, tmp_path):
    payload = json.loads(MATRIX.read_text())
    added = [entry for entry in payload["export_only_entries"] if "-fitq-" in entry["name"]]
    assert len(added) == 6
    without = {**payload, "export_only_entries": [e for e in payload["export_only_entries"] if e not in added]}
    (tmp_path / "scripts/bench").mkdir(parents=True)
    matrix = tmp_path / "scripts/bench" / MATRIX.name
    matrix.write_text(json.dumps(without))
    (matrix.with_name("release-smoke-v6.json")).write_bytes(MATRIX.with_name("release-smoke-v6.json").read_bytes())
    before, _ = release.derive(ROOT, matrix, "all", {})
    after, _ = release.derive(ROOT, MATRIX, "all", {})
    changed = {key.removeprefix(PREFIX): (release.tokens(after[key]) - release.tokens(before[key]),
                                          release.tokens(before[key]) - release.tokens(after[key]))
               for key in after if after[key] != before[key]}
    assert changed == {
        "QWEN4_MOE_AOT": ({"ON"}, {"OFF"}),
        "EXPERT_FAMILIES": ({"glmf:exl3-k46-fitq", "qwen4moe:exl3-k23q3-fitq", "qwen4moe:exl3-k46-fitq"}, set()),
        "GENERIC_SPARK_COUNTS": ({"glmf:fitq=2", "glmf:fitq=4", "glmf:fitq=8", "qwen4moe=1",
                                  "qwen4moe:fitq=1", "qwen4moe:fitq=2", "qwen4moe:fitq=4"}, set()),
    }
    wanted = {entry["name"]: entry for entry in release.requirements(ROOT, MATRIX, "all")}
    old = release.requirements(ROOT, matrix, "all")
    assert [entry for entry in old if wanted.get(entry["name"]) != entry] == []
    assert set(wanted) - {entry["name"] for entry in old} == {entry["name"] for entry in added}
    for pair in ("k23q3", "k46"):
        package = f"qwen4moe:exl3-{pair}-fitq"
        spark, dual = (wanted[f"qwen4-moe-{pair}-fitq-export-{layout}"] for layout in ("1rtx-1spark", "2rtx"))
        assert spark["experts"] == spark["spark_experts"] == dual["experts"] == [package] and dual["dual"]
        assert spark["spark_layouts"] == {package: ["tp1-rank0"]}
    assert wanted["glmf-fitq-k4-export-min"]["spark_layouts"] == {"glmf:exl3-k46-fitq": ["tp2-rank0", "tp2-rank1"]}


def test_publication_requirements_derive_the_kit_contract_from_the_revision(release):
    head = subprocess.check_output(["git", "-C", str(ROOT), "rev-parse", "HEAD"], text=True).strip()
    wanted = {entry["name"]: entry for entry in release.revision_requirements(ROOT, head)}
    assert wanted["qwen4-moe-k46-fitq-export-2rtx"]["qwen4_moe_kit"] == \
        release.scopes_module(ROOT).qwen4_moe_kit_contract()


@pytest.mark.parametrize("role", ["coordinator", "expert"])
def test_image_kit_check(release, tmp_path, role):
    contract = release.scopes_module(ROOT).qwen4_moe_kit_contract()
    kit_role = "spark" if role == "expert" else role
    check = lambda root: release.check_inventory(root, role, [_entry(contract)], symbols=set())
    check(_image(tmp_path / "good", kit_role, contract))

    # The Spark leg runs this file over stdin, with no checkout beside it.
    done = subprocess.run([sys.executable, "-I", "-", "check-files", "--role", role, "--root", str(tmp_path / "good"),
                           "--requirements", json.dumps([_entry(contract)])],
                          input=SCOPE.read_text().replace("symbols = native_symbols(root)", "symbols = set()"),
                          cwd=tmp_path, text=True, capture_output=True)
    assert done.returncode == 0, done.stderr

    # An image of a build without the switch holds an empty directory.
    empty = _image(tmp_path / "empty", kit_role, contract)
    subprocess.run(["rm", "-r", str(empty / "share/qwen4moe")], check=True)
    (empty / "share/qwen4moe").mkdir()
    with pytest.raises(ValueError, match="invalid kit.json"):
        check(empty)

    other = _image(tmp_path / "library", kit_role, contract)
    (other / "lib/libcuteafd_native.so").write_bytes(b"other")
    with pytest.raises(ValueError, match="another native library"):
        check(other)
    other = _image(tmp_path / "manifest", kit_role, contract)
    (other / "share/PROGRAMS.json").write_text((other / "share/PROGRAMS.json").read_text() + "\n")
    with pytest.raises(ValueError, match="another PROGRAMS.json"):
        check(other)
    other = _image(tmp_path / "receipt", kit_role, contract)
    (other / f"share/qwen4moe/roles/{kit_role}/role-receipt.json").write_text("{}")
    with pytest.raises(ValueError, match="receipt mismatch"):
        check(other)
    routed = [f"{contract['routed_prefix']}{n}" for n in range(contract["routed"])]
    with pytest.raises(ValueError, match="routed Qwen4 MoE programs"):
        check(_image(tmp_path / "routed", kit_role, contract, routed[1:] + contract["core"]))
    if role == "coordinator":
        with pytest.raises(ValueError, match="missing Qwen4 MoE core programs"):
            check(_image(tmp_path / "core", kit_role, contract, routed + contract["core"][1:]))


def test_image_without_qwen4_moe_needs_no_kit(release, tmp_path):
    contract = release.scopes_module(ROOT).qwen4_moe_kit_contract()
    root = _image(tmp_path / "off", "spark", contract, [])
    subprocess.run(["rm", "-r", str(root / "share/qwen4moe")], check=True)
    (root / "share/qwen4moe").mkdir()
    release.check_inventory(root, "expert", [{**_entry(contract), "family": "qwen4", "programs": []}], symbols=set())


@pytest.mark.parametrize("switch", [None, "OFF", "ON"])
@pytest.mark.parametrize("role", ["coordinator", "expert"])
def test_release_build_always_leaves_the_directory_the_image_copies(tmp_path, switch, role):
    script = (ROOT / "scripts/build/build-release-artifacts.sh").read_text()
    start = script.index('rm -rf "${output_dir:?}/qwen4moe"')
    block = script[start:script.index("\nfi\n", start) + 4]
    output = tmp_path / "output"
    (output / "qwen4moe").mkdir(parents=True)
    (output / "qwen4moe/stale").touch()
    # Stands for the packager: `package` writes the kit, `verify` reads it back.
    fake = ('python3() { while (($#)); do case $1 in --role) r=$2 ;; --output) mkdir "$2"; echo "$r" >"$2/kit.json" ;;'
            ' --kit) test -f "$2/kit.json" ;; esac; shift; done; }\n')
    environ = {"PATH": "/usr/bin:/bin", **({} if switch is None else {"CUTEAFD_RELEASE_QWEN4_MOE_AOT": switch})}
    subprocess.run(["bash", "-euo", "pipefail", "-c", fake + block], check=True, env={
        **environ, "role": role, "output_dir": str(output), "build_root": str(tmp_path / "build")})
    files = [path.name for path in (output / "qwen4moe").iterdir()]
    assert files == (["kit.json"] if switch == "ON" else [])
    if switch == "ON":
        assert (output / "qwen4moe/kit.json").read_text().strip() == ("spark" if role == "expert" else role)
    copies = [line.split()[1:] for line in (ROOT / "docker/Dockerfile.release").read_text().splitlines()
              if line.startswith("COPY .cuteafd-release-image/qwen4moe")]
    assert copies == [[".cuteafd-release-image/qwen4moe/", "/opt/cuteafd/share/qwen4moe/"]]
