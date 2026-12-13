"""Offline collector packages with actual checkout sources and isolated local Git history."""
import importlib.util
import io
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tarfile

import pytest

from scripts.lib.placement_groups import preflight as gate

ROOT = Path(__file__).resolve().parents[2]
SPEC = importlib.util.spec_from_file_location("rollout", ROOT / "scripts/build/placement-collector-rollout.py")
rollout = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(rollout)


@pytest.fixture
def fleet(tmp_path, monkeypatch):
    repo = tmp_path / "checkout"
    observed = tmp_path / "observations"
    observed.mkdir()
    repo.mkdir()
    monkeypatch.setattr(rollout, "ROOT", repo)
    monkeypatch.setattr(gate, "required_hosts", lambda: {"raptor", "moa"})

    def git(*args):
        subprocess.run(["git", "-c", "user.name=test", "-c", "user.email=test@example.org",
                        "-c", "commit.gpgsign=false", *args], cwd=repo, check=True, capture_output=True)

    def capture(host):
        monkeypatch.setattr(rollout.socket, "gethostname", lambda: host + ".example.org")
        row = rollout.inventory(repo)
        (observed / (host + ".inventory")).write_text(json.dumps(row))
        return row["head"]

    git("init")
    for name in [*rollout.FILES, rollout.CONFIG]:
        (repo / name).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(ROOT / name, repo / name)
    with (repo / rollout.COLLECTOR).open("a") as stream:
        stream.write("\n# prior collector\n")
    git("add", ".")
    git("commit", "-m", "Prior collector")
    capture("moa")
    shutil.copy(ROOT / rollout.COLLECTOR, repo / rollout.COLLECTOR)
    git("commit", "-am", "Refresh collector")
    with (repo / rollout.CONFIG).open("a") as stream:
        stream.write("\n# local settings\n")
    target = capture("raptor")
    return repo, target, observed


def test_reproducible_minimal_delta_preserves_local_settings(fleet):
    raw, plan = rollout.package(*fleet)
    assert rollout.package(*fleet)[0] == raw
    assert not plan["seed_ready"]
    assert plan["hosts"]["raptor"]["update"] == []
    assert plan["hosts"]["moa"]["update"] == [rollout.COLLECTOR]
    assert plan["hosts"]["raptor"]["preserve_config_sha256"] == gate.file_sha(fleet[0] / rollout.CONFIG)
    with tarfile.open(fileobj=io.BytesIO(raw)) as archive:
        name = "files/" + rollout.COLLECTOR
        assert archive.getnames() == ["ROLLOUT.json", name]
        assert archive.extractfile(name).read() == (ROOT / rollout.COLLECTOR).read_bytes()
        assert json.load(archive.extractfile("ROLLOUT.json")) == plan


@pytest.mark.parametrize("failure", ["head", "host", "drift", "missing", "extra", "target"])
def test_unverified_inputs_never_produce_delta(fleet, failure):
    repo, target, directory = fleet
    path = directory / "moa.inventory"
    row = json.loads(path.read_bytes())
    if failure == "head":
        row["head"] = "HEAD"
    elif failure == "host":
        row["host"] = "raptor"
    elif failure == "drift":
        row["files"][rollout.COLLECTOR] = gate.file_sha(ROOT / rollout.COLLECTOR)
    elif failure == "extra":
        path = directory / "unknown.inventory"
    elif failure == "target":
        target = row["head"]
    path.write_text(json.dumps(row))
    if failure == "missing":
        path.unlink()
    with pytest.raises(ValueError):
        rollout.package(repo, target, directory)


def test_verify_rejects_trailing_payload_and_pack_refuses_overwrite(fleet, monkeypatch, tmp_path, capsys):
    _, target, directory = fleet
    archive = tmp_path / "bundle.tar"

    def invoke(action):
        monkeypatch.setattr(sys, "argv", ["collector", action, "--target", target,
                                         "--inventories", str(directory), str(archive)])
        rollout.main()

    invoke("pack")
    invoke("verify")
    assert len(set(capsys.readouterr().out.splitlines())) == 1
    with archive.open("ab") as stream:
        stream.write(b"unexpected payload")
    for action in ("pack", "verify"):
        with pytest.raises(SystemExit) as error:
            invoke(action)
        assert error.value.code == 2
        assert archive.read_bytes().endswith(b"unexpected payload")


def test_streamed_inventory_works_without_importing_the_host_collector(fleet, tmp_path):
    repo, _, _ = fleet
    collector = repo / rollout.COLLECTOR
    collector.write_text('raise AssertionError("old collector executed")')
    result = subprocess.run(
        [sys.executable, "-IB", "-", "inventory", "--checkout", repo],
        input=Path(rollout.__file__).read_bytes(), cwd=tmp_path, capture_output=True, check=True)
    observed = json.loads(result.stdout)
    assert observed["files"][rollout.COLLECTOR] == gate.file_sha(collector)
    assert observed["files"][gate.PARITY_MANIFEST] == gate.file_sha(repo / gate.PARITY_MANIFEST)
