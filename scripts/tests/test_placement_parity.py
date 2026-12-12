"""Verify the placement parity gate never proceeds on partial producer evidence."""
import importlib.machinery
import importlib.util
from pathlib import Path
import subprocess

import pytest


ROOT = Path(__file__).resolve().parents[2]
LOADER = importlib.machinery.SourceFileLoader("placement_parity", str(ROOT / "scripts/dev/placement-parity"))
SPEC = importlib.util.spec_from_loader("placement_parity", LOADER)
gate = importlib.util.module_from_spec(SPEC)
LOADER.exec_module(gate)


FIRST, SECOND = [f'Reader pins {{"batch":{n}}}' for n in gate.parity.archive_batches()]


@pytest.mark.parametrize("output, error", [
    ("2 skipped", "missing"),
    (FIRST, "missing"),
    (SECOND, "missing"),
    ("\n".join([FIRST, SECOND, FIRST]), "duplicate"),
    (FIRST + '\nReader pins {"batch":1,"batch":2}', "duplicate"),
    ('Reader pins {"batch":-1}', "unexpected"),
    ('Reader pins {', "Expecting"),
])
def test_missing_duplicate_or_invalid_pins_stop_before_cargo(monkeypatch, tmp_path, output, error):

    def run(command, env):
        assert command[0] != "cargo"
        assert not any(f"CUTEAFD_GROUP_TEST_B{n}" in env for n in gate.parity.archive_batches())
        return output

    monkeypatch.setattr(gate, "run", run)
    with pytest.raises(ValueError, match=error):
        gate.verify(dict(TMPDIR=str(tmp_path), **{f"CUTEAFD_GROUP_TEST_B{n}": "stale" for n in gate.parity.archive_batches()}))


def test_producer_failure_rejects_even_complete_output(monkeypatch):
    pins = FIRST + "\n" + SECOND
    monkeypatch.setattr(subprocess, "run", lambda *a, **kw: subprocess.CompletedProcess(a, 1, pins))
    with pytest.raises(subprocess.CalledProcessError):
        gate.run(["pytest"], {})


@pytest.mark.parametrize("skip", [False, True])
def test_skips_and_empty_rust_filter_are_not_a_pass(monkeypatch, tmp_path, skip):

    def run(command, env):
        if command[0] == "cargo":
            assert not skip
            for n in gate.parity.archive_batches():
                assert env[f"CUTEAFD_GROUP_TEST_B{n}"] == f'{{"batch":{n}}}'
            assert env["CUTEAFD_GROUP_TEST_CHECKOUT"] == str(ROOT)
            return "test result: ok. 0 passed"
        xml = Path(command[command.index("--junitxml") + 1])
        status = "<skipped/>" if skip else ""
        cases = "".join(f'<testcase name="{name}">{status}</testcase>' for name in gate.ARCHIVE_TESTS)
        xml.write_text(f"<testsuite>{cases}</testsuite>")
        return SECOND + "\n" + FIRST

    monkeypatch.setattr(gate, "run", run)
    with pytest.raises(ValueError, match="both placement archive tests" if skip else "missing successful test"):
        gate.verify(dict(TMPDIR=str(tmp_path)))


def test_archive_refresh_is_required_on_revision_or_tree_change():
    spec = gate.parity.archive_spec()
    lock = {key: spec[key] for key in ("revision", "source_tree_sha256")}
    gate.check_archive_pin(spec, lock)
    for key, digest in lock.items():
        changed = {**lock, key: "0" * len(digest)}
        with pytest.raises(ValueError, match=f"archives predate pin {changed['revision']}.*Refresh"):
            gate.check_archive_pin(spec, changed)
    with pytest.raises(ValueError, match="invalid placement archive pair"):
        gate.check_archive_pin(dict(spec, batches=spec["batches"][::-1]), lock)


@pytest.mark.parametrize("path", gate.SUCCESSOR)
def test_successor_requires_all_reviewed_inputs(monkeypatch, path):
    files = {name: gate.sources.File("100644", (ROOT / name).read_bytes()) for name in gate.SUCCESSOR}
    # Exercise each digest independently, including when running on the archive pin.
    monkeypatch.setattr(gate, "SUCCESSOR", {key: value.sha256 for key, value in files.items()})
    gate.check_successor(gate.sources.Tree(files))
    files[path] = gate.sources.File("100644", files[path].data + b"\n")
    with pytest.raises(ValueError, match="unreviewed staging successor input " + path):
        gate.check_successor(gate.sources.Tree(files))


def test_cutover_never_accepts_historical_staging(monkeypatch):
    archive = gate.parity.archive_spec()
    active = gate.parse((ROOT / gate.sources.LOCK).read_bytes())
    if archive["revision"] == active["revision"]:
        monkeypatch.setattr(gate.parity, "archive_spec", lambda: {**archive, "revision": "0" * 40})
    monkeypatch.setattr(gate.parity, "coordinator", lambda: True)
    monkeypatch.setattr(gate.parity, "require", lambda *args: "staging receipt")
    monkeypatch.setattr(subprocess, "check_output", lambda *args, **kwargs: "HEAD")
    monkeypatch.setattr(gate.sys, "argv", ["placement-parity", "--check-staging"])
    gate.main()
    monkeypatch.setattr(gate.sys, "argv", ["placement-parity", "--check"])
    with pytest.raises(ValueError, match="archives predate pin"):
        gate.main()
