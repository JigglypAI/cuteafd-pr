"""CLI unit tests for scripts/lib/wip_aot_scopes.py."""
from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "scripts/lib/wip_aot_scopes.py"


def _run_cli(*args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, str(SCRIPT), *args],
        capture_output=True,
        text=True,
        check=False,
    )


def test_cli_accepts_nemochonk_and_fails_closed_on_missing_manifest(tmp_path: Path) -> None:
    missing = tmp_path / "missing-PROGRAMS.json"
    result = _run_cli("--family", "nemochonk", "--check-programs", str(missing))
    assert result.returncode == 2
    assert "invalid choice" not in result.stderr
    assert "WIP AOT: cannot seal coordinator slot for nemochonk:" in result.stderr
    assert "CUTEAFD_WIP_NEMOCHONK_AOT=ON" in result.stderr


def test_cli_accepts_nemochonk_spark_role_and_fails_closed_on_empty_manifest(tmp_path: Path) -> None:
    empty_manifest = tmp_path / "PROGRAMS.json"
    empty_manifest.write_text(json.dumps({"programs": []}))
    result = _run_cli(
        "--family",
        "nemochonk",
        "--role",
        "spark",
        "--check-programs",
        str(empty_manifest),
    )
    assert result.returncode == 2
    assert "invalid choice" not in result.stderr
    assert "WIP AOT: cannot seal Spark expert slot for nemochonk:" in result.stderr


def test_cli_accepts_nemochonk_with_nonempty_manifest(tmp_path: Path) -> None:
    manifest = tmp_path / "PROGRAMS.json"
    manifest.write_text(json.dumps({"programs": [{"name": "nemochonk_stub"}]}))
    result = _run_cli("--family", "nemochonk", "--check-programs", str(manifest))
    assert result.returncode == 0, result.stderr
