"""Validate remote host worker_compat policy in the real peerswarm.toml."""
from __future__ import annotations

import copy
import tomllib
from pathlib import Path
from typing import Any

import pytest

REPO = Path(__file__).resolve().parents[2]
PEERSWARM_TOML = REPO / "peerswarm.toml"

VALID_WORKER_COMPAT = frozenset({"required", "legacy"})
EXPECTED_LEGACY_HOSTS = frozenset({"kakapo", "cassowary"})
EXPECTED_EXPLICIT_REQUIRED_HOSTS = frozenset({"maxq"})
EXPECTED_REMOTE_HOSTS = frozenset({
    "maxq",
    "kakapo",
    "cassowary",
    "ostrich",
    "dodo",
    "emu",
    "kiwi",
    "rhea",
    "moa",
})


def validate_worker_compat_policy(config: dict[str, Any]) -> dict[str, str | None]:
    """Validate [[remote_hosts]] worker_compat policy entries and return host -> raw value."""
    remote_hosts = config.get("remote_hosts")
    if not isinstance(remote_hosts, list) or not remote_hosts:
        raise ValueError("peerswarm.toml must define a non-empty [[remote_hosts]] list")

    by_host: dict[str, str | None] = {}
    for idx, entry in enumerate(remote_hosts):
        if not isinstance(entry, dict):
            raise ValueError(f"remote_hosts[{idx}] must be a table")
        host = entry.get("host")
        if type(host) is not str or not host.strip():
            raise ValueError(f"remote_hosts[{idx}] missing non-empty string host")
        if host in by_host:
            raise ValueError(f"duplicate [[remote_hosts]] entry for host {host!r}")

        if "worker_compat" in entry:
            raw = entry["worker_compat"]
            if type(raw) is not str:
                raise ValueError(
                    f"remote_hosts[{host!r}].worker_compat must be a string, got {type(raw).__name__}"
                )
            if raw not in VALID_WORKER_COMPAT:
                raise ValueError(
                    f"remote_hosts[{host!r}].worker_compat must be one of "
                    f"{sorted(VALID_WORKER_COMPAT)}, got {raw!r}"
                )
            by_host[host] = raw
        else:
            by_host[host] = None

    for host in sorted(EXPECTED_EXPLICIT_REQUIRED_HOSTS):
        if host not in by_host:
            raise ValueError(f"required host {host!r} missing from [[remote_hosts]]")
        if by_host[host] != "required":
            raise ValueError(
                f"host {host!r} must explicitly set worker_compat = 'required', got {by_host[host]!r}"
            )

    legacy_hosts = frozenset(h for h, mode in by_host.items() if mode == "legacy")
    missing_legacy = sorted(EXPECTED_LEGACY_HOSTS - legacy_hosts)
    extra_legacy = sorted(legacy_hosts - EXPECTED_LEGACY_HOSTS)
    if missing_legacy:
        raise ValueError(
            f"expected temporary legacy worker_compat exception(s) missing or changed: {missing_legacy}"
        )
    if extra_legacy:
        raise ValueError(
            f"unexpected host(s) using worker_compat = 'legacy' (only {sorted(EXPECTED_LEGACY_HOSTS)} allowed): "
            f"{extra_legacy}"
        )

    for host, mode in sorted(by_host.items()):
        if host not in EXPECTED_LEGACY_HOSTS and mode not in (None, "required"):
            raise ValueError(
                f"non-legacy host {host!r} must omit worker_compat or set 'required', got {mode!r}"
            )

    return by_host


def _load_real_config() -> dict[str, Any]:
    return tomllib.loads(PEERSWARM_TOML.read_text(encoding="utf-8"))


def test_real_peerswarm_toml_worker_compat_policy():
    config = _load_real_config()
    by_host = validate_worker_compat_policy(config)

    assert set(by_host) == EXPECTED_REMOTE_HOSTS
    assert "seed-a" not in by_host
    assert by_host["maxq"] == "required"
    assert by_host["kakapo"] == "legacy"
    assert by_host["cassowary"] == "legacy"
    for host, mode in by_host.items():
        if host not in EXPECTED_LEGACY_HOSTS and host not in EXPECTED_EXPLICIT_REQUIRED_HOSTS:
            assert mode in (None, "required"), f"unexpected worker_compat={mode!r} on {host}"


def _set_host_mode(config: dict[str, Any], host: str, mode: Any, *, remove: bool = False) -> dict[str, Any]:
    mutated = copy.deepcopy(config)
    for entry in mutated["remote_hosts"]:
        if entry["host"] == host:
            if remove:
                entry.pop("worker_compat", None)
            else:
                entry["worker_compat"] = mode
            return mutated
    raise AssertionError(f"host {host!r} not found in config")


def test_validator_rejects_missing_explicit_maxq_required():
    base = _load_real_config()
    without_maxq_mode = _set_host_mode(base, "maxq", None, remove=True)
    with pytest.raises(ValueError, match="maxq.*required"):
        validate_worker_compat_policy(without_maxq_mode)

    without_maxq_entry = copy.deepcopy(base)
    without_maxq_entry["remote_hosts"] = [e for e in without_maxq_entry["remote_hosts"] if e["host"] != "maxq"]
    with pytest.raises(ValueError, match="maxq.*missing"):
        validate_worker_compat_policy(without_maxq_entry)


@pytest.mark.parametrize("host", ["kakapo", "cassowary"])
@pytest.mark.parametrize("change", ["omit", "required"])
def test_validator_rejects_missing_or_changed_legacy_exception(host: str, change: str):
    base = _load_real_config()
    mutated = _set_host_mode(base, host, "required", remove=(change == "omit"))
    with pytest.raises(ValueError, match=f"legacy.*{host}"):
        validate_worker_compat_policy(mutated)


@pytest.mark.parametrize("host", ["rhea", "moa", "ostrich", "maxq"])
def test_validator_rejects_extra_legacy_host(host: str):
    base = _load_real_config()
    mutated = _set_host_mode(base, host, "legacy")
    with pytest.raises(ValueError, match=host):
        validate_worker_compat_policy(mutated)


@pytest.mark.parametrize(
    "bad_value",
    ["Legacy", "LEGACY", "Required", "REQUIRED", "requried", "legcy", "", "optional"],
)
def test_validator_rejects_invalid_or_case_mismatched_string(bad_value: str):
    base = _load_real_config()
    mutated = _set_host_mode(base, "maxq", bad_value)
    with pytest.raises(ValueError, match="worker_compat must be one of"):
        validate_worker_compat_policy(mutated)


@pytest.mark.parametrize("bad_value", [True, False, 1, 0, ["legacy"], {"mode": "legacy"}])
def test_validator_rejects_non_string_worker_compat(bad_value: Any):
    base = _load_real_config()
    mutated = _set_host_mode(base, "kakapo", bad_value)
    with pytest.raises(ValueError, match="worker_compat must be a string"):
        validate_worker_compat_policy(mutated)


def test_validator_rejects_duplicate_remote_host():
    base = _load_real_config()
    mutated = copy.deepcopy(base)
    mutated["remote_hosts"].append({"host": "maxq", "role": "dup", "worker_compat": "required"})
    with pytest.raises(ValueError, match="duplicate"):
        validate_worker_compat_policy(mutated)
