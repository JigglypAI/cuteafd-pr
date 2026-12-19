"""The session-scoped isolation guards in conftest.py must themselves stay isolated."""
from __future__ import annotations

from pathlib import Path


def _scripts_conftest(request):
    target = Path(__file__).resolve().with_name("conftest.py")
    for plugin in request.config.pluginmanager.get_plugins():
        plugin_file = getattr(plugin, "__file__", None)
        if plugin_file and Path(plugin_file).resolve() == target:
            return plugin
    raise AssertionError(f"scripts/tests conftest plugin not loaded: {target}")


def test_cache_root_guard_runs_no_shell_startup_file(request, no_live_cache, tmp_path, monkeypatch):
    """The guard runs bash during session setup, before no_shell_startup_files can drop
    an inherited BASH_ENV/ENV (NGC images set both, and their startup code probes GPUs)."""
    marker = tmp_path / "startup-file-ran"
    startup = tmp_path / "startup.sh"
    startup.write_text(f"touch '{marker}'\n")
    monkeypatch.setenv("BASH_ENV", str(startup))
    monkeypatch.setenv("ENV", str(startup))
    _scripts_conftest(request)._assert_private_cache_root(no_live_cache)
    assert not marker.exists()
