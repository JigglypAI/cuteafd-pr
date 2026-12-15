"""submodule-init-local: local mirror store, URL restore, and the opt-out fallback.

Every fixture is local: the "upstream" of each submodule is a bare repo under the
test's temporary directory, so nothing here touches the network.
"""
from dataclasses import dataclass
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "lib"))  # also when run without pytest's conftest
from hermetic_env import minimal_env  # noqa: E402  #846: children never get the job's environment

SCRIPT = Path(__file__).resolve().parents[1] / "dev/submodule-init-local"
IDENTITY = {
    "GIT_AUTHOR_NAME": "script tests",
    "GIT_AUTHOR_EMAIL": "tests@example.invalid",
    "GIT_COMMITTER_NAME": "script tests",
    "GIT_COMMITTER_EMAIL": "tests@example.invalid",
}
# Git's own defaults must not decide whether a submodule clone is allowed, or the
# fallback would pass with the script's conditional file-transport flag removed.
HERMETIC = {
    "GIT_CONFIG_GLOBAL": os.devnull,
    "GIT_CONFIG_SYSTEM": os.devnull,
    # Reject non-file transports even if a regression selects an unexpected URL.
    # Keep file's default 'user' policy so nested clones still need the script's
    # explicit protocol.file.allow=always flag.
    "GIT_CONFIG_COUNT": "2",
    "GIT_CONFIG_KEY_0": "protocol.allow",
    "GIT_CONFIG_VALUE_0": "never",
    "GIT_CONFIG_KEY_1": "protocol.file.allow",
    "GIT_CONFIG_VALUE_1": "user",
}
FILE_ALLOWED = ("-c", "protocol.file.allow=always")


def git(cwd, *args, env=None, check=True):
    result = subprocess.run(
        ["git", *args], cwd=cwd, text=True, capture_output=True,
        env={**minimal_env(), **IDENTITY, **HERMETIC, **(env or {})})
    if check and result.returncode:
        raise AssertionError(f"git {' '.join(args)}: {result.stderr}")
    return result


def run_script(mirrors, worktree, env=None):
    env = {**minimal_env(), **HERMETIC, "CUTEAFD_GIT_MIRRORS": str(mirrors), **(env or {})}
    return subprocess.run(
        [str(SCRIPT), str(worktree)], text=True, capture_output=True, env=env)


def git_call_log(root):
    """(env, log): a PATH whose git records every call to log before running."""
    shim = root / "shim"
    shim.mkdir()
    log = root / "git-calls.log"
    (shim / "git").write_text(
        f'#!/bin/sh\nprintf "%s\\n" "$*" >> {log}\nexec {shutil.which("git")} "$@"\n')
    (shim / "git").chmod(0o755)
    return {"PATH": f"{shim}{os.pathsep}{os.environ['PATH']}"}, log


def url_writes(log):
    """Calls that set a submodule.*.url in a repository's config."""
    return [line for line in log.read_text().splitlines()
            if " config submodule." in f" {line}" and ".url " in line]


@dataclass
class Fixture:
    """super --modules/sub--> middle --inner--> inner, with local bare upstreams."""

    root: Path
    super_repo: Path
    mirrors: Path
    middle_url: str
    inner_url: str
    middle_pin: str
    inner_pin: str
    stale_url: str  # middle's history up to its first commit, without the pin


def seed_bare(root, name, filename):
    """A bare repo whose master holds one commit; returns that commit."""
    repo = root / name
    git(root, "init", "-q", "--bare", "-b", "master", str(repo))
    work = root / f"{name}.work"
    git(root, "clone", "-q", str(repo), str(work))
    (work / filename).write_text(f"{name}\n")
    git(work, "add", filename)
    git(work, "commit", "-qm", f"add {filename}")
    git(work, "push", "-q", "origin", "master")
    return git(work, "rev-parse", "HEAD").stdout.strip()


class SubmoduleInitLocalTest(unittest.TestCase):
    def fixture(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        inner_url = root / "up-inner.git"
        inner_pin = seed_bare(root, inner_url.name, "inner.txt")

        middle_work = root / "middle-work"
        git(root, "init", "-q", "-b", "master", str(middle_work))
        (middle_work / "middle.txt").write_text("middle\n")
        git(middle_work, "add", "middle.txt")
        git(middle_work, "commit", "-qm", "base")
        git(middle_work, *FILE_ALLOWED, "submodule", "add", "-q", str(inner_url), "inner")
        git(middle_work, "commit", "-qm", "add inner")
        middle_url = root / "middle.git"
        git(root, "init", "-q", "--bare", "-b", "master", str(middle_url))
        git(middle_work, "push", "-q", str(middle_url), "master")
        middle_pin = git(middle_work, "rev-parse", "HEAD").stdout.strip()
        stale_url = root / "stale.git"
        git(root, "init", "-q", "--bare", "-b", "master", str(stale_url))
        git(middle_work, "push", "-q", str(stale_url), "HEAD~1:refs/heads/master")

        super_repo = root / "super"
        git(root, "init", "-q", "-b", "master", str(super_repo))
        git(super_repo, *FILE_ALLOWED, "submodule", "add", "-q",
            str(middle_url), "modules/sub")
        git(super_repo, "commit", "-qm", "add submodule")
        return Fixture(root, super_repo, root / "mirrors", str(middle_url), str(inner_url),
                       middle_pin, inner_pin, str(stale_url))

    def test_mirror_store_restores_pins_and_upstream_urls(self):
        fixture = self.fixture()
        sub = fixture.super_repo / "modules/sub"

        result = run_script(fixture.mirrors, fixture.super_repo)
        self.assertEqual(result.returncode, 0, result.stderr)

        self.assertEqual(git(sub, "rev-parse", "HEAD").stdout.strip(), fixture.middle_pin)
        self.assertEqual(git(sub / "inner", "rev-parse", "HEAD").stdout.strip(),
                         fixture.inner_pin)
        # Slashes in a submodule path become '-' in the mirror name, and a nested
        # submodule gets a mirror of its own.
        self.assertTrue((fixture.mirrors / "modules-sub.git").is_dir())
        self.assertTrue((fixture.mirrors / "modules-sub-inner.git").is_dir())
        # The recorded URL is untouched (`submodule add` wrote the upstream), a
        # nested one is never recorded, and each submodule's remote is the upstream.
        self.assertEqual(git(fixture.super_repo, "config",
                             "submodule.modules/sub.url").stdout.strip(), fixture.middle_url)
        self.assertEqual(git(sub, "config", "submodule.inner.url", check=False).stdout, "")
        self.assertEqual(git(sub, "remote", "get-url", "origin").stdout.strip(),
                         fixture.middle_url)
        self.assertEqual(git(sub / "inner", "remote", "get-url", "origin").stdout.strip(),
                         fixture.inner_url)
        self.assertIn("at pins", result.stdout)

    def test_no_submodule_url_is_written_to_any_config(self):
        """Worktrees share one .git/config, so every URL goes on the command line.

        A recorded URL, even briefly, is read by a concurrent checkout in another
        worktree as the submodule's upstream (#659 job 12795, review #2480).
        """
        for mirrors in ("store", "off"):
            with self.subTest(mirrors=mirrors):
                fixture = self.fixture()
                env, log = git_call_log(fixture.root)
                store = fixture.mirrors if mirrors == "store" else "off"
                result = run_script(store, fixture.super_repo, env)
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertEqual(url_writes(log), [])
                self.assertEqual(
                    git(fixture.super_repo / "modules/sub/inner", "rev-parse",
                        "HEAD").stdout.strip(), fixture.inner_pin)

    def test_worktrees_pinning_different_urls_each_use_their_own(self):
        """A second worktree whose .gitmodules names another upstream for the same
        submodule clones from that upstream, leaves the shared recorded URL alone,
        and the first worktree still clones from its own (review #2480)."""
        for mirrors in ("store", "off"):
            with self.subTest(mirrors=mirrors):
                fixture = self.fixture()
                store = fixture.mirrors if mirrors == "store" else "off"
                other_url = str(fixture.root / "middle-other.git")
                git(fixture.root, "clone", "-q", "--bare", fixture.middle_url, other_url)
                other = fixture.root / "other"
                git(fixture.super_repo, "worktree", "add", "-q", "-b", "other", str(other))
                git(other, "config", "-f", ".gitmodules", "submodule.modules/sub.url", other_url)
                git(other, "commit", "-qam", "move the submodule upstream")
                git(fixture.super_repo, "submodule", "deinit", "-f", "modules/sub")
                shutil.rmtree(fixture.super_repo / ".git/modules/modules/sub")
                # Shared config records the first worktree's upstream, as an older
                # init of the main checkout leaves it (deinit dropped the record).
                shared = ("config", "submodule.modules/sub.url")
                git(fixture.super_repo, *shared, fixture.middle_url)

                # The other worktree must not reach the first worktree's upstream.
                Path(fixture.middle_url).rename(fixture.middle_url + ".away")
                result = run_script(store, other)
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertEqual(git(other / "modules/sub", "rev-parse", "HEAD").stdout.strip(),
                                 fixture.middle_pin)
                self.assertEqual(git(other / "modules/sub", "remote", "get-url",
                                     "origin").stdout.strip(), other_url)
                self.assertEqual(git(fixture.super_repo, *shared).stdout.strip(),
                                 fixture.middle_url)

                # And the first worktree must not reach the other's.
                Path(fixture.middle_url + ".away").rename(fixture.middle_url)
                Path(other_url).rename(other_url + ".away")
                if mirrors == "store":
                    shutil.rmtree(fixture.mirrors)
                result = run_script(store, fixture.super_repo)
                self.assertEqual(result.returncode, 0, result.stderr)
                sub = fixture.super_repo / "modules/sub"
                self.assertEqual(git(sub, "rev-parse", "HEAD").stdout.strip(),
                                 fixture.middle_pin)
                self.assertEqual(git(sub, "remote", "get-url", "origin").stdout.strip(),
                                 fixture.middle_url)
                self.assertEqual(git(fixture.super_repo, *shared).stdout.strip(),
                                 fixture.middle_url)

    def test_relative_urls_resolve_like_git_submodule_init(self):
        """resolve_url in both scripts records what `git submodule init` records."""
        cases = [
            ("https://example.com/org/super.git", "../lib.git"),
            ("https://example.com/org/super.git/", "../lib.git"),
            ("https://example.com/org/super.git", "./lib"),
            ("https://example.com/org/super.git", "../../other/lib.git/"),
            ("git@example.com:org/super.git", "../lib.git"),
            ("example.com:super.git", "../lib.git"),
            ("/srv/git/super.git", "../lib.git"),
            ("../up/super.git", "../lib.git"),
            ("up/super.git", "../lib.git"),
            (None, "../lib.git"),
            ("https://example.com/org/super.git", "https://example.com/abs/lib.git"),
        ]
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        for script in (SCRIPT, SCRIPT.parents[1] / "build/wip-source-checkout.sh"):
            text = script.read_text()
            function = text[text.index("resolve_url() {"):]
            function = function[:function.index("\n}\n") + 3]
            for index, (remote, url) in enumerate(cases):
                with self.subTest(script=script.name, remote=remote, url=url):
                    repo = root / f"{script.name}-{index}"
                    git(root, "init", "-q", "-b", "master", str(repo))
                    git(repo, "commit", "-q", "--allow-empty", "-m", "base")
                    head = git(repo, "rev-parse", "HEAD").stdout.strip()
                    if remote is not None:
                        git(repo, "remote", "add", "origin", remote)
                    git(repo, "config", "-f", ".gitmodules", "submodule.lib.path", "lib")
                    git(repo, "config", "-f", ".gitmodules", "submodule.lib.url", url)
                    git(repo, "update-index", "--add", "--cacheinfo", f"160000,{head},lib")
                    git(repo, "submodule", "init", "-q", "lib")
                    expected = git(repo, "config", "submodule.lib.url").stdout.strip()
                    if not expected.startswith("/") and ":" not in expected:
                        # Git keeps a relative remote's result relative to the
                        # superproject; resolve_url spells out the same place.
                        expected = os.path.normpath(repo / expected)
                    result = subprocess.run(
                        ["bash", "-c", function + 'resolve_url "$1" "$2"', "resolve",
                         str(repo), url], cwd=root, text=True, capture_output=True,
                        env={**minimal_env(), **HERMETIC})
                    self.assertEqual(result.returncode, 0, result.stderr)
                    self.assertEqual(result.stdout.strip(), expected)

    def test_relative_submodule_url_clones_from_the_resolved_upstream(self):
        """A ../ URL in .gitmodules names a sibling of the superproject's remote."""
        for mirrors in ("store", "off"):
            with self.subTest(mirrors=mirrors):
                fixture = self.fixture()
                store = fixture.mirrors if mirrors == "store" else "off"
                # The superproject's remote sits beside middle.git, so ../middle.git
                # names it; the raw relative path from the caller's cwd does not.
                git(fixture.super_repo, "remote", "add", "origin",
                    str(fixture.root / "super-remote.git"))
                git(fixture.super_repo, "config", "-f", ".gitmodules",
                    "submodule.modules/sub.url", "../middle.git")
                git(fixture.super_repo, "commit", "-qam", "relative submodule URL")
                git(fixture.super_repo, "submodule", "deinit", "-f", "modules/sub")
                shutil.rmtree(fixture.super_repo / ".git/modules/modules/sub")
                elsewhere = fixture.root / "elsewhere"
                elsewhere.mkdir()

                env = {**minimal_env(), **HERMETIC, "CUTEAFD_GIT_MIRRORS": str(store)}
                result = subprocess.run([str(SCRIPT), str(fixture.super_repo)], cwd=elsewhere,
                                        text=True, capture_output=True, env=env)
                self.assertEqual(result.returncode, 0, result.stderr)
                sub = fixture.super_repo / "modules/sub"
                self.assertEqual(git(sub, "rev-parse", "HEAD").stdout.strip(),
                                 fixture.middle_pin)
                self.assertEqual(git(sub, "remote", "get-url", "origin").stdout.strip(),
                                 fixture.middle_url)
                self.assertEqual(git(sub / "inner", "rev-parse", "HEAD").stdout.strip(),
                                 fixture.inner_pin)

    def test_fallback_fetches_a_new_pin_from_the_upstream_not_a_stale_origin(self):
        """`submodule update` fetches a checked-out submodule's missing pin from its
        own origin; -c submodule.<name>.url does not reach that fetch."""
        fixture = self.fixture()
        self.assertEqual(run_script("off", fixture.super_repo).returncode, 0)
        sub = fixture.super_repo / "modules/sub"
        middle_work = fixture.root / "middle-work"
        (middle_work / "middle.txt").write_text("middle v2\n")
        git(middle_work, "commit", "-qam", "v2")
        git(middle_work, "push", "-q", fixture.middle_url, "master")
        new_pin = git(middle_work, "rev-parse", "HEAD").stdout.strip()
        git(fixture.super_repo, "update-index", "--cacheinfo", f"160000,{new_pin},modules/sub")
        git(fixture.super_repo, "commit", "-qm", "bump the submodule")
        # Left behind by an older run: origin names a mirror that is gone.
        git(sub, "remote", "set-url", "origin", str(fixture.root / "gone-mirror.git"))

        result = run_script("off", fixture.super_repo)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(git(sub, "rev-parse", "HEAD").stdout.strip(), new_pin)
        self.assertEqual(git(sub, "remote", "get-url", "origin").stdout.strip(),
                         fixture.middle_url)

    def broken_url_fixture(self, how):
        """A fixture already initialized from its upstream, then given a .gitmodules
        whose submodule url is missing or cannot be resolved."""
        fixture = self.fixture()
        self.assertEqual(run_script("off", fixture.super_repo).returncode, 0)
        if how == "missing":
            git(fixture.super_repo, "config", "-f", ".gitmodules", "--unset",
                "submodule.modules/sub.url")
        else:
            # A relative remote one level deep cannot lose two components.
            git(fixture.super_repo, "remote", "add", "origin", "super.git")
            git(fixture.super_repo, "config", "-f", ".gitmodules",
                "submodule.modules/sub.url", "../../middle.git")
        git(fixture.super_repo, "commit", "-qam", f"{how} submodule url")
        return fixture

    def test_a_missing_or_unresolvable_url_fails_closed(self):
        """A failed URL lookup must stop the run with a clear error, never become an
        empty -c override or an empty origin (review #2485)."""
        expected = {"missing": "has no url in .gitmodules",
                    "unresolvable": "cannot resolve the url of submodule modules/sub"}
        for how, message in expected.items():
            for mirrors in ("store", "off"):
                with self.subTest(how=how, mirrors=mirrors):
                    fixture = self.broken_url_fixture(how)
                    env, log = git_call_log(fixture.root)
                    store = fixture.mirrors if mirrors == "store" else "off"
                    result = run_script(store, fixture.super_repo, env)
                    self.assertNotEqual(result.returncode, 0, result.stdout)
                    self.assertIn(message, result.stderr)
                    calls = log.read_text()
                    self.assertNotRegex(calls, r"submodule\.\S*\.url=(\s|$)")
                    self.assertNotRegex(calls, r"remote (set-url|add) origin\s*$")
                    sub = fixture.super_repo / "modules/sub"
                    self.assertEqual(git(sub, "remote", "get-url", "origin").stdout.strip(),
                                     fixture.middle_url)

    def test_source_checkout_fails_closed_on_a_missing_or_unresolvable_url(self):
        """wip-source-checkout.sh's submodule_from_local stops before any clone."""
        script = (SCRIPT.parents[1] / "build/wip-source-checkout.sh").read_text()
        functions = script[script.index("resolve_url() {"):script.index("\nsubmodule_from_local \"$dest\"")]
        expected = {"missing": "has no url in .gitmodules",
                    "unresolvable": "cannot resolve the url of submodule modules/sub",
                    "malformed": "cannot read"}
        for how, message in expected.items():
            with self.subTest(how=how):
                fixture = self.fixture()
                git(fixture.super_repo, "submodule", "deinit", "-f", "modules/sub")
                shutil.rmtree(fixture.super_repo / ".git/modules/modules/sub")
                if how == "malformed":
                    (fixture.super_repo / ".gitmodules").write_text(
                        '[submodule "modules/sub"\n\tpath = modules/sub\n')
                elif how == "missing":
                    git(fixture.super_repo, "config", "-f", ".gitmodules", "--unset",
                        "submodule.modules/sub.url")
                else:
                    git(fixture.super_repo, "remote", "add", "origin", "super.git")
                    git(fixture.super_repo, "config", "-f", ".gitmodules",
                        "submodule.modules/sub.url", "../../middle.git")
                env, log = git_call_log(fixture.root)
                result = subprocess.run(
                    ["bash", "-c", "set -euo pipefail\n" + functions +
                     '\nsubmodule_from_local "$1" modules/sub "$2"', "checkout",
                     str(fixture.super_repo), str(fixture.root / "no-modules")],
                    text=True, capture_output=True, env={**minimal_env(), **HERMETIC, **env})
                self.assertEqual(result.returncode, 2, result.stderr)
                self.assertIn(message, result.stderr)
                self.assertNotIn("submodule update", log.read_text())
                self.assertFalse((fixture.super_repo / "modules/sub/.git").exists())

    def test_unreadable_or_malformed_gitmodules_fails_instead_of_walking_nothing(self):
        """A .gitmodules git cannot read or parse is an error, not an empty list;
        only a missing file (or no submodules in it) is empty (review #2488)."""
        cases = {"malformed": "cannot read", "unreadable": "is not a readable file"}
        for how, message in cases.items():
            for mirrors in ("store", "off"):
                with self.subTest(how=how, mirrors=mirrors):
                    fixture = self.fixture()
                    store = fixture.mirrors if mirrors == "store" else "off"
                    gitmodules = fixture.super_repo / ".gitmodules"
                    if how == "malformed":
                        gitmodules.write_text('[submodule "modules/sub"\n\tpath = modules/sub\n')
                    else:
                        gitmodules.chmod(0)
                        self.addCleanup(gitmodules.chmod, 0o644)
                    result = run_script(store, fixture.super_repo)
                    self.assertNotEqual(result.returncode, 0, result.stdout)
                    self.assertIn(message, result.stderr)
                    self.assertNotIn("at pins", result.stdout)

    def test_gitmodules_entries_keep_escaped_newlines_and_spaces_in_one_entry(self):
        """A value holding an escaped newline (here one that reads like a second url line)
        or a name holding a space stays one entry; a valueless key is an empty value, and
        a key no submodule has is an empty list (review #2489)."""
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        repo = Path(tmp.name)
        (repo / ".gitmodules").write_text(
            '[submodule "a"]\n\tpath = one\n\turl = "/srv/x\\nsubmodule.b.url /srv/forged"\n'
            '[submodule "with space"]\n\tpath = two words\n\turl = /srv/y\n'
            '[submodule "c"]\n\tpath = three\n\turl\n')
        expected = {
            "url": [("a", "/srv/x\nsubmodule.b.url /srv/forged"), ("with space", "/srv/y"), ("c", "")],
            "path": [("a", "one"), ("with space", "two words"), ("c", "three")],
            "branch": [],
        }
        for script in (SCRIPT, SCRIPT.parents[1] / "build/wip-source-checkout.sh"):
            text = script.read_text()
            function = text[text.index("gitmodules_entries() {"):]
            function = function[:function.index("\n}\n") + 3]
            for key, entries in expected.items():
                with self.subTest(script=script.name, key=key):
                    result = subprocess.run(
                        ["bash", "-c", "set -euo pipefail\n" + function +
                         'gitmodules_entries "$1" "$2"\n'
                         'for i in ${entry_names[@]+"${!entry_names[@]}"}; do\n'
                         '  printf "%s\\0%s\\0" "${entry_names[i]}" "${entry_values[i]}"\n'
                         'done', "entries", str(repo), key],
                        text=True, capture_output=True, env={**minimal_env(), **HERMETIC})
                    self.assertEqual(result.returncode, 0, result.stderr)
                    fields = result.stdout.split("\0")[:-1]
                    self.assertEqual(list(zip(fields[::2], fields[1::2])), entries)

    def test_an_interrupted_final_restore_is_retried_by_the_exit_trap(self):
        """The final restore walk fails partway with a submodule pointed at a stale
        mirror; the EXIT trap must walk again and still exit non-zero (review #2488)."""
        fixture = self.fixture()
        self.assertEqual(run_script("off", fixture.super_repo).returncode, 0)
        sub = f"{fixture.super_repo}/modules/sub"
        stale = str(fixture.root / "stale-mirror.git")
        state = fixture.root / "shim-state"
        state.mkdir()
        shim = fixture.root / "shim"
        shim.mkdir()
        real = shutil.which("git")
        # Fallback reads sub's origin once; the final restore walk reads it second.
        # On that read the origin turns stale, and the first write back fails.
        (shim / "git").write_text(f"""#!/bin/sh
case "$*" in
  "-C {sub} config remote.origin.url")
    n=$(cat {state}/reads 2>/dev/null || echo 0); n=$((n + 1)); echo $n > {state}/reads
    if [ $n -eq 2 ]; then {real} -C {sub} remote set-url origin {stale}; fi ;;
  "-C {sub} remote set-url origin {fixture.middle_url}")
    if [ ! -e {state}/failed ]; then : > {state}/failed; exit 1; fi ;;
esac
exec {real} "$@"
""")
        (shim / "git").chmod(0o755)
        result = run_script("off", fixture.super_repo,
                            {"PATH": f"{shim}{os.pathsep}{os.environ['PATH']}"})
        self.assertEqual(result.returncode, 1, result.stderr)
        self.assertTrue((state / "failed").exists())
        self.assertEqual(git(Path(sub), "remote", "get-url", "origin").stdout.strip(),
                         fixture.middle_url)

    def test_default_worktree_is_the_checkout_containing_the_script(self):
        fixture = self.fixture()
        script = fixture.super_repo / "scripts/dev/submodule-init-local"
        script.parent.mkdir(parents=True)
        shutil.copy2(SCRIPT, script)
        sub = fixture.super_repo / "modules/sub"
        git(fixture.super_repo, "submodule", "deinit", "-f", "modules/sub")
        self.assertFalse((sub / ".git").exists())

        env = {**minimal_env(), **HERMETIC, "CUTEAFD_GIT_MIRRORS": str(fixture.mirrors)}
        result = subprocess.run([str(script)], cwd=fixture.root, text=True,
                                capture_output=True, env=env)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(git(sub, "rev-parse", "HEAD").stdout.strip(), fixture.middle_pin)
        self.assertEqual(git(sub / "inner", "rev-parse", "HEAD").stdout.strip(),
                         fixture.inner_pin)
        self.assertTrue((fixture.mirrors / "modules-sub.git").is_dir())
        self.assertTrue((fixture.mirrors / "modules-sub-inner.git").is_dir())

    def test_initialized_submodule_fetches_the_pin_from_the_mirror(self):
        """A submodule left behind by an older clone must switch to the mirror.

        `git submodule update` fetches the pinned commit from the submodule's own
        origin, not from the URL recorded in the superproject, so a submodule
        initialized from a repo that lacks the pin has to be repointed first.
        """
        fixture = self.fixture()
        sub = fixture.super_repo / "modules/sub"
        # The store already holds the pin; the upstream it came from goes away.
        git(fixture.mirrors.parent, "clone", "-q", "--mirror", fixture.middle_url,
            str(fixture.mirrors / "modules-sub.git"))
        git(fixture.super_repo, "submodule", "deinit", "-f", "modules/sub")
        # deinit keeps the module's own clone behind; drop it so the next init
        # really starts from the stale repo.
        shutil.rmtree(fixture.super_repo / ".git/modules/modules/sub")
        git(fixture.super_repo, "config", "submodule.modules/sub.url", fixture.stale_url)
        stale_init = git(fixture.super_repo, *FILE_ALLOWED, "submodule", "update",
                         "--init", "modules/sub", check=False)
        self.assertNotEqual(stale_init.returncode, 0)
        self.assertEqual(git(sub, "remote", "get-url", "origin").stdout.strip(),
                         fixture.stale_url)
        Path(fixture.middle_url).rename(fixture.middle_url + ".moved")

        result = run_script(fixture.mirrors, fixture.super_repo)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(git(sub, "rev-parse", "HEAD").stdout.strip(), fixture.middle_pin)
        self.assertEqual(git(sub / "inner", "rev-parse", "HEAD").stdout.strip(),
                         fixture.inner_pin)
        self.assertEqual(git(sub, "remote", "get-url", "origin").stdout.strip(),
                         fixture.middle_url)

    def test_mirror_is_fetched_when_it_lacks_the_pin(self):
        """A stored mirror older than the pin is fetched, not re-cloned or skipped."""
        fixture = self.fixture()
        mirror = fixture.mirrors / "modules-sub.git"
        # The store holds a mirror of the stale repo; its origin learns the pin
        # only afterwards, and the original upstream disappears.
        git(fixture.mirrors.parent, "clone", "-q", "--mirror", fixture.stale_url, str(mirror))
        git(fixture.super_repo, "submodule", "deinit", "-f", "modules/sub")
        shutil.rmtree(fixture.super_repo / ".git/modules/modules/sub")
        git(Path(fixture.middle_url).parent / "middle-work", "push", "-q",
            fixture.stale_url, "master")
        Path(fixture.middle_url).rename(fixture.middle_url + ".moved")

        result = run_script(fixture.mirrors, fixture.super_repo)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(git(mirror, "rev-parse", "refs/heads/master").stdout.strip(),
                         fixture.middle_pin)
        sub = fixture.super_repo / "modules/sub"
        self.assertEqual(git(sub, "rev-parse", "HEAD").stdout.strip(), fixture.middle_pin)
        self.assertEqual(git(sub / "inner", "rev-parse", "HEAD").stdout.strip(),
                         fixture.inner_pin)

    def test_a_failed_run_still_restores_upstream_urls(self):
        """A run that stops partway must not leave a submodule pointed at the mirror.

        The second submodule's upstream is gone and has no mirror, so the run ends
        with the upstream clone failing; the first submodule and its nested
        submodule have already been cloned from the store by then.
        """
        fixture = self.fixture()
        seed_bare(fixture.root, "gone.git", "gone.txt")
        gone_url = fixture.root / "gone.git"
        git(fixture.super_repo, *FILE_ALLOWED, "submodule", "add", "-q",
            str(gone_url), "modules/gone")
        git(fixture.super_repo, "commit", "-qm", "add an unreachable submodule")
        git(fixture.super_repo, "submodule", "deinit", "-f", "modules/gone")
        shutil.rmtree(fixture.super_repo / ".git/modules/modules/gone")
        shutil.rmtree(gone_url)

        result = run_script(fixture.mirrors, fixture.super_repo)
        self.assertNotEqual(result.returncode, 0)

        sub = fixture.super_repo / "modules/sub"
        self.assertEqual(git(fixture.super_repo, "config",
                             "submodule.modules/sub.url").stdout.strip(), fixture.middle_url)
        self.assertEqual(git(sub, "remote", "get-url", "origin").stdout.strip(),
                         fixture.middle_url)
        self.assertEqual(git(sub / "inner", "remote", "get-url", "origin").stdout.strip(),
                         fixture.inner_url)

    def test_second_run_reuses_the_mirror(self):
        fixture = self.fixture()
        self.assertEqual(run_script(fixture.mirrors, fixture.super_repo).returncode, 0)

        marker = fixture.mirrors / "modules-sub.git" / "REUSE-MARKER"
        marker.write_text("a re-clone would have removed me\n")
        second = run_script(fixture.mirrors, fixture.super_repo)
        self.assertEqual(second.returncode, 0, second.stderr)
        self.assertTrue(marker.exists())

    def test_off_falls_back_to_upstream(self):
        fixture = self.fixture()

        result = run_script("off", fixture.super_repo)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("CUTEAFD_GIT_MIRRORS=off", result.stderr)
        self.assertEqual(
            git(fixture.super_repo / "modules/sub", "rev-parse", "HEAD").stdout.strip(),
            fixture.middle_pin)
        self.assertEqual(
            git(fixture.super_repo / "modules/sub", "remote", "get-url",
                "origin").stdout.strip(), fixture.middle_url)
        self.assertFalse(fixture.mirrors.exists())

    def test_unusable_store_falls_back_to_upstream(self):
        fixture = self.fixture()
        blocker = fixture.mirrors.parent / "blocker"
        blocker.write_text("a file where the store's parent should be a directory\n")

        result = run_script(blocker / "mirrors", fixture.super_repo)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("cannot create the mirror store", result.stderr)
        self.assertEqual(
            git(fixture.super_repo / "modules/sub", "rev-parse", "HEAD").stdout.strip(),
            fixture.middle_pin)
        self.assertEqual(
            git(fixture.super_repo / "modules/sub", "remote", "get-url",
                "origin").stdout.strip(), fixture.middle_url)


if __name__ == "__main__":
    unittest.main()
