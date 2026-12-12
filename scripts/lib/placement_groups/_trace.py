"""Isolated Python discovery bootstrap, run via -B -S -P before any recipe imports."""
import collections.abc
import contextlib
import importlib.util
import fnmatch
import io
import json
import os
from pathlib import Path
import stat
import sys
import sysconfig
import types

request = json.load(sys.stdin)
roots = request["roots"]
scratch = os.getcwd()
stdlib = sysconfig.get_path("stdlib")
events, violations = {}, []
declared = request.get("declared")
allowed = None if declared is None else {
    json.dumps(row, ensure_ascii=False, separators=(",", ":")) for row in declared
}
import_prefixes = set()
for row in declared or []:
    if row[0] == "import":
        for length in range(1, len(row[2]) + 1):
            import_prefixes.add((row[1], tuple(map(tuple, row[2][:length]))))
raw_stat, raw_scandir, raw_listdir = os.stat, os.scandir, os.listdir


def fail(message):
    violations.append(message)
    raise RuntimeError(message)


def record(*event):
    row = list(event)
    encoded = json.dumps(row, ensure_ascii=False, separators=(",", ":"))
    if allowed is not None and encoded not in allowed:
        fail(f"undeclared recipe dependency {encoded}")
    events[encoded] = row


def in_tree(path, root):
    return path == root or path.startswith(root + "/")


def address(path, *, write=False, predicate=False):
    if isinstance(path, int):
        fail("untraceable file descriptor")
    text = os.fsdecode(path)
    if ".." in text.split("/"):
        fail("noncanonical dependency path")
    absolute = os.path.abspath(text)
    for repo, base in roots.items():
        if in_tree(absolute, base):
            if write:
                fail("write to immutable source")
            relative = absolute[len(base) + 1:]
            if not relative and predicate:
                return None
            if not relative or "__pycache__" in relative.split("/") or relative.endswith((".pyc", ".pyo")):
                fail("invalid source or bytecode dependency")
            return repo, relative
    if in_tree(absolute, scratch):
        return None
    if not write and in_tree(absolute, stdlib) and not any(part in absolute.split("/")
                                                           for part in ("site-packages", "dist-packages")):
        return None
    if predicate and any(in_tree(base, absolute) or absolute == "/" for base in (*roots.values(), scratch)):
        return None
    fail(f"access outside source projection: {path}")


def audit(event, args):
    if event == "open":
        name, _, flags = args
        source = address(name, write=bool(flags & (os.O_WRONLY | os.O_RDWR | os.O_TRUNC | os.O_CREAT)))
        if source:
            try:
                raw_stat(name)
            except (FileNotFoundError, NotADirectoryError):
                record("stat", *source, "stat")
            else:
                record("file", *source)
    elif event in ("os.listdir", "os.scandir"):
        source = address(args[0] or ".")
        if source and not glob_listing:
            record("glob", *source, "*")
    elif event in ("os.mkdir", "os.remove", "os.rmdir", "os.chmod", "os.utime", "os.truncate"):
        address(args[0], write=True)
    elif event in ("os.system", "os.exec", "os.posix_spawn", "os.fork", "os.chdir", "os.symlink",
                   "os.link", "os.rename", "os.putenv", "os.unsetenv", "os.spawn", "subprocess.Popen",
                   "ctypes.dlopen", "socket.gethostname", "socket.__new__", "sys.setprofile", "sys.settrace"):
        fail(f"unsupported worker operation {event}")


class Mode:
    def __init__(self, value):
        self.st_mode = stat.S_IFMT(value.st_mode)

    def __getattr__(self, name):
        fail(f"unsupported source metadata {name}")


def observe(function, op):
    def wrapped(path, *args, **kwargs):
        if kwargs.get("dir_fd") is not None:
            fail("untraceable directory descriptor")
        source = address(path, predicate=True)
        if source:
            record("stat", *source, op if kwargs.get("follow_symlinks", True) else "lstat")
        value = function(path, *args, **kwargs)
        return Mode(value) if source and op != "readlink" else value
    return wrapped


class Entry:
    def __init__(self, entry):
        self.name, self.path = entry.name, entry.path

    def __fspath__(self):
        return self.path

    def stat(self, *, follow_symlinks=True):
        return os.stat(self.path, follow_symlinks=follow_symlinks)

    def is_dir(self, *, follow_symlinks=True):
        return stat.S_ISDIR(self.stat(follow_symlinks=follow_symlinks).st_mode)

    def is_file(self, *, follow_symlinks=True):
        return stat.S_ISREG(self.stat(follow_symlinks=follow_symlinks).st_mode)

    def is_symlink(self):
        return stat.S_ISLNK(self.stat(follow_symlinks=False).st_mode)


class Listing(contextlib.AbstractContextManager):
    def __init__(self, path="."):
        with raw_scandir(path) as entries:
            self.entries = iter(sorted((Entry(e) for e in entries), key=lambda e: e.name))

    def __iter__(self):
        return self.entries

    def __next__(self):
        return next(self.entries)

    def close(self):
        self.entries = iter(())

    def __exit__(self, *args):
        self.close()


glob_listing = False
raw_glob = Path.glob


def glob(path, pattern, **kwargs):
    global glob_listing
    source = address(path)
    if not source:
        return raw_glob(path, pattern, **kwargs)
    if kwargs or not isinstance(pattern, str) or "/" in pattern or "**" in pattern:
        fail("unsupported directory glob")
    record("glob", *source, pattern)
    glob_listing = True
    try:
        try:
            names = sorted(raw_listdir(path))
        except (FileNotFoundError, NotADirectoryError):
            names = []
    finally:
        glob_listing = False
    return (path / name for name in names if fnmatch.fnmatchcase(name, pattern))


class Environment(collections.abc.Mapping):
    def __init__(self, data):
        self.data = data

    def __getitem__(self, name):
        if not isinstance(name, str):
            fail("byte environment lookup")
        record("env", name)
        return self.data[name]

    def __iter__(self):
        fail("unbounded environment enumeration")

    def __len__(self):
        fail("unbounded environment enumeration")


class Loader:
    def __init__(self, path):
        self.path = path

    def create_module(self, spec):
        return None

    def exec_module(self, module):
        module.__file__ = self.path
        with open(self.path, "rb") as stream:
            code = compile(stream.read(), self.path, "exec")
        exec(code, module.__dict__)


class Finder:
    """Try the ordered source roots before the standard library, including shadow misses."""
    def find_spec(self, fullname, path=None, target=None):
        if path is None:
            folders = request["search"]
        else:
            folders = [source for p in path if (source := address(p, predicate=True))]
        if not folders:
            return None
        stem = fullname.rsplit(".", 1)[-1]
        candidates, namespaces = [], []
        for repo, folder in folders:
            for suffix in ("/__init__.py", ".py", ""):
                rel = (folder + "/" if folder else "") + stem + suffix
                absolute = roots[repo] + "/" + rel
                candidates.append([repo, rel])
                if allowed is not None and (fullname, tuple(map(tuple, candidates))) not in import_prefixes:
                    fail(f"undeclared import probe {fullname}")
                try:
                    mode = raw_stat(absolute).st_mode
                except (FileNotFoundError, NotADirectoryError):
                    continue
                if not suffix and stat.S_ISDIR(mode):
                    namespaces.append(absolute)
                elif suffix and stat.S_ISREG(mode):
                    record("import", fullname, candidates)
                    return importlib.util.spec_from_file_location(fullname, absolute, loader=Loader(absolute),
                        submodule_search_locations=[os.path.dirname(absolute)] if suffix.startswith("/") else None)
        record("import", fullname, candidates)
        if namespaces:
            spec = importlib.util.spec_from_loader(fullname, loader=None, is_package=True)
            spec.submodule_search_locations = namespaces
            return spec
        return None


def unsupported(*args, **kwargs):
    fail("unsupported host-dependent operation")


sys.addaudithook(audit)
record("env", "CUTEAFD_BUILD_KIND")
os.stat = observe(os.stat, "stat")
os.lstat = observe(os.lstat, "lstat")
os.readlink = observe(os.readlink, "readlink")
os.listdir = lambda path=".": sorted(raw_listdir(path))
os.scandir = Listing
os.environ = Environment(dict(os.environ))
for name in ("getenvb", "uname", "cpu_count", "sched_getaffinity", "statvfs", "access"):
    setattr(os, name, unsupported)
os.environb = Environment({})
Path.glob = glob
sys.meta_path.insert(0, Finder())
repo, path, function, args = request["entry"]
module = types.ModuleType("_placement_recipe")
sys.modules[module.__name__] = module
with contextlib.redirect_stdout(io.StringIO()):
    Loader(roots[repo] + "/" + path).exec_module(module)
    result = getattr(module, function)(*args)
if violations:
    raise RuntimeError(violations[0])
print(json.dumps({"queries": [events[k] for k in sorted(events)], "result": result}, allow_nan=False))
