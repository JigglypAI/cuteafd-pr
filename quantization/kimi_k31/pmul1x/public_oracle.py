"""Execute only the audited public EXLR8 sources. The release itself is data."""
import builtins
import hashlib
import importlib
from pathlib import Path
import sys
from types import ModuleType

from transfer_io import regular_file

ORACLE_REVISION = "94f7b9e887f505b40afa16499cab475ad9ad99da"
# git show ORACLE_REVISION:<path> | sha256sum
PINS = {
    "loader/exlr8.py": "df500437e5a34cffaafc2253b8f102040e16452acb8845eafa5decb16777ee04",
    "exlr8writer/api.py": "a8ced5e72c36962005e954637b91117c390fc6b84b119f159969a77b96b9d6cd",
}


def public_source(root, relative):
    with regular_file(Path(root) / relative) as source:
        data = source.read()
    if hashlib.sha256(data).hexdigest() != PINS[relative]:
        raise ValueError(f"untrusted public EXLR8 source {relative} (expected {ORACLE_REVISION})")
    # Never add the public checkout to sys.path. Execute the exact verified bytes
    # directly: importlib's source/pyc selection and package __init__ do not run.
    # Resolve the source's only imports in advance, from the calling environment.
    names = ("argparse", "json", "math", "os", "re", "struct", "torch", "xxhash") if relative.startswith("loader/") else (
        "__future__", "hashlib", "json", "os", "struct", "dataclasses", "pathlib", "typing", "numpy", "xxhash")
    root = Path(root).resolve()
    if any(Path(entry or ".").resolve().is_relative_to(root) for entry in sys.path):
        raise ValueError("public checkout cannot be on Python's import path")
    modules = {}
    for name in names:
        imported = importlib.import_module(name)
        origin = getattr(imported, "__file__", None)
        if origin and Path(origin).resolve().is_relative_to(root):
            raise ValueError(f"public checkout shadows dependency {name}")
        modules[name] = imported

    def trusted_import(name, globals=None, locals=None, fromlist=(), level=0):
        if level or name.partition(".")[0] not in modules:
            raise ImportError(f"unapproved public EXLR8 import {name}")
        # PyTorch imports torch.storage from its tensor constructor. Preserve
        # Python package/fromlist semantics for verified top-level dependencies.
        return builtins.__import__(name, globals, locals, fromlist, level)

    name = "_cuteafd_exlr8_" + Path(relative).stem
    module = ModuleType(name)
    module.__dict__["__builtins__"] = dict(vars(builtins), __import__=trusted_import)
    sys.modules[name] = module  # dataclass annotation lookup
    exec(compile(data, relative, "exec", dont_inherit=True), module.__dict__)
    return module


def load_oracle(root):
    return public_source(root, "loader/exlr8.py")


def load_writer(root):
    return public_source(root, "exlr8writer/api.py")
