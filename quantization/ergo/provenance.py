"""Attest the original producer checkout independently of local storage receipts."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import subprocess


GPTQ_LOCK_FILE = 'third_party/gptqmodel.lock.json'
PATHS = ('quantization', 'scripts/lib', 'scripts/build/verify-sparkinfer-source.py',
         GPTQ_LOCK_FILE)


def code_inventory(checkout, revision):
    checkout = Path(checkout)
    def git(*args):
        return subprocess.check_output(['git', '-C', str(checkout), *args])

    if git('rev-parse', 'HEAD').decode().strip() != revision:
        raise ValueError('producer checkout differs from its approved revision')
    if git('status', '--porcelain', '--untracked-files=all', '--', *PATHS):
        raise ValueError('producer sources are modified or untracked')
    inventory = {}
    for entry in git('ls-tree', '-r', '-z', revision, '--', *PATHS).split(b'\0'):
        if not entry:
            continue
        info, name = entry.split(b'\t', 1)
        mode, kind, blob = info.decode().split()
        name = name.decode()
        path = checkout / name
        if kind != 'blob' or mode not in ('100644', '100755') or path.is_symlink():
            raise ValueError(f'unexpected producer tree entry {name}')
        content = path.read_bytes()
        prefix = f'blob {len(content)}\0'.encode()
        if hashlib.sha1(prefix + content).hexdigest() != blob:
            raise ValueError(f'producer file differs from the approved Git blob {name}')
        inventory[name] = dict(git_blob=blob, sha256=hashlib.sha256(content).hexdigest())
    if not {'quantization/ergo/run.py', 'quantization/ergo/transfer.py',
            'quantization/ergo/export.py', 'quantization/mc_package.py'} <= inventory.keys():
        raise ValueError('producer source inventory is incomplete')
    return inventory


def _check_identity_code_matches_inventory(ident, inventory, *, require_code):
    active_code = ident.get('code')
    if active_code is None:
        if require_code:
            raise ValueError('active producer identity missing code inventory')
        return
    if not isinstance(active_code, dict) or not active_code:
        raise ValueError('active producer identity has invalid code inventory')
    for name, expected_sha in sorted(active_code.items()):
        entry = inventory.get(name)
        if not isinstance(expected_sha, str) or entry is None or entry.get('sha256') != expected_sha:
            raise ValueError(f'producer checkout code differs from active identity for {name}')


def _check_identity_gptq_lock_matches_checkout(ident, checkout, inventory):
    if 'gptqmodel' not in ident:
        return
    fork = ident['gptqmodel']
    if not isinstance(fork, dict):
        raise ValueError('active producer identity has invalid gptqmodel provenance')
    active_code = ident.get('code')
    if isinstance(active_code, dict) and GPTQ_LOCK_FILE not in active_code:
        raise ValueError(f'active producer identity code inventory missing {GPTQ_LOCK_FILE}')
    entry = inventory.get(GPTQ_LOCK_FILE)
    if entry is None:
        raise ValueError(f'producer checkout missing {GPTQ_LOCK_FILE}')
    raw = (Path(checkout) / GPTQ_LOCK_FILE).read_bytes()
    if hashlib.sha256(raw).hexdigest() != entry.get('sha256'):
        raise ValueError(f'producer checkout {GPTQ_LOCK_FILE} changed during attestation')
    try:
        parsed = json.loads(raw)
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError(f'producer checkout {GPTQ_LOCK_FILE} is not valid JSON') from exc
    if parsed != fork:
        raise ValueError(f'producer checkout {GPTQ_LOCK_FILE} differs from recorded gptqmodel provenance')


def capture(checkout, root, revision, identity):
    root = Path(root)
    raw = (root / 'identity.json').read_bytes()
    frozen = json.loads(raw)
    canonical = json.dumps(frozen, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()
    root_sha = hashlib.sha256(canonical).hexdigest()
    lineage_path = root / 'lineage.json'
    if lineage_path.exists() or lineage_path.is_symlink():
        import sys
        quant_root = str(Path(__file__).resolve().parents[1])
        if quant_root not in sys.path:
            sys.path.insert(0, quant_root)
        from ergo.lineage import load_lineage
        run_lineage = load_lineage(root)
        if run_lineage.active_key != identity:
            raise ValueError('frozen producer identity differs from the approved run')
        active = run_lineage.active_identity
        expected_head = run_lineage.transitions[-1].get('child_head')
        if expected_head is not None and revision != expected_head:
            raise ValueError('producer checkout revision differs from active lineage child_head')
        inventory = code_inventory(checkout, revision)
        _check_identity_code_matches_inventory(active, inventory, require_code=True)
        _check_identity_gptq_lock_matches_checkout(active, checkout, inventory)
        return dict(schema='ergo-mc-producer-code-attestation-v1', revision=revision, identity_sha256=identity,
                    root_identity_sha256=root_sha,
                    identity_file_sha256=hashlib.sha256(raw).hexdigest(),
                    lineage_file_sha256=hashlib.sha256(lineage_path.read_bytes()).hexdigest(),
                    extension_sha256=active['extension']['sha256'],
                    preflight_sha256=active['preflight_sha256'], code=inventory)
    if root_sha != identity:
        raise ValueError('frozen producer identity differs from the approved run')
    inventory = code_inventory(checkout, revision)
    _check_identity_code_matches_inventory(frozen, inventory, require_code=False)
    _check_identity_gptq_lock_matches_checkout(frozen, checkout, inventory)
    return dict(schema='ergo-mc-producer-code-attestation-v1', revision=revision, identity_sha256=identity,
                identity_file_sha256=hashlib.sha256(raw).hexdigest(), extension_sha256=frozen['extension']['sha256'],
                preflight_sha256=frozen['preflight_sha256'], code=inventory)


def verify(checkout, root, path, expected_sha, identity):
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != expected_sha:
        raise ValueError('producer attestation file differs from the finish descriptor')
    attested = json.loads(raw)
    if not isinstance(attested, dict) or not isinstance(attested.get('revision'), str):
        raise ValueError('producer code differs from the externally attested source')
    if capture(checkout, root, attested['revision'], identity) != attested:
        raise ValueError('producer code differs from the externally attested source')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('checkout', type=Path)
    parser.add_argument('root', type=Path)
    parser.add_argument('revision')
    parser.add_argument('identity')
    args = parser.parse_args()
    print(json.dumps(capture(args.checkout, args.root, args.revision, args.identity),
                     sort_keys=True, separators=(',', ':')))
