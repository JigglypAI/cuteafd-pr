"""Attest the original producer checkout independently of local storage receipts."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import subprocess


PATHS = ('quantization', 'scripts/lib', 'scripts/build/verify-sparkinfer-source.py',
         'third_party/gptqmodel.lock.json')


def code_inventory(checkout, revision):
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


def capture(checkout, root, revision, identity):
    root = Path(root)
    raw = (root / 'identity.json').read_bytes()
    frozen = json.loads(raw)
    canonical = json.dumps(frozen, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()
    root_sha = hashlib.sha256(canonical).hexdigest()
    lineage_path = root / 'lineage.json'
    if lineage_path.exists():
        import sys
        quant_root = str(Path(__file__).resolve().parents[1])
        if quant_root not in sys.path:
            sys.path.insert(0, quant_root)
        from ergo.lineage import load_lineage
        run_lineage = load_lineage(root)
        if run_lineage.active_key != identity:
            raise ValueError('frozen producer identity differs from the approved run')
        active = run_lineage.active_identity
        return dict(schema='ergo-mc-producer-code-attestation-v1', revision=revision, identity_sha256=identity,
                    root_identity_sha256=root_sha,
                    identity_file_sha256=hashlib.sha256(raw).hexdigest(),
                    lineage_file_sha256=hashlib.sha256(lineage_path.read_bytes()).hexdigest(),
                    extension_sha256=active['extension']['sha256'],
                    preflight_sha256=active['preflight_sha256'], code=code_inventory(checkout, revision))
    if root_sha != identity:
        raise ValueError('frozen producer identity differs from the approved run')
    return dict(schema='ergo-mc-producer-code-attestation-v1', revision=revision, identity_sha256=identity,
                identity_file_sha256=hashlib.sha256(raw).hexdigest(), extension_sha256=frozen['extension']['sha256'],
                preflight_sha256=frozen['preflight_sha256'], code=code_inventory(checkout, revision))


def verify(checkout, root, path, expected_sha, identity):
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != expected_sha:
        raise ValueError('producer attestation file differs from the finish descriptor')
    attested = json.loads(raw)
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
