"""Move closed Ergo MC groups over authenticated SSH with durable receiver receipts."""
from __future__ import annotations

import argparse
from contextlib import contextmanager
from copy import deepcopy
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import shlex
import shutil
import subprocess
import sys

from inkling2.publish import manifest_digest, regular
from kimi_k3.uniform_k2.storage import atomic_json, canonical, file_identity, fsync_directory, read_header, verify_receipt
from .recipe import SOURCE_REPO, SOURCE_REVISION, TARGET_REPO

CHUNK = 4 << 20
MAX_MESSAGE = 32 << 20
LABEL = r'(?:outer|layer-(?:0[0-5][0-9]|06[0-3])(?:-experts-[0-9]{3}-[0-9]{3})?)'
HEX = r'[a-f0-9]{64}'


def digest(value):
    return hashlib.sha256(canonical(value).encode()).hexdigest()


def send(pipe, value):
    pipe.write(canonical(value).encode() + b'\n')
    pipe.flush()


def read(pipe):
    line = pipe.readline(MAX_MESSAGE + 1)
    if not line.endswith(b'\n') or len(line) > MAX_MESSAGE:
        raise ValueError('missing or oversized transfer control message')
    return json.loads(line)


def private(path):
    path = Path(path).absolute()
    if any(p.is_symlink() for p in (path, *path.parents)):
        raise ValueError('transfer path traverses a symlink')
    path.mkdir(mode=0o700, exist_ok=True)
    st = path.stat()
    if not path.is_dir() or st.st_uid != os.getuid() or st.st_mode & 0o077:
        raise ValueError('transfer directory must be private and owned by this user')
    fsync_directory(path.parent)
    return path


def validate_manifest(manifest):
    label, group, identity = (manifest[k] for k in ('label', 'group', 'identity'))
    if (manifest['schema'] != 'cuteafd-ergo-sealed-group-v1' or not re.fullmatch(LABEL, label)
            or identity.get('family') != 'ergo' or identity.get('source_repo') != SOURCE_REPO
            or identity.get('source_revision') != SOURCE_REVISION or group.get('complete') is not True
            or not group['shards']):
        raise ValueError('invalid Ergo producer or incomplete group')
    seen = set()
    for shard in group['shards']:
        name, kind, receipt = shard['filename'], shard['kind'], shard['receipt']
        prefix = '(?:native|shared)' if kind == 'shared' else re.escape(kind)
        if (kind not in ('shared', 'original', 'k8-compact', 'k6-compact') or name in seen
                or not re.fullmatch(f'{prefix}-{label}-[0-9]{{4}}[.]safetensors', name)
                or receipt['identity']['group'] != label or receipt['identity']['kind'] != kind
                or receipt['identity']['producer'] != identity or not re.fullmatch(HEX, receipt['sha256'])
                or sorted(shard['names']) != receipt['tensors'] or not shard['names']
                or receipt['file_identity']['bytes'] < 10):
            raise ValueError('invalid sealed shard receipt')
        seen.add(name)


def source_oid(snapshot, filename):
    path = snapshot / filename
    if (snapshot.name != SOURCE_REVISION or snapshot.parent.name != 'snapshots'
            or snapshot.parent.parent.name != 'models--' + SOURCE_REPO.replace('/', '--')
            or not path.is_symlink()):
        raise ValueError('cross-host source proof requires the pinned HF blob alias')
    match = re.fullmatch(r'\.\./\.\./blobs/(' + HEX + ')', os.readlink(path))
    if match is None:
        raise ValueError('invalid pinned source LFS alias')
    return match[1]


def manifest_for(writer, label):
    group = writer.state['groups'][label]
    manifest = dict(schema='cuteafd-ergo-sealed-group-v1', identity=writer.identity, label=label,
                    group=group, source_oids={})
    validate_manifest(manifest)
    for shard in group['shards']:
        for name, proof in shard['receipt'].get('original_tensor_proofs', {}).items():
            location = writer.source_inventory['locations'][name]
            path = writer.source / location['shard']
            if (str(path.resolve()) != proof['source_path'] or file_identity(path) != proof['source_file_identity']
                    or location['source_name'] != proof['source_name']):
                raise ValueError('pinned source differs from the producer proof')
            if path.is_symlink():
                manifest['source_oids'][location['shard']] = source_oid(writer.source, location['shard'])
    return manifest


def check_header(path, shard, group):
    header, offset = read_header(path)
    header.pop('__metadata__', None)
    kind = shard['kind']
    if (header.keys() != set(shard['names'])
            or any([v['dtype'], v['shape']] != list(group['specs'][kind][name])
                   or v['data_offsets'][1] - v['data_offsets'][0] != group['sizes'][kind][name]
                   for name, v in header.items())
            or path.stat().st_size - offset != shard['receipt']['payload_bytes']):
        raise ValueError('transferred safetensors header differs from sealed group')


def copy_shard(stream, target, shard, group):
    remaining = shard['receipt']['file_identity']['bytes']
    checksum = hashlib.sha256()
    with target.open('xb') as out:
        while remaining:
            data = stream.read(min(remaining, CHUNK))
            if not data:
                raise EOFError('interrupted sealed shard transfer')
            out.write(data)
            checksum.update(data)
            remaining -= len(data)
        if checksum.hexdigest() != shard['receipt']['sha256']:
            raise ValueError('received shard SHA256 differs from producer receipt')
        out.flush()
        os.fsync(out.fileno())
    check_header(target, shard, group)


def verified(directory, manifest):
    ack = json.loads(regular(directory / 'ack.json').read_bytes())
    if (ack['manifest'] != digest(manifest) or json.loads(regular(directory / 'group.json').read_bytes()) != manifest
            or set(ack['files']) != {s['filename'] for s in manifest['group']['shards']}):
        raise ValueError('stored group differs from requested seal')
    for shard in manifest['group']['shards']:
        name = shard['filename']
        if file_identity(regular(directory / name)) != ack['files'][name]:
            raise ValueError('durable group shard changed')
    return ack


def receive(root, stream, reply):
    manifest = read(stream)
    validate_manifest(manifest)
    group, label = manifest['group'], manifest['label']
    run = private(private(root) / digest(manifest['identity']))
    final = run / label
    with (run / (label + '.lock')).open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if final.exists():
            send(reply, verified(final, manifest))
            return
        temp = private(run / ('.' + label + '.partial'))
        stamp = temp / 'group.json'
        if stamp.exists() and json.loads(regular(stamp).read_bytes()) != manifest:
            raise ValueError('interrupted group belongs to a different seal')
        if not stamp.exists():
            atomic_json(stamp, manifest)
        # Existing partial files belong to this same seal and can be reused as
        # space. No writer-side payload is retired on a storage refusal.
        required = 0
        for shard in group['shards']:
            old = temp / shard['filename']
            if old.exists():
                regular(old).unlink()
            required += shard['receipt']['file_identity']['bytes']
        if shutil.disk_usage(temp).free < required:
            raise ValueError('insufficient receiver space for sealed group')
        send(reply, {'send': digest(manifest)})
        files = {}
        for shard in group['shards']:
            name = shard['filename']
            path = temp / name
            copy_shard(stream, path, shard, group)
            files[name] = file_identity(path)
        if stream.read(1):
            raise ValueError('trailing group payload')
        ack = dict(manifest=digest(manifest), files=files)
        atomic_json(temp / 'ack.json', ack)
        temp.rename(final)
        fsync_directory(run)
        send(reply, ack)


def fetch(root, stream, reply):
    req = read(stream)
    if not re.fullmatch(HEX, req['run']) or not re.fullmatch(LABEL, req['label']):
        raise ValueError('invalid group request')
    directory = private(private(root) / req['run']) / req['label']
    manifest = json.loads(regular(directory / 'group.json').read_bytes())
    validate_manifest(manifest)
    if req['run'] != digest(manifest['identity']) or req['seal'] != digest(manifest):
        raise ValueError('requested group differs from durable content')
    verified(directory, manifest)
    send(reply, {'seal': req['seal']})
    names = [s['filename'] for s in manifest['group']['shards']]
    if not req['files'] or req['files'] != [n for n in names if n in req['files']]:
        raise ValueError('invalid restore file inventory')
    for name in req['files']:
        with regular(directory / name).open('rb') as source:
            shutil.copyfileobj(source, reply, CHUNK)


@contextmanager
def remote(action, checkout, root):
    checkout, root = Path(checkout), Path(root)
    if not checkout.is_absolute() or not root.is_absolute():
        raise ValueError('remote checkout and stage root must be absolute')
    command = ['env', 'PYTHONPATH=' + str(checkout / 'quantization'), 'python3', '-m',
               'ergo.transfer', action, str(root)]
    ssh = ['ssh', '-T', '-oBatchMode=yes', '-oStrictHostKeyChecking=yes', '-oForwardAgent=no',
           'raptor', shlex.join(command)]
    with subprocess.Popen(ssh, stdin=subprocess.PIPE, stdout=subprocess.PIPE) as process:
        try:
            yield process.stdin, process.stdout
            process.stdin.close()
            if process.stdout.read(1) or process.wait() != 0:
                raise RuntimeError('SSH transfer did not finish successfully')
        finally:
            if process.poll() is None:
                process.kill()


def push_group(writer, label, *, remote_checkout, remote_root):
    """Call after write_group. A retry checks raptor before retiring any remaining local shard."""
    manifest = manifest_for(writer, label)
    seal = digest(manifest)
    shards = manifest['group']['shards']
    for shard in shards:
        path = writer.output / shard['filename']
        sidecar = json.loads(regular(str(path) + '.receipt.json').read_bytes())
        if sidecar != shard['receipt']:
            raise ValueError('local producer sidecar differs')
        if path.exists():
            verify_receipt(regular(path), shard['receipt'])
    with remote('receive', remote_checkout, remote_root) as (stream, reply):
        send(stream, manifest)
        ack = read(reply)
        if ack == {'send': seal}:
            for shard in shards:
                with regular(writer.output / shard['filename']).open('rb') as source:
                    shutil.copyfileobj(source, stream, CHUNK)
            stream.close()
            ack = read(reply)
        if (ack['manifest'] != seal or ack['files'].keys() != {s['filename'] for s in shards}
                or any(ack['files'][s['filename']]['bytes'] != s['receipt']['file_identity']['bytes'] for s in shards)):
            raise ValueError('receiver did not acknowledge this complete group')
    # The SSH process has exited successfully after the receiver fsynced its rename.
    for shard in shards:
        path = writer.output / shard['filename']
        if path.exists():
            verify_receipt(regular(path), shard['receipt'])
            path.unlink()
    fsync_directory(writer.output)
    return seal


def rebound(writer, manifest, shard, destination):
    receipt = deepcopy(shard['receipt'])
    receipt['file_identity'] = file_identity(destination)
    for name, proof in receipt.get('original_tensor_proofs', {}).items():
        location = writer.source_inventory['locations'][name]
        path = writer.source / location['shard']
        if location['source_name'] != proof['source_name']:
            raise ValueError('pinned source tensor name differs')
        if str(path.resolve()) != proof['source_path'] or file_identity(path) != proof['source_file_identity']:
            if manifest['source_oids'].get(location['shard']) != source_oid(writer.source, location['shard']):
                raise ValueError('pinned source LFS identity differs across hosts')
            proof.update(source_path=str(path.resolve()), source_file_identity=file_identity(path))
    return receipt


def assemble(writer, remote_root):
    """On raptor, link verified groups into a fresh writer on the staging filesystem."""
    run = private(private(remote_root) / digest(writer.identity))
    for directory in sorted(run.iterdir()):
        if not re.fullmatch(LABEL, directory.name):
            continue
        manifest = json.loads(regular(directory / 'group.json').read_bytes())
        validate_manifest(manifest)
        if manifest['identity'] != writer.identity or manifest['label'] != directory.name:
            raise ValueError('received group belongs to another producer')
        verified(directory, manifest)
        group = deepcopy(manifest['group'])
        for shard in group['shards']:
            name = shard['filename']
            source, target = regular(directory / name), writer.output / name
            if target.exists():
                if not regular(target).samefile(source):
                    raise ValueError('unowned assembled output exists')
            else:
                os.link(source, target)
            shard['receipt'] = rebound(writer, manifest, shard, target)
            atomic_json(str(target) + '.receipt.json', shard['receipt'])
        old = writer.state['groups'].get(directory.name)
        if old is not None and old != group:
            raise ValueError('existing assembled writer group differs')
        writer.state['groups'][directory.name] = group
    atomic_json(writer.state_path, writer.state)


def _restore_groups(writer, *, remote_checkout, remote_root):
    groups = writer.state['groups']
    missing = 0
    for group in groups.values():
        for shard in group['shards']:
            target = writer.output / shard['filename']
            partial = target.with_suffix('.restore-partial')
            if partial.exists():
                regular(partial).unlink()
            if not target.exists():
                missing += shard['receipt']['file_identity']['bytes']
    if shutil.disk_usage(writer.output).free < missing:
        raise ValueError('insufficient capacity to restore the complete package')
    for label in sorted(groups):
        group = groups[label]
        manifest = manifest_for(writer, label)
        updated = deepcopy(group)
        absent = {}
        for shard in updated['shards']:
            target = writer.output / shard['filename']
            if not target.exists():
                absent[shard['filename']] = shard
                continue
            sidecar = json.loads(regular(str(target) + '.receipt.json').read_bytes())
            if sidecar != rebound(writer, manifest, shard, regular(target)):
                raise ValueError('existing local shard differs from the expected restore receipt')
            shard['receipt'] = sidecar
        if absent:
            with remote('fetch', remote_checkout, remote_root) as (stream, reply):
                seal = digest(manifest)
                send(stream, dict(run=digest(writer.identity), label=label, seal=seal, files=list(absent)))
                stream.close()
                if read(reply) != {'seal': seal}:
                    raise ValueError('remote restore seal differs')
                for name, shard in absent.items():
                    target = writer.output / name
                    temp = target.with_suffix('.restore-partial')
                    if temp.exists():
                        regular(temp).unlink()
                    copy_shard(reply, temp, shard, group)
                    shard['receipt'] = rebound(writer, manifest, shard, temp)
                    # Record the verified inode before installing it. After interruption
                    # an installed file always has its matching receipt.
                    atomic_json(str(target) + '.receipt.json', shard['receipt'])
                    os.link(temp, target)
                    temp.unlink()
                    fsync_directory(writer.output)
        groups[label] = updated
    atomic_json(writer.state_path, writer.state)


def restore_groups(writer, *, remote_checkout, remote_root):
    """On MaxQ, recover retired shards after freeing activation banks, before finalization."""
    with (writer.output / '.restore.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        _restore_groups(writer, remote_checkout=remote_checkout, remote_root=remote_root)


def clean_groups(root, publication, handoff):
    """Retire matching private transfer payloads. Keep the per-group receipts and manifests."""
    identity = {k: publication[k] for k in ('repo_id', 'revision', 'manifest_sha256')}
    if (publication.get('schema') != 'cuteafd-ergo-publication-complete-v1'
            or publication.get('status') != 'passed' or identity['repo_id'] != TARGET_REPO
            or not re.fullmatch('[a-f0-9]{40,64}', identity['revision'])
            or manifest_digest(publication['files']) != identity['manifest_sha256']
            or handoff.get('schema') != 'cuteafd-ergo-handoff-complete-v2' or handoff.get('status') != 'passed'
            or handoff.get('identity') != identity or handoff.get('one_fabric_copy_per_file') is not True):
        raise ValueError('matching Ergo publication and verified placement required for scratch retirement')
    run = private(private(root) / digest(publication['identity']))
    directories = sorted(d for d in run.iterdir() if re.fullmatch(LABEL, d.name))
    weights = {n: r for n, r in publication['files'].items() if n.endswith('.safetensors')}
    seen = set()
    pending = []
    for directory in directories:
        manifest = json.loads(regular(directory / 'group.json').read_bytes())
        validate_manifest(manifest)
        if manifest['identity'] != publication['identity'] or manifest['label'] != directory.name:
            raise ValueError('unowned group in transfer staging')
        ack = json.loads(regular(directory / 'ack.json').read_bytes())
        if ack['manifest'] != digest(manifest):
            raise ValueError('transfer receipt differs')
        for shard in manifest['group']['shards']:
            name, receipt = shard['filename'], shard['receipt']
            row = weights.get(name)
            if (row is None or name in seen or row['hub_oid'] != receipt['sha256'] or row['sha256'] != receipt['sha256']
                    or row['bytes'] != receipt['file_identity']['bytes']):
                raise ValueError('transfer payload differs from published weight')
            seen.add(name)
            pending.append((directory / name, ack['files'][name]))
    if not seen or seen != weights.keys():
        raise ValueError('staged and published weight inventories differ')
    marker = run / 'retirement.json'
    if marker.exists():
        if json.loads(regular(marker).read_bytes()) != identity:
            raise ValueError('retirement belongs to another publication')
    else:
        for path, expected in pending:
            if file_identity(regular(path)) != expected:
                raise ValueError('staged payload changed before retirement')
        atomic_json(marker, identity)
    for path, expected in pending:
        if path.exists():
            if file_identity(regular(path)) != expected:
                raise ValueError('refusing to retire replaced payload')
            path.unlink()
    for directory in directories:
        fsync_directory(directory)
    return identity


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('receive', 'fetch', 'cleanup'))
    parser.add_argument('root', type=Path)
    parser.add_argument('--publication', type=Path)
    parser.add_argument('--handoff', type=Path)
    args = parser.parse_args()
    if args.action == 'cleanup':
        if not args.publication or not args.handoff:
            parser.error('cleanup requires --publication and --handoff')
        print(json.dumps(clean_groups(args.root, json.loads(regular(args.publication).read_bytes()),
                                      json.loads(regular(args.handoff).read_bytes()))))
    else:
        (receive if args.action == 'receive' else fetch)(args.root, sys.stdin.buffer, sys.stdout.buffer)
