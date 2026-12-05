"""Exercise sender, receiver, interrupted restores and gated retirement on loopback pipes."""
from contextlib import contextmanager
from copy import deepcopy
from io import BytesIO
import json
import fcntl
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ergo import handoff, transfer as t
from kimi_k3.uniform_k2.storage import assemble_shard, atomic_json, file_identity, read_header, sha256_file

QUANT = Path(t.__file__).resolve().parents[1]
SOURCE = QUANT.parent / 'rust/crates/cuteafd-daemon/src/families/muse_spark/fixtures/model.safetensors'


def writer(tmp_path):
    output = tmp_path / 'output'
    output.mkdir()
    identity = dict(family='ergo', source_repo=t.SOURCE_REPO, source_revision=t.SOURCE_REVISION,
                    calibration='local-transfer-test')
    label = 'layer-001-experts-000-008'
    group = dict(complete=True, shards=[], specs={'shared': {}}, sizes={'shared': {}})
    for i, tensor in enumerate(('model.language_model.norm.weight', 'model.language_model.layers.0.input_layernorm.weight'), 1):
        name = f'shared-{label}-{i:04}.safetensors'
        target = output / name
        receipt = assemble_shard({tensor: (SOURCE, tensor)}, target)
        receipt.update(identity=dict(producer=identity, group=label, kind='shared'), tensors=[tensor])
        atomic_json(str(target) + '.receipt.json', receipt)
        group['shards'].append(dict(filename=name, kind='shared', names=[tensor], receipt=receipt))
        row = read_header(target)[0][tensor]
        group['specs']['shared'][tensor] = [row['dtype'], row['shape']]
        group['sizes']['shared'][tensor] = row['data_offsets'][1]
    state = dict(groups={label: group})
    state_path = output / 'direct-write-state.json'
    atomic_json(state_path, state)
    return SimpleNamespace(output=output, state=state, state_path=state_path, identity=identity), label


@contextmanager
def loopback(action, checkout, root):
    command = t.peer_command(action, checkout.parent, root)
    command[command.index('python3')] = sys.executable
    with subprocess.Popen(command,
                          stdin=subprocess.PIPE, stdout=subprocess.PIPE) as p:
        try:
            yield p.stdin, p.stdout
            p.stdin.close()
            assert not p.stdout.read() and p.wait() == 0
        finally:
            if p.poll() is None:
                p.kill()


def test_transfer_restore_retire(tmp_path, monkeypatch):
    w, label = writer(tmp_path)
    root = tmp_path / 'stage'
    kw = dict(remote_checkout=QUANT, remote_root=root)
    monkeypatch.setattr(t, 'remote', loopback)
    manifest = t.manifest_for(w, label)
    seal = t.push_group(w, label, **kw)
    path = root / t.digest(w.identity) / label
    assert path.stat().st_mode & 0o077 == 0
    assert seal == t.digest(manifest) == t.push_group(w, label, **kw)
    for s in manifest['group']['shards']:
        assert not (w.output / s['filename']).exists()
        assert sha256_file(path / s['filename']) == s['receipt']['sha256']
    old_state = deepcopy(w.state)
    t.restore_groups(w, **kw)
    # Emulate a crash before the final writer-state commit, including one lost
    # file. The next request only transfers the missing shard from the original seal.
    w.state = old_state
    (w.output / manifest['group']['shards'][1]['filename']).unlink()
    t.restore_groups(w, **kw)
    for s in w.state['groups'][label]['shards']:
        assert file_identity(w.output / s['filename']) == s['receipt']['file_identity']
        assert sha256_file(w.output / s['filename']) == s['receipt']['sha256']
    new_output = tmp_path / 'raptor-output'
    new_output.mkdir()
    dest = SimpleNamespace(identity=w.identity, output=new_output, state={'groups': {}}, state_path=new_output / 'state')
    t.assemble(dest, root)
    t.assemble(dest, root)
    files = {s['filename']: dict(sha256=s['receipt']['sha256'], hub_oid=s['receipt']['sha256'],
                                bytes=s['receipt']['file_identity']['bytes']) for s in manifest['group']['shards']}
    publication = dict(schema='cuteafd-ergo-publication-complete-v1', status='passed',
                       identity=w.identity, repo_id=t.TARGET_REPO, revision='b' * 40,
                       files=files, manifest_sha256=t.manifest_digest(files))
    placed = dict(schema='cuteafd-ergo-handoff-complete-v2', status='passed', one_fabric_copy_per_file=True,
                  identity={k: publication[k] for k in ('repo_id', 'revision', 'manifest_sha256')})
    with pytest.raises(ValueError, match='matching Ergo publication and verified placement required'):
        t.clean_groups(root, publication, dict(placed, status='failed'))
    original_unlink = Path.unlink
    last = next(reversed(files))
    def interrupted_unlink(target, *args, **kwargs):
        if target == path / last:
            raise OSError('simulated interrupted retirement')
        return original_unlink(target, *args, **kwargs)
    with monkeypatch.context() as temporary:
        temporary.setattr(Path, 'unlink', interrupted_unlink)
        with pytest.raises(OSError, match='interrupted retirement'):
            t.clean_groups(root, publication, placed)
    assert (path / last).exists() and not (path / next(iter(files))).exists()
    t.clean_groups(root, publication, placed)
    t.clean_groups(root, publication, placed)
    assert {p.name for p in path.iterdir()} == {'group.json','ack.json'}
    assert all((new_output / n).exists() and (w.output / n).exists() for n in files)


@pytest.mark.parametrize('failure,error,message', [
    ('truncated', EOFError, 'interrupted sealed shard transfer'),
    ('wrong-bytes', ValueError, 'received shard SHA256 differs'),
    ('wrong-header', ValueError, 'transferred safetensors header differs'),
])
def test_unacknowledged_group_survives(tmp_path, failure, error, message):
    w, label = writer(tmp_path)
    manifest = t.manifest_for(w, label)
    files = [w.output / s['filename'] for s in manifest['group']['shards']]
    data = b''.join(p.read_bytes() for p in files)
    if failure == 'truncated':
        data = data[:-1]
    elif failure == 'wrong-bytes':
        data = data[:-1] + bytes([data[-1] ^ 1])
    else:
        # Preserve the original bytes and SHA but declare a different tensor dtype.
        manifest['group']['specs']['shared'][manifest['group']['shards'][0]['names'][0]][0] = 'I64'
    root = tmp_path / 'stage'
    stream = BytesIO(t.canonical(manifest).encode() + b'\n' + data)
    # Interrupted atomic_json(stamp/ack) leaves this bounded temporary.
    run = t.private(t.private(root) / t.digest(w.identity))
    temp = t.private(run / ('.' + label + '.partial'))
    (temp / '.json-12ab34cd').write_bytes(b'interrupted atomic JSON')
    with pytest.raises(error, match=message):
        t.receive(root, stream, BytesIO())
    run = root / t.digest(w.identity)
    assert not (run / label).exists() and not (run / ('.' + label + '.partial')).exists()
    assert all(path.exists() for path in files)
    # The lock inode persists for all contenders; the failed receive released its flock.
    with (run / (label + '.lock')).open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    different = deepcopy(manifest)
    different['group']['shards'][0]['receipt']['sha256'] = 'a' * 64
    with pytest.raises(ValueError, match='interrupted group belongs to a different seal'):
        t.receive(root, BytesIO(t.canonical(different).encode() + b'\n'), BytesIO())
    if failure != 'wrong-header':
        stream = BytesIO(t.canonical(manifest).encode() + b'\n' + b''.join(p.read_bytes() for p in files))
        t.receive(root, stream, BytesIO())
        assert t.verified(run / label, manifest)['manifest'] == t.digest(manifest)
        assert not (run / ('.' + label + '.pending.json')).exists()


def test_no_copy_preflight_rejects_cross_device(tmp_path):
    disks = {'hosts': [dict(host='maxq', disks=[dict(primary=True, healthy=True, path='/proc')])]}
    with pytest.raises(ValueError, match='adoption filesystem'):
        handoff.check_adoption(tmp_path, tmp_path, tmp_path/'stage', disks, 'maxq')


def test_replaced_staged_file_prevents_source_retirement(tmp_path, monkeypatch):
    w, label = writer(tmp_path)
    root = tmp_path / 'stage'
    kw = dict(remote_checkout=QUANT, remote_root=root)

    @contextmanager
    def lost_ack(*args):
        with loopback(*args) as connection:
            yield connection
        if args[0] == 'receive':
            raise ConnectionError('simulated disconnect after receiver committed')

    monkeypatch.setattr(t, 'remote', lost_ack)
    with pytest.raises(ConnectionError):
        t.push_group(w, label, **kw)
    first = w.state['groups'][label]['shards'][0]['filename']
    assert (w.output / first).is_file()
    staged = root / t.digest(w.identity) / label / first
    staged.write_bytes(b'changed')
    monkeypatch.setattr(t, 'remote', loopback)
    with pytest.raises(ValueError, match='missing or oversized transfer control message'):
        t.push_group(w, label, **kw)
    with pytest.raises(ValueError, match='durable group shard changed'):
        t.verified(staged.parent, t.manifest_for(w, label))
    assert (w.output / first).is_file()


def test_rebind_source_requires_matching_immutable_alias(tmp_path):
    snapshot = tmp_path / ('models--' + t.SOURCE_REPO.replace('/', '--')) / 'snapshots' / t.SOURCE_REVISION
    blob = snapshot.parent.parent / 'blobs' / sha256_file(SOURCE)
    blob.parent.mkdir(parents=True)
    blob.write_bytes(SOURCE.read_bytes())
    snapshot.mkdir(parents=True)
    filename, name = 'model-00001-of-00065.safetensors', 'model.language_model.norm.weight'
    path = snapshot / filename
    path.symlink_to('../../blobs/' + blob.name)
    w = SimpleNamespace(source=snapshot, source_inventory={'locations': {name: dict(shard=filename, source_name=name)}})
    shard = dict(receipt=dict(file_identity=file_identity(blob), original_tensor_proofs={name: dict(source_name=name,
                       source_path='/producer/old-path', source_file_identity={'bytes': blob.stat().st_size})}))
    good = dict(source_oids={filename: blob.name})
    rebound = t.rebound(w, good, shard, blob)
    assert rebound['original_tensor_proofs'][name]['source_file_identity'] == file_identity(blob)
    with pytest.raises(ValueError, match='across hosts'):
        t.rebound(w, dict(source_oids={filename: 'a' * 64}), shard, blob)


@pytest.mark.parametrize('legacy', [False, True])
def test_refetch_after_completed_restore_uses_original_producer_seal(tmp_path, monkeypatch, legacy):
    w, label = writer(tmp_path)
    root = tmp_path / 'stage'
    kw = dict(remote_checkout=QUANT, remote_root=root)
    monkeypatch.setattr(t, 'remote', loopback)
    seal = t.push_group(w, label, **kw)
    t.restore_groups(w, **kw)
    w.state = json.loads(w.state_path.read_bytes())
    recorded = w.output / '.transfer-manifests' / (label + '.json')
    if legacy:
        recorded.unlink()  # A v1 writer persisted only its rebound inode receipts.
    shard = w.state['groups'][label]['shards'][0]
    unaffected = w.output / w.state['groups'][label]['shards'][1]['filename']
    before = file_identity(unaffected)
    target = w.output / shard['filename']
    target.unlink()
    t.restore_groups(w, **kw)
    assert sha256_file(target) == shard['receipt']['sha256']
    assert file_identity(unaffected) == before
    assert t.digest(json.loads(recorded.read_bytes())) == seal

    @contextmanager
    def lose_repush_ack(*args):
        with loopback(*args) as connection:
            yield connection
        if args[0] == 'receive':
            raise ConnectionError('lost repush acknowledgement')

    monkeypatch.setattr(t, 'remote', lose_repush_ack)
    with pytest.raises(ConnectionError):
        t.push_group(w, label, **kw)
    assert target.exists() and file_identity(unaffected) == before
    monkeypatch.setattr(t, 'remote', loopback)
    assert t.push_group(w, label, **kw) == seal
    t.restore_groups(w, **kw)
    assert sha256_file(target) == shard['receipt']['sha256']

def test_legacy_restore_refuses_changed_producer_content(tmp_path, monkeypatch):
    w, label = writer(tmp_path)
    kw = dict(remote_checkout=QUANT, remote_root=tmp_path / 'stage')
    monkeypatch.setattr(t, 'remote', loopback)
    t.push_group(w, label, **kw)
    t.restore_groups(w, **kw)
    (w.output / '.transfer-manifests' / (label + '.json')).unlink()
    shard = w.state['groups'][label]['shards'][0]
    target = w.output / shard['filename']
    shard['receipt']['sha256'] = 'f' * 64
    with pytest.raises(ValueError, match='original producer seal'):
        t.push_group(w, label, **kw)
    assert target.exists()

@pytest.mark.parametrize('field, message', [
    ('path', 'invalid sealed shard receipt'), ('duplicate', 'invalid sealed shard receipt'),
    ('digest', 'invalid sealed shard receipt'), ('producer', 'invalid sealed shard receipt'),
    ('unfinished', 'invalid Ergo producer or incomplete group'),
])
def test_invalid_manifest_is_rejected(tmp_path, field, message):
    w, label = writer(tmp_path)
    manifest = t.manifest_for(w, label)
    group = manifest['group']
    shard = group['shards'][0]
    if field == 'path':
        shard['filename'] = '../' + shard['filename']
    elif field == 'duplicate':
        group['shards'].append(shard)
    elif field == 'digest':
        shard['receipt']['sha256'] = 'not-a-digest'
    elif field == 'producer':
        shard['receipt']['identity']['producer'] = {'family': 'other'}
    else:
        group['complete'] = False
    with pytest.raises(ValueError, match=message):
        t.validate_manifest(manifest)


def test_restore_checks_received_bytes_and_clears_partials(tmp_path, monkeypatch):
    w, label = writer(tmp_path)
    root = tmp_path / 'stage'
    kw = dict(remote_checkout=QUANT, remote_root=root)
    monkeypatch.setattr(t, 'remote', loopback)
    t.push_group(w, label, **kw)
    shard = w.state['groups'][label]['shards'][0]
    target = w.output / shard['filename']
    staged = root / t.digest(w.identity) / label / shard['filename']
    original = staged.read_bytes()
    st = staged.stat()
    def replace_payload(content):
        staged.write_bytes(content)
        os.utime(staged, ns=(st.st_atime_ns, st.st_mtime_ns))
    replace_payload(original[:-1] + bytes([original[-1] ^ 1]))
    partial = target.with_suffix('.restore-partial')
    partial.write_bytes(b'interrupted transfer')
    with pytest.raises(ValueError, match='received shard SHA256 differs'):
        t.restore_groups(w, **kw)
    assert not target.exists() and not partial.exists()
    replace_payload(original)
    t.restore_groups(w, **kw)
    assert target.read_bytes() == original and not partial.exists()


def test_original_source_proof_survives_remote_assembly_and_repush(tmp_path, monkeypatch):
    from mc_package import write_shard

    source_name = 'model.language_model.norm.weight'
    source_file = 'model-00001-of-00065.safetensors'
    oid = sha256_file(SOURCE)
    locations = {'locations': {source_name: dict(shard=source_file, source_name=source_name)}}
    identity = dict(family='ergo', source_repo=t.SOURCE_REPO, source_revision=t.SOURCE_REVISION)
    def host(name):
        base = tmp_path / name
        model = base / ('models--' + t.SOURCE_REPO.replace('/', '--'))
        blob = model / 'blobs' / oid
        blob.parent.mkdir(parents=True)
        blob.write_bytes(SOURCE.read_bytes())
        snapshot = model / 'snapshots' / t.SOURCE_REVISION
        snapshot.mkdir(parents=True)
        (snapshot / source_file).symlink_to('../../blobs/' + oid)
        output = base / 'output'
        output.mkdir()
        return SimpleNamespace(identity=identity, source=snapshot, source_inventory=locations,
                               state={'groups': {}}, output=output, state_path=output/'direct-write-state.json')

    sender, dest = host('sender'), host('destination')
    label = 'outer'
    filename = 'original-outer-0001.safetensors'
    receipt = write_shard(sender.output, filename, {source_name: (sender.source / source_file, source_name)},
                          dict(producer=identity, group=label, kind='original'), prove_original=True)
    shard = dict(filename=filename, kind='original', names=[source_name], receipt=receipt)
    row = read_header(sender.output / filename)[0][source_name]
    sender.state['groups'][label] = dict(complete=True, shards=[shard],
        specs={'original': {source_name: [row['dtype'], row['shape']]}},
        sizes={'original': {source_name: row['data_offsets'][1]}})
    monkeypatch.setattr(t, 'remote', loopback)
    kw = dict(remote_checkout=QUANT, remote_root=tmp_path/'stage')
    seal = t.push_group(sender, label, **kw)
    t.assemble(dest, kw['remote_root'])
    rebound = dest.state['groups'][label]['shards'][0]['receipt']['original_tensor_proofs'][source_name]
    proof = receipt['original_tensor_proofs'][source_name]
    assert rebound['sha256'] == proof['sha256']
    assert rebound['source_file_identity'] == file_identity(dest.source / source_file)
    assert rebound['source_path'] != proof['source_path']
    assert t.push_group(dest, label, **kw) == seal
    t.restore_groups(dest, **kw)
    assert sha256_file(dest.output / filename) == receipt['sha256']


@pytest.mark.parametrize('attempt', ('same', 'other-pending', 'other-stamp'))
def test_hard_killed_receiver_replays_only_its_original_seal(tmp_path, attempt):
    w, label = writer(tmp_path)
    manifest = t.manifest_for(w, label)
    root = t.private(tmp_path / 'stage')
    run = t.private(root / t.digest(w.identity))
    partial = t.private(run / ('.' + label + '.partial'))
    first = manifest['group']['shards'][0]['filename']
    original = (w.output / first).read_bytes()
    t.atomic_json(partial / 'group.json', manifest)
    t.atomic_json(run / ('.' + label + '.pending.json'), t.digest(manifest))
    (partial / first).write_bytes(original[:len(original)//2])
    payload = b''.join((w.output / s['filename']).read_bytes() for s in manifest['group']['shards'])
    other = deepcopy(manifest)
    other['group']['shards'][0]['receipt']['sha256'] = 'b'*64
    if attempt == 'other-pending':
        incoming = other
    elif attempt == 'other-stamp':
        # A matching pending seal alone cannot authorize replacement of the older stamp.
        t.atomic_json(run / ('.' + label + '.pending.json'), t.digest(other))
        incoming = other
    else:
        incoming = manifest
    stream = BytesIO(t.canonical(incoming).encode() + b'\n' + payload)
    if attempt != 'same':
        with pytest.raises(ValueError, match='interrupted group belongs to a different seal'):
            t.receive(root, stream, BytesIO())
        assert not (run / label).exists() and (partial / first).read_bytes() == original[:len(original)//2]
        return
    t.receive(root, stream, BytesIO())
    assert t.verified(run / label, manifest)['manifest'] == t.digest(manifest)
    assert (run / label / first).read_bytes() == original
    assert not partial.exists() and not (run / ('.' + label + '.pending.json')).exists()


def test_checked_receiver_rejects_stale_dirty_and_untracked_worktree(tmp_path):
    checkout = tmp_path / 'receiver'
    subprocess.run(['git', 'init', '-q', str(checkout)], check=True)
    def git(*args):
        return subprocess.check_output(['git', '-C', str(checkout), *args], text=True).strip()
    recipe = checkout / 'recipe.py'
    recipe.write_bytes((Path(t.__file__).parent / 'recipe.py').read_bytes())
    git('add', 'recipe.py')
    git('-c', 'user.name=Test', '-c', 'user.email=test@localhost', 'commit', '-qm', 'Import actual receiver recipe')
    revision = git('rev-parse', 'HEAD')
    def attempt(expected):
        return subprocess.run(t.checked_receiver(checkout, expected, ['printf', 'ready']),
                              capture_output=True, text=True)
    assert attempt(revision).stdout == 'ready'
    assert attempt(revision[::-1]).returncode != 0
    recipe.write_text(recipe.read_text() + '\n')
    assert attempt(revision).returncode != 0
    git('restore', 'recipe.py')
    (checkout / 'foreign').touch()
    assert attempt(revision).returncode != 0 and not attempt(revision).stdout
