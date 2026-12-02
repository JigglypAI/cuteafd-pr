"""Exercise sender, receiver, interrupted restores and gated retirement on loopback pipes."""
from contextlib import contextmanager
from copy import deepcopy
from io import BytesIO
import json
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
    env = dict(os.environ, PYTHONPATH=str(checkout))
    with subprocess.Popen([sys.executable, '-m', 'ergo.transfer', action, root], env=env,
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
    with pytest.raises(ValueError):
        t.clean_groups(root, publication, dict(placed, status='failed'))
    t.clean_groups(root, publication, placed)
    t.clean_groups(root, publication, placed)
    assert {p.name for p in path.iterdir()} == {'group.json','ack.json'}
    assert all((new_output / n).exists() and (w.output / n).exists() for n in files)


@pytest.mark.parametrize('failure', ['truncated', 'wrong-bytes', 'wrong-header'])
def test_unacknowledged_group_survives(tmp_path, failure):
    w, label = writer(tmp_path)
    manifest = t.manifest_for(w, label)
    files = [w.output / s['filename'] for s in manifest['group']['shards']]
    data = b''.join(p.read_bytes() for p in files)
    if failure == 'truncated':
        data = data[:-1]
    elif failure == 'wrong-bytes':
        data = data[:-1] + bytes([data[-1] ^ 1])
    else:
        manifest['group']['specs']['shared'][manifest['group']['shards'][0]['names'][0]][0] = 'I64'
    root = tmp_path / 'stage'
    stream = BytesIO(t.canonical(manifest).encode() + b'\n' + data)
    with pytest.raises((EOFError, ValueError)):
        t.receive(root, stream, BytesIO())
    assert not (root / t.digest(w.identity) / label).exists()
    assert all(path.exists() for path in files)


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
        raise ConnectionError('simulated disconnect after receiver committed')

    monkeypatch.setattr(t, 'remote', lost_ack)
    with pytest.raises(ConnectionError):
        t.push_group(w, label, **kw)
    first = w.state['groups'][label]['shards'][0]['filename']
    assert (w.output / first).is_file()
    staged = root / t.digest(w.identity) / label / first
    staged.write_bytes(b'changed')
    monkeypatch.setattr(t, 'remote', loopback)
    with pytest.raises(ValueError):
        t.push_group(w, label, **kw)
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
    shard = dict(receipt=dict(original_tensor_proofs={name: dict(source_name=name,
                       source_path='/producer/old-path', source_file_identity={'bytes': blob.stat().st_size})}))
    good = dict(source_oids={filename: blob.name})
    rebound = t.rebound(w, good, shard, blob)
    assert rebound['original_tensor_proofs'][name]['source_file_identity'] == file_identity(blob)
    with pytest.raises(ValueError, match='across hosts'):
        t.rebound(w, dict(source_oids={filename: 'a' * 64}), shard, blob)
