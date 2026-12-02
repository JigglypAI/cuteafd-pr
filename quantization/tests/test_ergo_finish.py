"""CPU receipts for the complete Ergo finalization and detached lifecycle gates."""
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ergo import finish, finish_job, recipe, transfer
from kimi_k3.uniform_k2.storage import atomic_json
from panel_corpus import V3_PANEL


def encoded(root):
    identity = dict(source_revision=recipe.SOURCE_REVISION)
    key = transfer.digest(identity)
    atomic_json(root / 'identity.json', identity)
    atomic_json(root / 'frontier.json', dict(phase='encoded', stage=None, retire=[], next_layer=64, identity_sha256=key))
    atomic_json(root / 'encoding-complete.json', dict(status='passed', source_revision=recipe.SOURCE_REVISION,
                                                      layers=64, encode_operations=32770, identity_sha256=key))
    atomic_json(root / 'attempt.json', dict(status='closed', identity_sha256=key))
    (root / 'stages').mkdir()
    return identity


def test_complete_frontier_required_after_producer_stops(tmp_path, monkeypatch):
    identity = encoded(tmp_path)
    monkeypatch.setattr(finish_job, 'producer_state', lambda _: 'stopped')
    finish_job.wait(tmp_path, 'producer.service')
    (tmp_path/'stages'/'bank').touch()
    with pytest.raises(ValueError, match='activation'):
        finish_job.wait(tmp_path, 'producer.service')
    (tmp_path/'stages'/'bank').unlink()
    atomic_json(tmp_path/'attempt.json', dict(status='running', identity_sha256=transfer.digest(identity)))
    with pytest.raises(ValueError, match='closed'):
        finish_job.wait(tmp_path, 'producer.service')


def k4():
    return dict(module='layers.1.feed_forward.experts.0.up_proj', bits=4, heldout_passed=True,
                heldout_bar=.01, heldout_nmse=.003, heldout_rows=91, hessian_rows=1024,
                effective_bits_per_weight=4.01, natural_rows=1002, augmented_rows=15,
                identity_rows=7, effective_rows=1024, augmented_rank_counts=[10,5,0,0,0,0,0,0],
                selection_xxh3_128='f'*32)


@pytest.mark.parametrize('change', [dict(heldout_nmse=float('nan')), dict(heldout_nmse=.01001),
                                    dict(heldout_rows=0), dict(augmented_rows=16),
                                    dict(selection_xxh3_128=''), dict(effective_bits_per_weight=float('inf'))])
def test_metric_rejects_broken_gate_or_recovery(change):
    row = k4()
    finish.check_metric(row)
    with pytest.raises(ValueError):
        finish.check_metric(row | change)


def test_down_evidence_requires_native_norm_and_measured_raw_error():
    routed = k4() | dict(module='layers.1.feed_forward.experts.0.down_proj',
                         heldout_objective=recipe.DOWN_GATE, heldout_raw_nmse=.02,
                         hessian_route_gamma=True, hessian_row_weight=recipe.DOWN_SENSITIVITY)
    shared = dict(module='layers.1.feed_forward.shared_down_proj', bits=8,
                  heldout_passed=True, heldout_bar=.0001, heldout_nmse=.00001, heldout_rows=128,
                  hessian_rows=1024, effective_bits_per_weight=8.01, heldout_raw_nmse=.00021,
                  heldout_objective='native-shared-post-rmsnorm', hessian_objective='unit-route-inverse-native-rms')
    for row, evidence in ((routed, 'hessian_route_gamma'), (shared, 'hessian_objective')):
        finish.check_metric(row)
        for change in ({evidence: None}, {'heldout_raw_nmse': float('nan')}, {'heldout_objective': 'raw'}):
            with pytest.raises(ValueError, match='normalization evidence'):
                finish.check_metric(row | change)


def test_expected_inventory_requires_correct_width_and_layer(tmp_path, monkeypatch):
    monkeypatch.setattr(finish, 'BLOCKS', ['outer'])
    monkeypatch.setattr(finish, 'projections', lambda _: ({'output': {}}, {}))
    source = SimpleNamespace(block=lambda _: {}, audit={'encode_operations': 2})
    path = tmp_path/'metrics/outer.json'
    original = [dict(module='output', bits=bits, heldout_passed=True, heldout_rows=3, hessian_rows=10,
                     heldout_nmse=0.0, heldout_bar=finish.BARS[bits], effective_bits_per_weight=bits+.01)
                for bits in [6,8]]
    atomic_json(path, original)
    assert finish.metric_rows(tmp_path, source) == original
    for bad in (original[:-1], original + original[:1], [original[0] | {'module': 'layer'}, original[1]]):
        atomic_json(path, bad)
        with pytest.raises(ValueError, match='inventory'):
            finish.metric_rows(tmp_path, source)


def test_package_assets_record_measured_recipe(tmp_path):
    identity = dict(dataset={'repo_id': V3_PANEL.repo_id, 'revision': V3_PANEL.revision},
                    components={k: {'tokens': n} for n, k in enumerate(V3_PANEL.components, 1)},
                    component_order=list(V3_PANEL.components))
    audit = {'indexed_payload_bytes': dict.fromkeys(('original','k8-compact','k6-compact'), 42)}
    a = finish.assets(tmp_path, [k4()], audit, identity)
    assert a['.gitattributes'].read_bytes() == finish.LFS_ATTRIBUTES
    assert 'amazon-ergo-open-weight-license' in a['README.md'].read_text()
    assert 'long_context 3' in a['README.md'].read_text()
    assert 'natural_rows' in a['per-module-errors.csv'].read_text()
    with pytest.raises(ValueError, match='pinned recipe'):
        finish.assets(tmp_path, [k4()], audit, identity | {'dataset': dict(repo_id='wrong',revision='wrong')})


def test_detached_launch_forwards_explicit_maxq_paths_and_no_gpu(tmp_path, monkeypatch):
    argv = ['finish_job', 'launch', '--producer-unit', 'peerswarm-job-123.service',
            '--adoption-root', str(finish.ADOPTION_ROOT), '--producer-identity', '4' * 64,
            '--attestation-sha256', 'a' * 64]
    for key in ('root', 'snapshot', 'remote-root', 'remote-checkout', 'maxq-checkout', 'producer-checkout', 'producer-attestation'):
        argv.extend(['--' + key, str(tmp_path/key)])
    called = []
    monkeypatch.setattr(sys, 'argv', argv)
    monkeypatch.setattr(subprocess, 'run', lambda x, **kwargs: called.append(x))
    finish_job.main()
    cmd, = called
    assert cmd[:3] == ['peerswarm','job','run']
    assert cmd[cmd.index('--host')+1] == 'maxq'
    assert cmd[cmd.index('--producer-identity')+1] == '4' * 64
    assert cmd[cmd.index('--attestation-sha256')+1] == 'a' * 64
    assert cmd[cmd.index('--producer-attestation')+1] == str(tmp_path / 'producer-attestation')
    assert 'CUDA_VISIBLE_DEVICES=' in cmd and '--locks' not in cmd
    assert 'ergo.finish_job' in cmd and 'peerswarm-job-123.service' in cmd and '--notify-master' in cmd


def test_remote_cleanup_requires_positive_ack(monkeypatch, tmp_path):
    identity = dict(repo_id=recipe.TARGET_REPO, revision='b'*40, manifest_sha256='c'*64)
    published = dict(identity, schema='test', status='passed', identity={'schema':'test'},
                     files={'a': dict(sha256='f'*64, bytes=2, hub_oid='f'*64, path='private')})
    real_run = subprocess.run
    def remote(cmd, input=None, **kwargs):
        if cmd[0] != 'ssh':
            return real_run(cmd, input=input, **kwargs)
        assert 'StrictHostKeyChecking=yes' in cmd[3] or '-oStrictHostKeyChecking=yes' in cmd
        assert b'private' not in input
        return SimpleNamespace(returncode=0, stdout=b'{}')
    monkeypatch.setattr(subprocess, 'run', remote)
    with pytest.raises(ValueError, match='retirement'):
        finish_job.retire_received(tmp_path, tmp_path, published, {})


def test_wait_progress_uses_sealed_layer_timings(tmp_path):
    atomic_json(tmp_path/'frontier.json', dict(next_layer=2, phase='layers'))
    for i, elapsed in enumerate([300, 1800]):
        atomic_json(tmp_path/'timing'/f'layer-{i:03}.json',
                    dict(elapsed_seconds=elapsed, encode_operations=8 if i == 0 else 520,
                         completed_at='2026-12-02T00:00:00+00:00'))
    report = finish_job.progress(tmp_path, 'numerics.service')
    assert report['completed_layer_encodes'] == 528
    assert report['remaining_decoder_seconds_at_median_moe_time'] == 62 * 1800
    assert report['decoder_eta_asia_taipei'] == '2026-12-03T15:00:00+08:00'


def test_lifecycle_retries_after_placement_before_cleanup(tmp_path, monkeypatch):
    identity = encoded(tmp_path)
    root = tmp_path
    adoption = tmp_path/'import-sources'/'ergo-mc-192'
    publication = adoption/'publication'
    publication.mkdir(parents=True)
    receipts, output = root/'finish', adoption/'package'
    monkeypatch.setattr(finish_job, 'ADOPTION_ROOT', adoption)
    placed_id = dict(repo_id=recipe.TARGET_REPO, revision='1'*40, manifest_sha256=transfer.manifest_digest({}))
    args = SimpleNamespace(root=root, adoption_root=adoption, snapshot=root/'source', remote_checkout=root/'remote',
                           remote_root=root/'stage', token_file=root/'secret', producer_unit='test.service',
                           producer_identity=transfer.digest(identity), producer_checkout=tmp_path,
                           producer_attestation=tmp_path/'proof', attestation_sha256='a'*64)
    args.token_file.write_text('local mock credential\n')
    events = []
    monkeypatch.setattr(finish_job.provenance, 'verify', lambda *args: None)
    monkeypatch.setattr(finish_job.socket, 'gethostname', lambda: 'maxq')
    monkeypatch.setattr(finish_job, 'producer_state', lambda _: 'stopped')

    def prepare(*args):
        events.append('finish')
        output.mkdir()
        atomic_json(output/'package-validation.json', {'test': 1})
        proof = dict(status='passed', repository=recipe.TARGET_REPO, source_identity_sha256=transfer.digest(identity),
                     output=str(output), plain_loader={'status':'passed'}, encode_operations=32770,
                     validation_sha256=finish.sha256_file(output/'package-validation.json'))
        for directory in (receipts, publication):
            atomic_json(directory/'numerical-complete.json', proof)

    def upload(command, stdin, env, **kwargs):
        first = not (publication/'publication-complete.json').exists()
        assert command[command.index('--root') + 1] == str(publication)
        assert command[command.index('--output') + 1] == str(output)
        assert env['CUDA_VISIBLE_DEVICES'] == '' and env['PYTHONNOUSERSITE'] == '1'
        assert env['PYTHONPATH'] == str(Path(finish.__file__).resolve().parents[1])
        assert '-s' in command and '-P' in command
        assert stdin.read() == (b'local mock credential\n' if first else b'')
        events.append('publish-verify')
        atomic_json(publication/'publication-complete.json', dict(placed_id, files={}))

    def place(*args, **kwargs):
        events.append('handoff')
        return {'identity':placed_id}

    def remote(*args):
        events.append('remote-cleanup')
        if events.count('remote-cleanup') == 1:
            raise ConnectionError('lost retirement acknowledgement')

    def local(*args, **kwargs):
        events.append('local-cleanup')
        receipt = {'identity':placed_id, 'status':'passed'}
        atomic_json(receipts/'handoff-cleanup-complete.json', receipt)
        return receipt

    monkeypatch.setattr(finish_job, 'finish', prepare)
    monkeypatch.setattr(finish_job.subprocess, 'run', upload)
    monkeypatch.setattr(finish_job, 'handoff', place)
    monkeypatch.setattr(finish_job, 'retire_received', remote)
    monkeypatch.setattr(finish_job, 'retire', local)
    with pytest.raises(ConnectionError):
        finish_job.lifecycle(args)
    assert not (receipts/'lifecycle-complete.json').exists() and 'local-cleanup' not in events
    assert finish_job.lifecycle(args) == finish_job.lifecycle(args) == placed_id
    assert events == ['finish','publish-verify','handoff','remote-cleanup',
                      'publish-verify','handoff','remote-cleanup','local-cleanup']


def test_no_publication_after_failed_numerics(tmp_path, monkeypatch):
    identity = encoded(tmp_path)
    args = SimpleNamespace(root=tmp_path, adoption_root=finish.ADOPTION_ROOT, snapshot=tmp_path/'source',
                           remote_checkout=tmp_path/'remote',
                           remote_root=tmp_path/'stage', producer_unit='test.service', producer_identity=transfer.digest(identity), producer_checkout=tmp_path,
                           producer_attestation=tmp_path/'proof', attestation_sha256='a'*64)
    monkeypatch.setattr(finish_job.provenance, 'verify', lambda *args: None)
    monkeypatch.setattr(finish_job.socket, 'gethostname', lambda: 'maxq')
    monkeypatch.setattr(finish_job, 'producer_state', lambda _: 'stopped')
    args.token_file = tmp_path / 'credential'
    args.token_file.touch(mode=0o600)
    def fail(*args):
        raise ValueError('incomplete model')
    monkeypatch.setattr(finish_job, 'finish', fail)
    monkeypatch.setattr(finish_job.subprocess, 'run', lambda *a, **kw: pytest.fail('attempted publish'))
    with pytest.raises(ValueError, match='incomplete model'):
        finish_job.lifecycle(args)


def test_adoption_claim_is_private_and_identity_bound(tmp_path):
    leaf = tmp_path / 'ergo-mc-192'
    finish.claim_adoption(leaf, tmp_path/'producer', {'run':1})
    assert leaf.stat().st_mode & 0o077 == 0
    finish.claim_adoption(leaf, tmp_path/'producer', {'run':1})
    with pytest.raises(ValueError, match='different production'):
        finish.claim_adoption(leaf, tmp_path/'producer', {'run':2})
    foreign = tmp_path/'foreign'
    foreign.mkdir(mode=0o700)
    (foreign/'existing').touch()
    with pytest.raises(ValueError, match='unowned'):
        finish.claim_adoption(foreign, tmp_path/'producer', {'run':1})


def test_adoption_preflight_is_readonly_and_requires_primary_device(tmp_path, monkeypatch):
    parent = tmp_path/'import-sources'
    parent.mkdir()
    path = parent/'ergo-mc-192'
    monkeypatch.setattr(finish, 'ADOPTION_ROOT', path)
    def disks(store):
        return {'hosts': [dict(host='maxq', disks=[dict(primary=True, healthy=True, path=store)])]}
    monkeypatch.setattr(finish, 'native', lambda *args: disks(tmp_path))
    finish.adoption_location(path, tmp_path/'producer', 'maxq')
    assert not path.exists()
    with pytest.raises(ValueError, match='task leaf'):
        finish.adoption_location(parent/'other', tmp_path/'producer', 'maxq')
    monkeypatch.setattr(finish, 'native', lambda *args: disks('/proc'))
    with pytest.raises(ValueError, match='adoption filesystem'):
        finish.adoption_location(path, tmp_path/'producer', 'maxq')
    assert not path.exists()


def test_reject_vendor_hub_before_token_read(monkeypatch):
    import huggingface_hub
    from ergo.publish import check_runtime
    monkeypatch.setattr(huggingface_hub, '__version__', '2.4.0')
    with pytest.raises(ValueError, match='qualified'):
        check_runtime()


def test_attestation_detects_writer_edits_untracked_files_and_wrong_frozen_identity(tmp_path):
    import hashlib
    import json
    from ergo import provenance

    checkout, root = tmp_path / 'checkout', tmp_path / 'run'
    checkout.mkdir()
    subprocess.run(['git', 'init', '-q', str(checkout)], check=True)
    source = Path(__file__).resolve().parents[2]
    for name in ('quantization/ergo/run.py', 'quantization/ergo/transfer.py',
                 'quantization/ergo/export.py', 'quantization/mc_package.py'):
        target = checkout / name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes((source / name).read_bytes())
    subprocess.run(['git', '-C', str(checkout), 'add', '.'], check=True)
    subprocess.run(['git', '-C', str(checkout), '-c', 'user.name=Test', '-c', 'user.email=test@localhost',
                    'commit', '-qm', 'Capture producer files'], check=True)
    rev = subprocess.check_output(['git', '-C', str(checkout), 'rev-parse', 'HEAD'], text=True).strip()
    identity = dict(extension=dict(sha256='c'*64), preflight_sha256='b'*64)
    atomic_json(root / 'identity.json', identity)
    key = transfer.digest(identity)
    manifest = tmp_path / 'attestation.json'
    manifest.write_text(json.dumps(provenance.capture(checkout, root, rev, key)))
    sha = hashlib.sha256(manifest.read_bytes()).hexdigest()
    provenance.verify(checkout, root, manifest, sha, key)
    with pytest.raises(ValueError, match='frozen producer'):
        provenance.verify(checkout, root, manifest, sha, 'd'*64)
    with pytest.raises(ValueError, match='finish descriptor'):
        provenance.verify(checkout, root, manifest, 'd'*64, key)
    extra = checkout / 'quantization/ergo/extra.py'
    extra.touch()
    with pytest.raises(ValueError, match='modified or untracked'):
        provenance.verify(checkout, root, manifest, sha, key)
    extra.unlink()
    with (checkout / 'quantization/ergo/export.py').open('a') as mutated:
        mutated.write('\n')
    with pytest.raises(ValueError, match='modified or untracked'):
        provenance.verify(checkout, root, manifest, sha, key)


def test_token_path_rejected_at_launch_and_checked_on_adoption_host(tmp_path, monkeypatch):
    argv = ['finish_job', 'launch', '--producer-unit', 'example.service', '--producer-identity', '4'*64,
            '--attestation-sha256', 'a'*64, '--adoption-root', str(finish.ADOPTION_ROOT),
            '--token-file', 'relative']
    for key in ('root', 'snapshot', 'remote-root', 'remote-checkout', 'maxq-checkout',
                'producer-checkout', 'producer-attestation'):
        argv.extend(['--'+key, str(tmp_path / key)])
    monkeypatch.setattr(sys, 'argv', argv)
    monkeypatch.setattr(subprocess, 'run', lambda *a, **kw: pytest.fail('scheduled with a relative credential'))
    with pytest.raises(SystemExit):
        finish_job.main()
    token = tmp_path / 'credential'
    token.touch(mode=0o600)
    assert finish_job.check_token_file(token).st_ino == token.stat().st_ino
    token.chmod(0o644)
    assert finish_job.check_token_file(token).st_ino == token.stat().st_ino
    alias = tmp_path / 'alias'
    alias.symlink_to(token)
    with pytest.raises(ValueError, match='host-local regular file'):
        finish_job.check_token_file(alias)
    with pytest.raises(ValueError, match='private file or directory'):
        finish_job.check_token_file(tmp_path)
