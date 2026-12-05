import fcntl
import shlex
import signal
import struct
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
SPEC = importlib.util.spec_from_file_location('golden_run', ROOT / 'scripts/bench/golden-run.py')
golden = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(golden)
COMPARE = ROOT / 'scripts/bench/compare-logits.py'
CSPEC = importlib.util.spec_from_file_location('compare_logits', COMPARE)
compare = importlib.util.module_from_spec(CSPEC)
CSPEC.loader.exec_module(compare)
IMAGE = 'sha256:' + 'ab' * 32

STUB_DOCKER = r'''#!/usr/bin/env python3
import json, os, sys, time
from pathlib import Path
state = Path(os.environ['STUB_DOCKER_STATE'])
names = json.loads(state.read_text()) if state.exists() else {}
with open(os.environ['STUB_DOCKER_LOG'], 'a') as log:
    log.write(json.dumps(sys.argv[1:]) + '\n')
args = sys.argv[1:]
def save():
    state.write_text(json.dumps(names))
host = os.environ.get('STUB_HOST', 'raptor')
def find(name):
    return next((i for i, n in names.items() if n['name'] == name or i == name), None)
def images():
    path = os.environ.get('STUB_DOCKER_IMAGES')
    return json.loads(Path(path).read_text()) if path and Path(path).exists() else {}
def image(ref):
    table = images().get(host) or images().get('*')
    if table is None:  # no per-host table: every image exists with one common identity
        return {'id': ref, 'layers': ['sha256:default']}
    return table.get(ref) or next((entry for entry in table.values() if entry.get('id') == ref), None)
if args[:2] == ['image', 'inspect']:
    if args[2] == '-f':
        ref = args[4]
        if 'toolchain.hash' in args[3]:
            print(os.environ.get('STUB_TOOLCHAIN', 'tc1')); sys.exit(0)
        if '.RootFS.Layers' in args[3]:
            entry = image(ref)
            if not entry:
                sys.exit(1)
            print(json.dumps(entry.get('layers', []))); sys.exit(0)
        entry = image(ref)
        print(entry['id'] if entry else ref); sys.exit(0)
    print(json.dumps([{'Id': args[2], 'RepoTags': ['cuteafd-coordinator-dev:test']}])); sys.exit(0)
if args[:2] == ['image', 'ls']:
    table = images().get(host) or images().get('*') or {}
    print('\n'.join(entry['id'] for entry in table.values())); sys.exit(0)
if args[:2] == ['container', 'inspect']:
    sys.exit(0 if find(args[2]) else 1)
if args[:1] == ['logs']:
    ident = find(args[-1])
    print(names[ident].get('log', '') if ident else ''); sys.exit(0 if ident else 1)
if args[:2] == ['inspect', '-f']:
    ident = find(args[-1])
    if not ident:
        sys.exit(1)
    if '.State.Running' in args[2]:
        print('true' if names[ident].get('running') else 'false')
    elif 'index .Config.Labels' in args[2]:
        print(names[ident]['labels'].get('cuteafd.golden-run', ''))
    else:
        print(json.dumps(names[ident]['labels']))
    sys.exit(0)
if args[:2] == ['run', '-d']:
    name = args[args.index('--name') + 1]
    key, _, value = args[args.index('--label') + 1].partition('=')
    fail = os.environ.get('STUB_WORKER_FAIL') == host
    log = 'expert worker loading\n' + ('error: CUDA context creation failed NV_ERR_NO_MEMORY\n' if fail else
                                        'INFO native worker bootstrap ready rank=0\n'
                                        'WARN native RoCE peer removed error=native RoCE peer closed\n')
    if os.environ.get('STUB_WORKER_SLOW') == host:
        log = 'expert worker loading\n'
    names['id-' + name] = {'name': name, 'labels': {key: value}, 'log': log, 'running': not fail}; save()
    print('id-' + name); sys.exit(0)
if args[:1] == ['ps']:
    if '-q' in args[1] or '-aq' in args:
        wanted = args[args.index('--filter') + 1].split('=', 1)[1].strip('^$')
        print('\n'.join(ident for ident, n in names.items() if n['name'] == wanted))
    else:
        print('\n'.join(n['name'] for n in names.values()))
    sys.exit(0)
if args[:1] == ['inspect']:
    print(json.dumps(names[args[-1]]['labels'])); sys.exit(0)
if args[:2] == ['rm', '-f']:
    names.pop(find(args[2]), None); save(); sys.exit(0)
if args[:1] == ['run'] and args[-1:] == ['--help']:
    print(os.environ['STUB_GOLDEN_HELP']); sys.exit(0)
if args[:1] == ['run'] and '--check-headers' in args:
    if os.environ.get('STUB_CHECK_HEADERS_CAPTURE'):
        Path(os.environ['STUB_CHECK_HEADERS_CAPTURE']).write_text(json.dumps(args))
    if os.environ.get('STUB_CHECK_HEADERS_ERR'):
        print(os.environ['STUB_CHECK_HEADERS_ERR'], file=sys.stderr)
    sys.exit(int(os.environ.get('STUB_CHECK_HEADERS_EXIT', '0')))
if args[:1] == ['run']:
    name = args[args.index('--name') + 1]
    labels = {}
    if '--label' in args:
        key, _, value = args[args.index('--label') + 1].partition('=')
        labels[key] = value
    ident = 'id-' + name
    names[ident] = {'name': name, 'labels': labels}; save()
    out = next(v.split(':')[0] for v in (args[i + 1] for i, a in enumerate(args) if a == '-v') if v.endswith(':/out'))
    env = dict(args[i + 1].split('=', 1) for i, a in enumerate(args) if a == '-e')
    print('GLM admission placement=attention ' + env.get('CUTEAFD_ATTENTION_PLACEMENT', 'auto'))
    print('prefill logits: 4 rows | mean NLL engine 1.0 | logits digest 00ff')
    if os.environ.get('STUB_RUN_OUTPUT'):
        print(os.environ['STUB_RUN_OUTPUT'])
    if os.environ.get('STUB_RUN_ENV'):
        Path(os.environ['STUB_RUN_ENV']).write_text(json.dumps(env))
    if os.environ.get('STUB_LOGITS'):
        Path(out, 'logits').mkdir(parents=True, exist_ok=True)
        Path(out, 'logits', 'logits.bin').write_bytes(Path(os.environ['STUB_LOGITS']).read_bytes())
    time.sleep(float(os.environ.get('STUB_RUN_SLEEP', '0')))
    code = int(os.environ.get('STUB_RUN_EXIT', '0'))
    if os.environ.get('STUB_LEAVE') != '1':
        names.pop(ident, None); save()
    sys.exit(code)
sys.exit(0)
'''


def write_slot(home, instance, slot='s1', tamper=False, variants=()):
    root = home / 'Developer/cuteafd/peerswarm.state/caches/builds' / f'wip-{instance}' / 'slots' / slot / 'coordinator'
    art = root / 'workspace/.cuteafd-wip'
    (art / 'fp8/fp8-glm').mkdir(parents=True)
    files = {'cuteafd': b'bin', 'libcuteafd_native.so': b'lib', 'PROGRAMS.json': b'{}'}
    for variant in variants:
        files[f'bin-variants/{variant}/cuteafd'] = b'variant-bin'
        files[f'lib-variants/{variant}/libcuteafd_native.so'] = b'variant-lib'
    for name, data in files.items():
        (art / name).parent.mkdir(parents=True, exist_ok=True)
        (art / name).write_bytes(data)
    sums = ''.join(f'{hashlib.sha256(d).hexdigest()}  {n}\n' for n, d in files.items()).encode()
    (art / 'ARTIFACT_SHA256SUMS').write_bytes(sums)
    (root / 'workspace/docker').mkdir(parents=True)
    (root / 'workspace/docker/release-entrypoint.sh').write_text('#!/bin/sh\nexec "$@"\n')
    (root / 'workspace/third_party/sparkinfer').mkdir(parents=True)
    (root / 'workspace/third_party/sparkinfer.lock.json').write_text('{}')
    (root / 'workspace/scripts/build').mkdir(parents=True)
    (root / 'workspace/scripts/build/verify-sparkinfer-source.py').write_text('print("verified")\n')
    (root / 'workspace/BUILD_IDENTITY.json').write_text(json.dumps({'commit': 'c0ffee', 'dirty': False}))
    source = b'abc  ./x\n'
    (root / 'SOURCE_SHA256SUMS').write_bytes(source)
    meta = json.dumps({'slot': slot, 'role': 'coordinator', 'wip_instance': instance, 'base_image': 'dev:tc',
                       'base_image_id': IMAGE, 'source_manifest_sha256': hashlib.sha256(source).hexdigest(),
                       'artifact_manifest_sha256': hashlib.sha256(sums).hexdigest()}).encode()
    (root / 'META.json').write_bytes(meta)
    (root / 'FINGERPRINT').write_text(hashlib.sha256(meta + (b'x' if tamper else b'')).hexdigest() + '\n')
    return root


@pytest.fixture
def env(tmp_path, monkeypatch):
    home = tmp_path / 'home'
    home.mkdir()
    bindir = tmp_path / 'bin'
    bindir.mkdir()
    (bindir / 'docker').write_text(STUB_DOCKER)
    (bindir / 'docker').chmod(0o755)
    hub = tmp_path / 'hub'
    snap = hub / 'models--org--model/snapshots/rev1'
    snap.mkdir(parents=True)
    (snap / 'config.json').write_text(json.dumps({'vocab_size': 8}))
    (hub / 'models--org--model/refs').mkdir()
    (hub / 'models--org--model/refs/main').write_text('rev1\n')
    locks = tmp_path / 'locks'
    locks.mkdir()
    monkeypatch.setenv('HOME', str(home))
    monkeypatch.setenv('PATH', f'{bindir}:{os.environ["PATH"]}')
    monkeypatch.setenv('STUB_DOCKER_STATE', str(tmp_path / 'docker-state.json'))
    monkeypatch.setenv('STUB_DOCKER_LOG', str(tmp_path / 'docker.log'))
    monkeypatch.setenv('CUTEAFD_HF_HUB', str(hub))
    monkeypatch.delenv('CUTEAFD_HW_LOCKS_HELD', raising=False)
    monkeypatch.delenv('CUTEAFD_HW_GATE_TICKETS', raising=False)
    monkeypatch.setattr(golden.hwlock, 'LOCK_DIR', locks)
    monkeypatch.setattr(golden.PowerSampler, '_loop', lambda self: None)
    monkeypatch.setattr(golden, 'POWER_STATE', tmp_path / 'no-powerd.json')
    monkeypatch.setenv('STUB_GOLDEN_HELP', CLI_HELP)
    return dict(home=home, tmp=tmp_path, locks=locks, log=tmp_path / 'docker.log', state=tmp_path / 'docker-state.json')


def docker_calls(env):
    return [json.loads(line) for line in env['log'].read_text().splitlines()] if env['log'].exists() else []


def runs(env):
    return [c for c in docker_calls(env)
            if c[:1] == ['run'] and c[-1:] != ['--help'] and '--check-headers' not in c]


def header_checks(env):
    return [c for c in docker_calls(env) if c[:1] == ['run'] and '--check-headers' in c]


BASE = ['--task', 'gr', '--family', 'glm', '--model', 'org/model']
GOLDEN = ['--', '--snapshot', '{snapshot}', '--device', '0', '--split-device', '1', '--skip-routed-experts', '--nll']


def test_minimax_golden_uses_shared_runner_subcommand():
    assert golden.golden_args('minimax', ['--snapshot', '{snapshot}', '--nll']) == [
        'minimax-golden', '--snapshot', '{snapshot}', '--nll']


def test_lfm3_golden_uses_shared_runner_subcommand():
    assert golden.golden_args('lfm3', ['--snapshot', '{snapshot}', '--golden', '/g', '--window', 'a00']) == [
        'lfm3-golden', '--snapshot', '{snapshot}', '--golden', '/g', '--window', 'a00']


@pytest.mark.parametrize('family,sub', sorted(golden.SUBCOMMANDS.items()))
def test_argv_per_family_passes_args_verbatim(family, sub):
    args = ['--snapshot', '{snapshot}', '--golden', '/g', '--resume-at', '100,256', '--save-logits', '{out}/l']
    built = golden.substitute(golden.golden_args(family, args), '/hf/hub/m')
    assert built == [sub, '--snapshot', '/hf/hub/m', '--golden', '/g', '--resume-at', '100,256', '--save-logits', '/out/l']


@pytest.mark.parametrize('args,match', [
    (['--native-lib', '/x.so'], 'comes from the slot'),
    (['--manifest=/p.json'], 'comes from the slot'),
    (['--peers', 'ostrich:1'], 'come from --spark-hosts'),
    (['--save-logits', '/tmp/x'], 'under the arm directory'),
    (['--save-logits=/tmp/x'], 'under the arm directory'),
])
def test_argv_refuses_slot_spark_and_unwritable_paths(args, match):
    with pytest.raises(ValueError, match=match):
        golden.golden_args('dsv4', args)


def test_lock_order_is_canonical_gpu0_then_gpu1():
    assert golden.locks_for(golden.parse_gpus('1,0')) == ['gpu0', 'gpu1']
    assert golden.locks_for(golden.parse_gpus('1')) == ['gpu1']
    with pytest.raises(ValueError):
        golden.parse_gpus('2')


def test_interleaved_schedule():
    arms = {'a': {}, 'b': {}}
    assert list(golden.schedule(arms, 3)) == [('a', 1), ('b', 1), ('b', 2), ('a', 2), ('a', 3), ('b', 3)]
    assert list(golden.schedule(arms, 2, interleave=False)) == [('a', 1), ('b', 1), ('a', 2), ('b', 2)]




def test_unsealed_slot_is_refused_before_any_lock(env, capsys, monkeypatch):
    write_slot(env['home'], 'i1', tamper=True)
    taken = []
    monkeypatch.setattr(golden.hwlock, 'hold', lambda *a, **k: taken.append(a))
    assert golden.main(BASE + ['--arm', 'a=i1:s1'] + GOLDEN) == 2
    assert 'unsealed' in capsys.readouterr().err
    assert not taken and not runs(env)


def test_tampered_artifact_is_refused(env, capsys):
    root = write_slot(env['home'], 'i1')
    (root / 'workspace/.cuteafd-wip/libcuteafd_native.so').write_bytes(b'other')
    assert golden.main(BASE + ['--arm', 'a=i1:s1'] + GOLDEN) == 2
    assert 'does not match ARTIFACT_SHA256SUMS' in capsys.readouterr().err


@pytest.mark.parametrize('variants', [(), ('x86-64-v4',)])
def test_host_isa_variants_are_mounted_and_overrides_forwarded(env, variants):
    root = write_slot(env['home'], 'i1', variants=variants)
    argv = BASE + ['--arm', 'v2=i1:s1', '--arm', 'v4=i1:s1',
                   '--arm-env', 'v2:CUTEAFD_HOST_ISA=x86-64-v2',
                   '--arm-env', 'v4:CUTEAFD_HOST_ISA=x86-64-v4'] + GOLDEN
    assert golden.main(argv) == 0
    for call, isa in zip(runs(env), ('x86-64-v2', 'x86-64-v4')):
        envs = [call[i + 1] for i, arg in enumerate(call) if arg == '-e']
        assert f'CUTEAFD_HOST_ISA={isa}' in envs
        mounts = [call[i + 1] for i, arg in enumerate(call) if arg == '-v']
        variant_mounts = [mount for mount in mounts if '-variants/' in mount]
        assert len(variant_mounts) == 2 * len(variants)
        for variant in variants:
            art = root / 'workspace/.cuteafd-wip'
            assert f'{art}/bin-variants/{variant}:/opt/cuteafd/bin/{variant}:ro' in mounts
            assert f'{art}/lib-variants/{variant}:/opt/cuteafd/lib/{variant}:ro' in mounts


def test_env_per_arm_and_container_mounts(env, monkeypatch):
    monkeypatch.setattr(golden.cards._cdi, 'cdi_names', lambda specs=(): {'0', '1', 'all'})
    write_slot(env['home'], 'i1')
    order = []
    real_hold = golden.hwlock.hold

    def hold(names, *args, **kwargs):
        order.append(list(names))
        return real_hold(names, *args, **kwargs)
    monkeypatch.setattr(golden.hwlock, 'hold', hold)
    argv = BASE + ['--arm', 'heads=i1:s1', '--arm', 'context=i1:s1', '--env', 'RUST_LOG=warn',
                   '--arm-env', 'heads:CUTEAFD_ATTENTION_PLACEMENT=heads',
                   '--arm-env', 'context:CUTEAFD_ATTENTION_PLACEMENT=context', '--arm-arg', 'heads:--trace',
                   '--arm-arg', 'heads:{out}/t', '--gpus', '1,0'] + GOLDEN
    assert golden.main(argv) == 0
    assert order == [['gpu0', 'gpu1']]
    calls = runs(env)
    assert [c[c.index('--name') + 1] for c in calls] == ['golden-gr-heads', 'golden-gr-context']
    for call, mode in zip(calls, ['heads', 'context']):
        envs = [call[i + 1] for i, a in enumerate(call) if a == '-e']
        assert f'CUTEAFD_ATTENTION_PLACEMENT={mode}' in envs and 'RUST_LOG=warn' in envs
        assert 'CUTEAFD_PROGRAM_MANIFEST=/opt/cuteafd/share/PROGRAMS.json' in envs
        assert call[call.index('--user') + 1] == f'{os.getuid()}:{os.getgid()}'
        assert '--gpus' not in call
        assert [call[i + 1] for i, a in enumerate(call) if a == '--device'
                and call[i + 1].startswith('nvidia.com/gpu=')] == ['nvidia.com/gpu=0', 'nvidia.com/gpu=1']
        assert call[call.index('--ipc') + 1] == 'host' and 'memlock=-1:-1' in call
        assert call[call.index('--security-opt') + 1].endswith('/docker/seccomp-code-bench.json')
        mounts = [call[i + 1] for i, a in enumerate(call) if a == '-v']
        assert "/mnt/sparknest:/mnt/sparknest:ro" in mounts
        assert f"{env['tmp'] / 'hub'}:{env['tmp'] / 'hub'}:ro" in mounts
        assert any(m.endswith(':/opt/cuteafd/lib/libcuteafd_native.so:ro') for m in mounts)
        assert any(m.endswith(':/opt/cuteafd/share:ro') for m in mounts)
        assert any(m.endswith(f'/gr/golden/{mode}/r1:/out') for m in mounts)
        assert IMAGE in call
        tail = call[call.index(IMAGE) + 1:]
        assert (tail[-2:] == ['--trace', '/out/t']) == (mode == 'heads')
        if mode == 'heads':
            tail = tail[:-2]
        assert tail[-8:] == ['glm-golden', '--snapshot', str(env['tmp'] / 'hub/models--org--model/snapshots/rev1'), '--device', '0',
                             '--split-device', '1', '--skip-routed-experts', '--nll'][-8:]
    out = env['home'] / 'Developer/cuteafd/peerswarm.state/caches/builds/gr/golden'
    record = json.loads((out / 'heads/r1/argv.json').read_text())
    assert record['arm_env'] == {'RUST_LOG': 'warn', 'CUTEAFD_ATTENTION_PLACEMENT': 'heads'}
    assert record['arm_args'] == ['--trace', '{out}/t']
    assert record['image_id'] == IMAGE and len(record['seal_sha256']) == 64
    assert record['source_commit'] == 'c0ffee'
    assert 'power_before' in record and 'power_samples' in record
    assert (out / 'heads/r1/exit').read_text() == '0\n'
    summary = (out / 'summary.md').read_text()
    assert 'attention heads' in summary and 'logits digest 00ff' in summary
    # Locks are free again afterwards.
    for name in ('gpu0', 'gpu1'):
        with open(env['locks'] / f'{name}.lock', 'a') as handle:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)


def test_failure_removes_container_before_releasing_locks(env, monkeypatch):
    write_slot(env['home'], 'i1')
    monkeypatch.setenv('STUB_RUN_EXIT', '3')
    monkeypatch.setenv('STUB_LEAVE', '1')  # as if --rm had not cleaned up
    released = []
    real_hold = golden.hwlock.hold

    class Hold:
        def __init__(self, *a, **k):
            self.inner = real_hold(*a, **k)

        def __enter__(self):
            return self.inner.__enter__()

        def __exit__(self, *exc):
            released.append(json.loads(env['state'].read_text()))
            return self.inner.__exit__(*exc)
    monkeypatch.setattr(golden.hwlock, 'hold', Hold)
    assert golden.main(BASE + ['--arm', 'a=i1:s1'] + GOLDEN) == 1
    assert released == [{}]
    assert any(c[:2] == ['rm', '-f'] for c in docker_calls(env))
    assert (env['home'] / 'Developer/cuteafd/peerswarm.state/caches/builds/gr/golden/a/r1/exit').read_text() == '3\n'


def test_timeout_kills_and_removes(env, monkeypatch):
    write_slot(env['home'], 'i1')
    monkeypatch.setenv('STUB_RUN_SLEEP', '30')
    assert golden.main(BASE + ['--arm', 'a=i1:s1', '--timeout', '1'] + GOLDEN) == 1
    record = json.loads((env['home'] / 'Developer/cuteafd/peerswarm.state/caches/builds/gr/golden/a/r1/argv.json').read_text())
    assert record['exit'] == 124 and 'timed out' in record['problem']
    assert json.loads(env['state'].read_text()) == {}


def test_gpu_access_failure_is_named(env, monkeypatch):
    write_slot(env['home'], 'i1')
    monkeypatch.setenv('STUB_RUN_EXIT', str(golden.GPU_CHECK_EXIT))
    assert golden.main(BASE + ['--arm', 'a=i1:s1'] + GOLDEN) == 1
    record = json.loads((env['home'] / 'Developer/cuteafd/peerswarm.state/caches/builds/gr/golden/a/r1/argv.json').read_text())
    assert record['problem'] == 'GPU access check failed inside the container'


def test_foreign_container_is_refused(env, capsys):
    write_slot(env['home'], 'i1')
    env['state'].write_text(json.dumps({'id-x': {'name': 'golden-gr-a', 'labels': {}}}))
    assert golden.main(BASE + ['--arm', 'a=i1:s1'] + GOLDEN) == 2
    assert 'already exists' in capsys.readouterr().err
    assert not runs(env)


def test_failed_preflight_hook_runs_nothing(env):
    write_slot(env['home'], 'i1')
    assert golden.main(BASE + ['--arm', 'a=i1:s1', '--preflight', 'exit 3'] + GOLDEN) == 78
    assert not runs(env)


def test_compare_logits_byte_identical_arms(env, monkeypatch):
    write_slot(env['home'], 'i1')
    logits = env['tmp'] / 'logits.bin'
    np.arange(32, dtype='<f4').tofile(logits)
    monkeypatch.setenv('STUB_LOGITS', str(logits))
    argv = BASE + ['--arm', 'a=i1:s1', '--arm', 'b=i1:s1', '--compare-logits', 'a:b'] + GOLDEN + \
        ['--save-logits', '{out}/logits']
    assert golden.main(argv) == 0
    summary = (env['home'] / 'Developer/cuteafd/peerswarm.state/caches/builds/gr/golden/summary.md').read_text()
    assert '| a | b | 1 | logits/logits.bin | True | 4 | 0.0000e+00 |' in summary
    assert 'context-only fixture: no quality verdict (use the published fidelity set)' in summary
    assert 'arm-drift mean KL' in summary and '| mean KL |' not in summary


def test_require_identical_fails_on_differing_logits(env, monkeypatch):
    write_slot(env['home'], 'i1')
    logits = env['tmp'] / 'logits.bin'
    np.arange(32, dtype='<f4').tofile(logits)
    monkeypatch.setattr(golden, 'compare_pairs',
                        lambda *a: [{'a': 'a', 'b': 'b', 'repeat': 1, 'file': 'logits.bin', 'byte_identical': False, 'rows': 0}])
    monkeypatch.setenv('STUB_LOGITS', str(logits))
    argv = BASE + ['--arm', 'a=i1:s1', '--arm', 'b=i1:s1', '--compare-logits', 'a:b'] + GOLDEN + \
        ['--save-logits', '{out}/logits']
    assert golden.main(argv) == 0  # report-only by default
    assert golden.main(argv[:len(BASE)] + ['--require-identical', '--overwrite'] + argv[len(BASE):]) == 1


def test_compare_tool_on_synthetic_logits(tmp_path):
    rng = np.random.default_rng(0)
    a = rng.normal(size=(130, 50)).astype('<f4')
    b = a.copy()
    b[7] += 0.5 * rng.normal(size=50).astype('<f4')
    b[100, a[100].argmax()] -= 100
    pa, pb, tokens = tmp_path / 'a.bin', tmp_path / 'b.bin', tmp_path / 'tokens.bin'
    a.tofile(pa)
    b.tofile(pb)
    rng.integers(0, 50, size=131).astype('<u4').tofile(tokens)
    same = compare.compare(pa, pa, 50)
    assert same['byte_identical'] and same['max_abs_diff'] == 0 and same['mean_kl'] == 0 and same['top1_agreement'] == 1
    diff = compare.compare(pa, pb, 50, tokens)
    assert not diff['byte_identical'] and diff['rows'] == 130
    assert diff['max_abs_diff'] == pytest.approx(100, rel=1e-5)
    assert diff['top1_agreement'] < 1 and diff['top1_agreement'] >= 128 / 130
    assert diff['max_kl'] > diff['mean_kl'] > 0
    assert diff['nll_rows'] == 130 and diff['nll_a'] > 0
    assert same['last_row_argmax_match'] is True and diff['last_row_argmax_match'] is True
    assert 'last-row argmax match: True' in compare.describe(diff)
    with pytest.raises(ValueError):
        compare.compare(pa, pb, 7)
    cli = subprocess.run([sys.executable, str(COMPARE), str(pa), str(pa), '50'], capture_output=True, text=True)
    assert cli.returncode == 0 and 'byte-identical: True' in cli.stdout


def log_probs(values) -> np.ndarray:
    """Row-wise log-softmax: the probe's `log_probs` tensor is already normalized."""
    values = np.asarray(values, dtype=np.float64)
    top = values.max(axis=-1, keepdims=True)
    return (values - top - np.log(np.exp(values - top).sum(axis=-1, keepdims=True))).astype('<f4')


def write_row(path: Path, values) -> None:
    """One row as the probe writes it: the safetensors header from rows.rs."""
    data = np.asarray(values, dtype='<f4').tobytes()
    header = json.dumps({'log_probs': {'dtype': 'F32', 'shape': [len(values)],
                                       'data_offsets': [0, len(data)]}}).encode()
    header += b' ' * (-len(header) % 8)
    path.write_bytes(len(header).to_bytes(8, 'little') + header + data)


def test_compare_tool_reads_safetensors_rows(tmp_path):
    rng = np.random.default_rng(1)
    rows = log_probs(rng.normal(size=(3, 40)))
    a, b = tmp_path / 'a', tmp_path / 'b'
    a.mkdir()
    b.mkdir()
    for index, row in enumerate(rows):
        write_row(a / f'row-{index:08}.safetensors', row)
        write_row(b / f'row-{index:08}.safetensors', row)
    same = compare.compare_paths(a, b)
    assert same['layout'] == 'rows' and same['rows'] == 3 and same['byte_identical']
    assert same['max_abs_diff'] == 0 and same['mean_kl'] == 0 and same['top1_agreement'] == 1
    # Perturb one row into a new top-1: the row is named and its metrics are its own.
    perturbed = rows[1].copy()
    perturbed[3] = perturbed.max() + 2
    write_row(b / 'row-00000001.safetensors', log_probs(perturbed))
    diff = compare.compare_paths(a, b)
    assert not diff['byte_identical'] and diff['rows'] == 3 and diff['vocab'] == 40
    assert diff['worst_row'] == 'row-00000001.safetensors'
    assert diff['worst_abs_diff_row'] == 'row-00000001.safetensors'
    assert diff['top1_agreement'] == pytest.approx(2 / 3)
    # Only one row moved, so its KL is the mean's three times over.
    assert diff['mean_kl'] == pytest.approx(diff['max_kl'] / 3)
    assert diff['max_kl'] > 0 and diff['max_abs_diff'] > 0
    # A row only one side wrote is a difference, and a width mismatch names its row.
    (b / 'row-00000002.safetensors').unlink()
    missing = compare.compare_paths(a, b)
    assert missing['only_a'] == 1 and missing['rows'] == 2 and not missing['byte_identical']
    write_row(b / 'row-00000001.safetensors', np.zeros(39))
    with pytest.raises(ValueError, match='widths differ'):
        compare.compare_paths(a, b)
    cli = subprocess.run([sys.executable, str(COMPARE), str(a), str(b)], capture_output=True, text=True)
    assert cli.returncode == 2 and 'widths differ' in cli.stderr


def test_compare_pairs_reads_safetensors_row_dumps(tmp_path):
    root = tmp_path / 'golden'
    rows = log_probs(np.random.default_rng(2).normal(size=(2, 24)))
    for arm in ('a', 'b'):
        (root / arm / 'r1' / 'logits').mkdir(parents=True)
        for index, row in enumerate(rows):
            write_row(root / arm / 'r1' / 'logits' / f'row-{index:08}.safetensors', row)
    state = dict(root=str(root), task='t', family='kimi', snapshot='org/model', gpus='0', locks='gpu0',
                 golden=['kimi-golden'], mode='golden', vocab=24, slots={})
    results = golden.compare_pairs(state, [('a', 'b')], 1)
    assert len(results) == 1 and not results[0].get('error')
    assert results[0]['file'] == 'logits' and results[0]['rows'] == 2 and results[0]['byte_identical']
    golden.write_summary(state, [], results)
    assert '| a | b | 1 | logits | True | 2 |' in (root / 'summary.md').read_text()
    bad = rows[1].copy()
    bad[0] = bad.max() + 3
    write_row(root / 'b/r1/logits/row-00000001.safetensors', log_probs(bad))
    results = golden.compare_pairs(state, [('a', 'b')], 1)
    assert results[0]['worst_row'] == 'row-00000001.safetensors'
    golden.write_summary(state, [], results)
    table = next(line for line in (root / 'summary.md').read_text().splitlines()
                 if line.startswith('| a | b |') and 'repeat' not in line)
    assert '| False |' in table and 'row-00000001.safetensors' in table


def test_compare_pairs_requires_matching_logit_digests(tmp_path):
    state = dict(root=str(tmp_path), vocab=3, slots={})
    a, b = [tmp_path / arm / 'r1' / 'logits-sha256.json' for arm in ('a', 'b')]
    for path in (a, b):
        path.parent.mkdir(parents=True)
        path.write_text(json.dumps({'widths': [[1, 'a' * 64]], 'accepted_prefix': []}))
    result, = golden.compare_pairs(state, [('a', 'b')], 1)
    assert result['byte_identical']
    b.write_text(json.dumps({'widths': [[1, 'b' * 64]], 'accepted_prefix': []}))
    result, = golden.compare_pairs(state, [('a', 'b')], 1)
    assert not result['byte_identical']
    b.unlink()
    result, = golden.compare_pairs(state, [('a', 'b')], 1)
    assert result['error'] == 'logit digest receipt present in one arm only'


@pytest.mark.parametrize('positions', [None, [1, 2], [4, 5]])
def test_compare_pairs_aligns_bin_nll_with_scored_positions(tmp_path, positions):
    root = tmp_path / 'golden'
    logits = np.array([[8, 0, -2], [-2, 0, 8]], dtype='<f4')
    tokens = np.array([2, 0, 2] if positions is None or positions[0] == 1
                      else [2, 1, 1, 1, 0, 2], dtype='<u4')
    for arm in ('a', 'b'):
        out = root / arm / 'r1' / 'window'
        out.mkdir(parents=True)
        logits.tofile(out / 'logits.bin')
        tokens.tofile(out / 'tokens.bin')
        if positions is not None:
            (out / 'meta.json').write_text(json.dumps(dict(positions=positions)))
    state = dict(root=str(root), vocab=3, slots={})
    result, = golden.compare_pairs(state, [('a', 'b')], 1)
    assert not result.get('error') and result['nll_rows'] == 2
    expected = -float(log_probs(logits)[np.arange(2), [0, 2]].mean())
    assert result['nll_a'] == pytest.approx(expected, abs=1e-7)
    assert result['nll_b'] == pytest.approx(expected, abs=1e-7)
    assert result['mean_kl'] == 0 and result['top1_agreement'] == 1


@pytest.mark.parametrize('with_metadata', [False, True])
def test_compare_pairs_preserves_full_prompt_bin_final_unscored_row(tmp_path, with_metadata):
    root = tmp_path / 'golden'
    logits = np.array([[8, 0, -2], [-2, 0, 8], [1, 2, 3]], dtype='<f4')
    for arm in ('a', 'b'):
        out = root / arm / 'r1'
        out.mkdir(parents=True)
        logits.tofile(out / 'logits.bin')
        np.array([2, 0, 2], dtype='<u4').tofile(out / 'tokens.bin')
        if with_metadata:
            (out / 'meta.json').write_text(json.dumps(dict(positions=[1, 2, 3])))
    result, = golden.compare_pairs(dict(root=str(root), vocab=3, slots={}), [('a', 'b')], 1)
    assert not result.get('error') and result['rows'] == 3 and result['nll_rows'] == 2
    assert result['nll_a'] == pytest.approx(-float(log_probs(logits[:2])[np.arange(2), [0, 2]].mean()), abs=1e-7)


@pytest.mark.parametrize('positions', [None, [0, 1], [4], [4, 6], [4, 6.0], [5, 6]])
def test_compare_pairs_refuses_ambiguous_bin_nll_alignment(tmp_path, positions):
    root = tmp_path / 'golden'
    for arm in ('a', 'b'):
        out = root / arm / 'r1'
        out.mkdir(parents=True)
        np.zeros((2, 3), dtype='<f4').tofile(out / 'logits.bin')
        np.zeros(6, dtype='<u4').tofile(out / 'tokens.bin')
        if positions is not None:
            (out / 'meta.json').write_text(json.dumps(dict(positions=positions)))
    result, = golden.compare_pairs(dict(root=str(root), vocab=3, slots={}), [('a', 'b')], 1)
    assert result.get('error')


@pytest.mark.parametrize('mismatch', ['positions', 'tokens'])
def test_compare_pairs_refuses_misaligned_bin_arms(tmp_path, mismatch):
    root = tmp_path / 'golden'
    for arm in ('a', 'b'):
        out = root / arm / 'r1'
        out.mkdir(parents=True)
        np.zeros((2, 3), dtype='<f4').tofile(out / 'logits.bin')
        np.array([0, 0, int(arm == 'b' and mismatch == 'tokens'), 0, 0, 0],
                 dtype='<u4').tofile(out / 'tokens.bin')
        positions = [3, 4] if arm == 'b' and mismatch == 'positions' else [4, 5]
        (out / 'meta.json').write_text(json.dumps(dict(positions=positions)))
    result, = golden.compare_pairs(dict(root=str(root), vocab=3, slots={}), [('a', 'b')], 1)
    assert 'different' in result['error']


def test_resolve_model_uses_hub_paths(env):
    host, container, extra = golden.resolve_model('org/model')
    assert container == str(host) and extra == [str(host)]
    assert golden.vocab_size(host) == 8


# --------------------------------------------------------------------------- real Spark experts

STUB_SSH = r'''#!/usr/bin/env bash
# ssh -o ... HOST COMMAND: run COMMAND locally as that host (docker stub sees STUB_HOST).
while [[ "$1" == -o ]]; do shift 2; done
host="$1"; shift
python3 -c 'import json,sys; print(json.dumps(sys.argv[1:]))' "$host" "$*" >> "$STUB_SSH_LOG"
export STUB_HOST="$host"
exec bash -c "$*"
'''

SPARKS = ['dodo', 'emu', 'rhea', 'moa']
# A Spark's builds tree, under its own home (the stub runs every host locally).
SPARK_BUILDS = f'{golden.cuteafd_paths.REMOTE_CACHE_ROOT}/builds'
SPARK_BASE = ['--task', 'gr', '--family', 'step5']
CONFIG = ''.join(f'SPARK_{i}_HOST={h}\nSPARK_{i}_LANE_A=10.9.0.{i + 1}\n' for i, h in enumerate(SPARKS + ['ostrich']))


def write_spark_slot(home, instance, slot='s1', source=b'abc  ./x\n', packages=None):
    root = home / SPARK_BUILDS / f'wip-{instance}' / 'slots' / slot / 'spark-expert'
    art = root / 'workspace/.cuteafd-wip'
    art.mkdir(parents=True)
    files = {'cuteafd': b'arm-bin', 'libcuteafd_native.so': b'arm-lib'}
    for name, data in files.items():
        (art / name).write_bytes(data)
    for package, text in (packages or {'fp8/fp8-step5': '{"layouts": {"tp4": {"capacity": 64}}}'}).items():
        (art / package).mkdir(parents=True)
        (art / package / 'manifest.json').write_text(text)
    sums = ''.join(f'{hashlib.sha256(d).hexdigest()}  {n}\n' for n, d in files.items()).encode()
    (art / 'ARTIFACT_SHA256SUMS').write_bytes(sums)
    ws = root / 'workspace'
    (ws / 'docker').mkdir()
    (ws / 'docker/release-entrypoint.sh').write_text('#!/bin/sh\nexec "$@"\n')
    (ws / 'third_party/sparkinfer').mkdir(parents=True)
    (ws / 'third_party/sparkinfer.lock.json').write_text('{}')
    (ws / 'scripts/build').mkdir(parents=True)
    (ws / 'scripts/build/verify-sparkinfer-source.py').write_text('print("verified")\n')
    (ws / 'scripts/lib').mkdir(parents=True)
    (ws / 'scripts/lib/release-common.sh').write_text(
        'release_serving_docker_args() { RELEASE_SERVING_ARGS=(--user 1001:1001 -e HF_HOME=/hf); }\n')
    (root / 'SOURCE_SHA256SUMS').write_bytes(source)
    meta = json.dumps({'slot': slot, 'role': 'spark-expert', 'wip_instance': instance, 'base_image': 'spark:tc',
                       'base_image_id': 'sha256:' + 'cd' * 32, 'source_manifest_sha256': hashlib.sha256(source).hexdigest(),
                       'artifact_manifest_sha256': hashlib.sha256(sums).hexdigest()}).encode()
    (root / 'META.json').write_bytes(meta)
    (root / 'FINGERPRINT').write_text(hashlib.sha256(meta).hexdigest() + '\n')
    return root


@pytest.fixture
def spark_env(env, monkeypatch):
    def samples(repo, hosts):
        return [dict(host=h, bytes=(100 + rank) << 30, boot_id='test', age_seconds=0,
                     cached=False, carveout_bytes=0) for rank, h in enumerate(hosts)]

    monkeypatch.setattr(golden.spark_plan, 'sample', samples)
    bindir = env['tmp'] / 'bin'
    (bindir / 'ssh').write_text(STUB_SSH)
    (bindir / 'ssh').chmod(0o755)
    (env['home'] / '.cache/huggingface').mkdir(parents=True)
    (env['home'] / '.cache/huggingface/hub').symlink_to(env['tmp'] / 'hub')
    config = env['tmp'] / 'cuteafd.config'
    config.write_text(CONFIG)
    monkeypatch.setenv('STUB_SSH_LOG', str(env['tmp'] / 'ssh.log'))
    monkeypatch.setattr(golden.cards._cdi, 'cdi_names', lambda specs=(): {'0', '1', 'all'})
    write_slot(env['home'], 'i1')
    write_spark_slot(env['home'], 'i1')
    return dict(env, config=config, ssh=env['tmp'] / 'ssh.log')


def ssh_calls(env):
    return [json.loads(line) for line in env['ssh'].read_text().splitlines()] if env['ssh'].exists() else []


SEALED_LAYERS = ['sha256:' + '11' * 32, 'sha256:' + '22' * 32]
SEALED_ID = 'sha256:' + 'cd' * 32


def local_id(host):
    return 'sha256:' + hashlib.sha256(host.encode()).hexdigest()


def seal_spark_layers(home, layers, instance='i1', slot='s1'):
    """Reseal the spark-expert slot's META with its store-independent layer list."""
    root = home / SPARK_BUILDS / f'wip-{instance}' / 'slots' / slot / 'spark-expert'
    meta = json.loads((root / 'META.json').read_text())
    meta['base_image_layers'] = layers
    data = json.dumps(meta).encode()
    (root / 'META.json').write_bytes(data)
    (root / 'FINGERPRINT').write_text(hashlib.sha256(data).hexdigest() + '\n')


def stub_images(env, monkeypatch, per_host):
    """The docker stub's per-host images: {host: {ref: {'id': ..., 'layers': [...]}}}."""
    path = env['tmp'] / 'spark-images.json'
    path.write_text(json.dumps(per_host))
    monkeypatch.setenv('STUB_DOCKER_IMAGES', str(path))


def worker_images(env):
    images = []
    for host, command in ssh_calls(env):
        if 'expertd-native' not in command:
            continue
        argv = shlex.split(command)
        images.append((host, argv[argv.index('--entrypoint') + 2]))
    return images


def spark_argv(env, *extra, hosts='dodo,emu,rhea,moa'):
    test = env['tmp'] / 'chain-test'
    if not test.exists():
        test.write_text('#!/bin/sh\n')
        test.chmod(0o755)
    return SPARK_BASE + ['--model', 'org/model', '--arm', 'a=i1:s1', '--gpus', '1', '--config', str(env['config']),
                         '--spark-hosts', hosts, '--expert-layers', '3', '--worker-poll', '0.05',
                         '--native-test', str(test), *extra,
                         '--', 'families::step5::chain::tests::native_step5_layer_chain', '--exact', '--ignored']


PASSED = 'running 1 test\ntest families::step5::chain::tests::native_step5_layer_chain ... ok\n' \
         'test result: ok. 1 passed; 0 failed; 0 ignored; 0 measured; 1271 filtered out'


@pytest.mark.parametrize('hosts,match', [
    ('maxq', 'not a pool Spark'),
    ('kakapo', 'build seed'), ('dodo,dodo', 'repeats'), ('emu,nosuch', 'not a pool Spark'), (' , ', 'no host'),
])
def test_spark_hosts_refused(hosts, match):
    with pytest.raises(ValueError, match=match):
        golden.parse_hosts(hosts)


def test_expert_layers_and_lock_order():
    assert golden.parse_layers('3') == [3]
    assert golden.parse_layers('5-7,3,6') == [3, 5, 6, 7]
    for bad in ('', 'x', '7-5', '3,'):
        with pytest.raises(ValueError):
            golden.parse_layers(bad)
    # Canonical order: sparks (pool Sparks) -> gpu0 -> gpu1 -> rhea -> moa, whatever the given order.
    assert golden.locks_for([1], ['moa', 'rhea', 'emu', 'dodo']) == ['sparks', 'gpu1', 'rhea', 'moa']
    assert golden.locks_for([0, 1], ['rhea']) == ['gpu0', 'gpu1', 'rhea']
    assert golden.locks_for([0], ['dodo']) == ['sparks', 'gpu0']


def test_golden_subcommand_needs_peers_placeholder_with_sparks():
    with pytest.raises(ValueError, match='add `--peers {peers}`'):
        golden.golden_args('glm', ['--layers', '5'], sparks=True)
    with pytest.raises(ValueError, match='--peers {peers}'):
        golden.golden_args('glm', ['--peers', '10.0.0.1:1'], sparks=True)
    assert golden.golden_args('glm', ['--peers', '{peers}'], sparks=True)[-2:] == ['--peers', '{peers}']
    built = golden.substitute(['--peers', '{peers}', '--x={expert_layers}'], '/s', peers='a:1,b:1', expert_layers='3')
    assert built == ['--peers', 'a:1,b:1', '--x=3']
    with pytest.raises(ValueError, match='no value'):
        golden.substitute(['{fixtures}'], '/s')


@pytest.mark.parametrize('seconds', ['0', '-1'])
def test_worker_admission_rejects_nonpositive_launch_bound(spark_env, seconds, capsys):
    assert golden.main(spark_argv(spark_env, '--worker-ready-timeout', seconds)) == 2
    assert '--worker-ready-timeout must be positive seconds' in capsys.readouterr().err


def test_real_experts_start_before_and_stop_before_locks_release(spark_env, monkeypatch):
    env = spark_env
    monkeypatch.setenv('STUB_RUN_OUTPUT', PASSED)
    monkeypatch.setenv('STUB_RUN_ENV', str(env['tmp'] / 'run-env.json'))
    order, released = [], []
    real_hold = golden.hwlock.hold

    class Hold:
        def __init__(self, names, *a, **k):
            order.append(list(names))
            self.inner = real_hold(names, *a, **k)

        def __enter__(self):
            return self.inner.__enter__()

        def __exit__(self, *exc):
            released.append(json.loads(env['state'].read_text()))
            return self.inner.__exit__(*exc)
    monkeypatch.setattr(golden.hwlock, 'hold', Hold)
    assert golden.main(spark_argv(env, '--worker-ready-timeout', '2400', '--worker-memory-bytes', '115964116992',
                                  '--worker-env', 'CUTEAFD_X=base', '--arm-worker-env', 'a:CUTEAFD_X=arm')) == 0
    assert order == [['sparks', 'gpu1', 'rhea', 'moa']]
    assert released == [{}]  # every worker and the coordinator removed before the locks went
    calls = docker_calls(env)
    starts = [i for i, c in enumerate(calls) if c[:2] == ['run', '-d']]
    coordinator = next(i for i, c in enumerate(calls) if c[:2] == ['run', '--rm'])
    assert len(starts) == 4 and max(starts) < coordinator
    # Rank = position in --spark-hosts, the serving path's worker from the sealed slot.
    for rank, (host, command) in enumerate([c for c in ssh_calls(env) if 'expertd-native' in c[1]]):
        assert host == SPARKS[rank]
        argv = shlex.split(command)
        assert argv[argv.index('--rank') + 1] == str(rank) and argv[argv.index('--world') + 1] == '4'
        assert argv[argv.index('--listen') + 1] == '0.0.0.0:19451'
        assert argv[argv.index('--name') + 1] == f'golden-gr-a-expert{rank}'
        assert '--network' in argv and 'nvidia.com/gpu=all' in argv and '--device=/dev/infiniband' in argv
        assert argv[argv.index('--entrypoint') + 1] == 'timeout'
        mounts = [argv[i + 1] for i, a in enumerate(argv) if a == '-v']
        assert all(m.endswith(':ro') for m in mounts)
        assert any('/spark-expert/workspace/.cuteafd-wip/libcuteafd_native.so:/opt/cuteafd/lib/libcuteafd_native.so:ro' in m
                   for m in mounts)
        assert any(m.endswith(':/opt/cuteafd/lib/fp8:ro') for m in mounts)
        assert 'CUTEAFD_PROGRAM_MANIFEST=/opt/cuteafd/share/PROGRAMS.json' in argv
        assert argv[argv.index('--memory') + 1] == argv[argv.index('--memory-swap') + 1] == '115964116992'
        assert 'CUTEAFD_X=arm' in argv and 'CUTEAFD_X=base' not in argv
    run_env = json.loads((env['tmp'] / 'run-env.json').read_text())
    assert run_env['CUTEAFD_GOLDEN_PEERS'] == '10.9.0.1:19451,10.9.0.2:19451,10.9.0.3:19451,10.9.0.4:19451'
    assert run_env['CUTEAFD_GOLDEN_SPARK_WORLD'] == '4' and run_env['CUTEAFD_GOLDEN_EXPERT_LAYERS'] == '3'
    assert run_env['CUTEAFD_GOLDEN_SNAPSHOT'] == str(env['tmp'] / 'hub/models--org--model/snapshots/rev1')
    assert run_env['CUTEAFD_PROGRAM_MANIFEST'] == '/opt/cuteafd/share/PROGRAMS.json'
    assert run_env['CUTEAFD_GOLDEN_SPARK_PACKAGES'] == '/opt/cuteafd/spark'
    assert run_env['CUTEAFD_SPARK_ADMISSION_TIMEOUT_SECONDS'] == '2400'
    call = calls[coordinator]
    assert '--network' in call and '--device=/dev/infiniband' in call
    assert call[call.index('-w') + 1] == '/workspace/cuteafd'
    mounts = [call[i + 1] for i, a in enumerate(call) if a == '-v']
    assert any(m.endswith('/coordinator/workspace:/workspace/cuteafd:ro') for m in mounts)
    assert f"{env['tmp']}/chain-test:/opt/cuteafd/test/chain-test:ro" in mounts
    out = env['home'] / 'Developer/cuteafd/peerswarm.state/caches/builds/gr/golden/a'
    assert any(m == f'{out}/spark-packages:/opt/cuteafd/spark:ro' for m in mounts)
    assert (out / 'spark-packages/fp8/fp8-step5/manifest.json').read_text() == '{"layouts": {"tp4": {"capacity": 64}}}'
    tail = call[call.index(IMAGE) + 1:]
    assert tail[-4:] == ['/opt/cuteafd/test/chain-test', 'families::step5::chain::tests::native_step5_layer_chain',
                         '--exact', '--ignored']
    for host in SPARKS:
        assert golden.WORKER_READY in (out / f'r1/workers/{host}.log').read_text()
    record = json.loads((out / 'r1/argv.json').read_text())
    assert [w['host'] for w in record['workers']] == SPARKS and record['native_test_sha256']
    assert set(record['spark_packages']) == {'fp8/fp8-step5/manifest.json'}
    summary = (out.parent / 'summary.md').read_text()
    assert 'Spark expert ranks: 0=dodo, 1=emu, 2=rhea, 3=moa' in summary
    assert 'test result: ok. 1 passed' in summary and 'dodo: ready; 0 error lines' in summary


def test_spark_dev_image_is_matched_by_layers_not_store_ids(spark_env, monkeypatch):
    """The seed's store-local .Id differs from each target's: only layers identify the image."""
    env = spark_env
    monkeypatch.setenv('STUB_RUN_OUTPUT', PASSED)
    seal_spark_layers(env['home'], SEALED_LAYERS)
    stub_images(env, monkeypatch, {host: {'spark:tc': {'id': local_id(host), 'layers': SEALED_LAYERS}}
                                    for host in SPARKS})
    assert golden.main(spark_argv(env)) == 0
    assert worker_images(env) == [(host, local_id(host)) for host in SPARKS]


def test_spark_dev_image_with_different_layers_is_refused(spark_env, monkeypatch, capsys):
    env = spark_env
    seal_spark_layers(env['home'], SEALED_LAYERS)
    table = {host: {'spark:tc': {'id': local_id(host), 'layers': SEALED_LAYERS}} for host in SPARKS}
    table['emu']['spark:tc']['layers'] = ['sha256:' + 'ff' * 32]
    stub_images(env, monkeypatch, table)
    assert golden.main(spark_argv(env)) == 2
    assert 'emu: dev image spark:tc does not match the sealed spark-expert image layers' in capsys.readouterr().err
    assert not runs(env)


def test_spark_dev_image_accepts_an_identical_local_copy_under_another_name(spark_env, monkeypatch):
    env = spark_env
    monkeypatch.setenv('STUB_RUN_OUTPUT', PASSED)
    seal_spark_layers(env['home'], SEALED_LAYERS)
    stub_images(env, monkeypatch, {host: {'loaded-' + host: {'id': local_id(host), 'layers': SEALED_LAYERS}}
                                    for host in SPARKS})
    assert golden.main(spark_argv(env)) == 0
    assert worker_images(env) == [(host, local_id(host)) for host in SPARKS]


def test_older_slot_without_layers_uses_the_seed_image_layers(spark_env, monkeypatch):
    """A slot sealed before base_image_layers: the coordinator looks the sealed ID's
    layers up on the build seed (kakapo); the targets carry them under other IDs."""
    env = spark_env
    monkeypatch.setenv('STUB_RUN_OUTPUT', PASSED)
    table = {'kakapo': {SEALED_ID: {'id': SEALED_ID, 'layers': SEALED_LAYERS}}}
    for host in SPARKS:
        table[host] = {'spark:tc': {'id': local_id(host), 'layers': SEALED_LAYERS}}
    stub_images(env, monkeypatch, table)
    assert golden.main(spark_argv(env)) == 0
    assert any(host == 'kakapo' for host, _ in ssh_calls(env))
    assert worker_images(env) == [(host, local_id(host)) for host in SPARKS]


def test_older_slot_without_layers_and_no_seed_image_is_refused(spark_env, monkeypatch, capsys):
    env = spark_env
    table = {'kakapo': {'other:tag': {'id': 'sha256:' + 'ee' * 32, 'layers': ['sha256:other']}}}
    for host in SPARKS:
        table[host] = {'spark:tc': {'id': local_id(host), 'layers': SEALED_LAYERS}}
    stub_images(env, monkeypatch, table)
    assert golden.main(spark_argv(env)) == 2
    assert f'dodo: dev image {SEALED_ID} is missing' in capsys.readouterr().err


@pytest.mark.parametrize('output,problem', [
    ('running 0 tests\ntest result: ok. 0 passed; 0 failed; 0 ignored; 0 measured; 1272 filtered out', 'no test ran'),
    ('test result: FAILED. 0 passed; 1 failed; 0 ignored', 'tests failed'),
    ('no summary at all', 'no `test result:`'),
])
def test_native_test_needs_a_passing_summary(spark_env, monkeypatch, output, problem):
    monkeypatch.setenv('STUB_RUN_OUTPUT', output)
    argv = [a for a in spark_argv(spark_env) if a]
    assert golden.main(argv) == 1
    record = json.loads((spark_env['home'] / 'Developer/cuteafd/peerswarm.state/caches/builds/gr/golden/a/r1/argv.json').read_text())
    assert problem in record['problem']
    assert json.loads(spark_env['state'].read_text()) == {}


def test_worker_exit_before_ready_fails_fast_and_tears_down(spark_env, monkeypatch):
    monkeypatch.setenv('STUB_WORKER_FAIL', 'rhea')
    assert golden.main(spark_argv(spark_env)) == 1
    calls = docker_calls(spark_env)
    assert not any(c[:2] == ['run', '--rm'] for c in calls)  # the coordinator never ran
    record = json.loads((spark_env['home'] / 'Developer/cuteafd/peerswarm.state/caches/builds/gr/golden/a/r1/argv.json').read_text())
    assert 'rank 2 on rhea exited before readiness' in record['problem']
    assert json.loads(spark_env['state'].read_text()) == {}
    log = spark_env['home'] / 'Developer/cuteafd/peerswarm.state/caches/builds/gr/golden/a/r1/workers/rhea.log'
    assert 'NV_ERR_NO_MEMORY' in log.read_text()
    summary = (spark_env['home'] / 'Developer/cuteafd/peerswarm.state/caches/builds/gr/golden/summary.md').read_text()
    assert 'rhea: NOT ready; 1 error lines' in summary


def test_worker_readiness_timeout_tears_down(spark_env, monkeypatch):
    monkeypatch.setenv('STUB_WORKER_SLOW', 'moa')
    assert golden.main(spark_argv(spark_env, '--worker-ready-timeout', '1')) == 1
    record = json.loads((spark_env['home'] / 'Developer/cuteafd/peerswarm.state/caches/builds/gr/golden/a/r1/argv.json').read_text())
    assert 'not ready after 1 s' in record['problem'] and '[3]' in record['problem']
    assert not any(c[:2] == ['run', '--rm'] for c in docker_calls(spark_env))
    assert json.loads(spark_env['state'].read_text()) == {}


def test_run_timeout_tears_down_workers(spark_env, monkeypatch):
    monkeypatch.setenv('STUB_RUN_SLEEP', '30')
    assert golden.main(spark_argv(spark_env, '--timeout', '1')) == 1
    record = json.loads((spark_env['home'] / 'Developer/cuteafd/peerswarm.state/caches/builds/gr/golden/a/r1/argv.json').read_text())
    assert record['exit'] == 124 and 'timed out' in record['problem']
    assert json.loads(spark_env['state'].read_text()) == {}
    # The workers bound themselves too: in-container timeout beyond the run's budget.
    command = next(c[1] for c in ssh_calls(spark_env) if 'expertd-native' in c[1])
    argv = shlex.split(command)
    image = argv.index('spark:tc')
    assert argv[argv.index('--entrypoint') + 1] == 'timeout' and argv[image + 1:image + 3] == ['--kill-after=30', str(1 + 1500 + 120)]


def coordinator_running(env):
    return env['state'].exists() and any(
        n.get('name') == 'golden-gr-a' for n in json.loads(env['state'].read_text() or '{}').values())


def _exit_with_main(argv):
    code = 1
    try:
        code = golden.main(argv)
    except SystemExit as exit_:
        code = exit_.code if isinstance(exit_.code, int) else 1
    finally:
        os._exit(code if isinstance(code, int) else 1)


def signalled_main(argv, ready, wait=60, reap=120):
    """golden.main(argv) in a forked child that gets SIGTERM once ready() holds, and is always reaped.

    Only the child is ever signalled, so no SIGTERM can reach the pytest worker, however late or
    early main returns. The fork keeps the fixtures' monkeypatches; the child exits with os._exit
    so it never runs pytest's teardown. Returns the child's exit code (a negative signal number if
    it died of one)."""
    import multiprocessing
    import time
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', DeprecationWarning)  # fork() beside xdist's threads; the child only runs main
        child = multiprocessing.get_context('fork').Process(target=_exit_with_main, args=(argv,), daemon=True)
        child.start()
    try:
        deadline = time.monotonic() + wait
        while child.is_alive() and time.monotonic() < deadline and not ready():
            time.sleep(0.05)
        if child.exitcode is None:
            os.kill(child.pid, signal.SIGTERM)  # unreaped until join: the pid cannot be reused
        child.join(reap)
    finally:
        if child.exitcode is None:
            child.kill()
            child.join()
    return child.exitcode


def test_sigterm_tears_down_workers_and_releases_locks(spark_env, monkeypatch):
    monkeypatch.setenv('STUB_RUN_SLEEP', '30')
    # Signal once the coordinator container exists (under load a fixed delay can
    # fire before the workers start, which tests nothing).
    code = signalled_main(spark_argv(spark_env), lambda: coordinator_running(spark_env))
    assert code == 130
    assert json.loads(spark_env['state'].read_text()) == {}
    for name in ('sparks', 'gpu1', 'rhea', 'moa'):
        with open(spark_env['locks'] / f'{name}.lock', 'a') as handle:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)


def test_signalled_main_never_signals_the_pytest_worker(spark_env, monkeypatch):
    """Whether main returns before it is ready (on maxq a refused lease returned 2 at once) or is
    signalled mid-run, only the child is signalled and reaped; this process never sees SIGTERM."""
    import time
    received = []
    previous = signal.signal(signal.SIGTERM, lambda *_: received.append(time.monotonic()))
    try:
        monkeypatch.setenv('STUB_RUN_SLEEP', '30')
        assert signalled_main(['--no-such-flag'], lambda: False, wait=5) == 2
        assert signalled_main(spark_argv(spark_env), lambda: coordinator_running(spark_env)) == 130
        time.sleep(1.0)  # a late sender would land here
    finally:
        signal.signal(signal.SIGTERM, previous)
    assert received == []


def test_spark_slot_from_other_sources_is_refused_before_locks(spark_env, monkeypatch, capsys):
    import shutil
    root = spark_env['home'] / SPARK_BUILDS / 'wip-i1/slots/s1/spark-expert'
    shutil.rmtree(root)
    write_spark_slot(spark_env['home'], 'i1', source=b'other  ./y\n')
    taken = []
    monkeypatch.setattr(golden.hwlock, 'hold', lambda *a, **k: taken.append(a))
    assert golden.main(spark_argv(spark_env)) == 2
    assert 'different sources than the coordinator slot' in capsys.readouterr().err
    assert not taken and not runs(spark_env)


def test_leftover_worker_is_refused(spark_env, capsys):
    spark_env['state'].write_text(json.dumps({'id-x': {'name': 'golden-gr-a-expert2', 'labels': {}}}))
    assert golden.main(spark_argv(spark_env)) == 2
    assert 'golden-gr-a-expert2 already exists' in capsys.readouterr().err


def test_each_spark_receives_its_planned_budget(spark_env, monkeypatch):
    monkeypatch.setenv('STUB_RUN_OUTPUT', PASSED)
    assert golden.main(spark_argv(spark_env)) == 0
    commands = [(host, shlex.split(command)) for host, command in ssh_calls(spark_env)
                if 'expertd-native' in command]
    for rank, (host, argv) in enumerate(commands):
        assert argv[argv.index('--device-budget-bytes') + 1] == str((100 + rank) << 30)
    assert len(commands) == len(SPARKS)


def test_normal_measurement_rejects_missing_malformed_and_wrong_rank():
    row = dict(host='dodo', bytes=120 << 30, boot_id='boot', age_seconds=0.5,
               carveout_bytes=2 << 20, cached=False)
    assert golden.spark_plan.validate_samples([row], ['dodo']) == [row]
    for rows in ([], [dict(row, host='emu')], [dict(row, bytes=0)], [dict(row, boot_id='')],
                 [dict(row, carveout_bytes=1)], [dict(row, age_seconds=float('nan'))]):
        with pytest.raises(ValueError, match='Spark memory measurement'):
            golden.spark_plan.validate_samples(rows, ['dodo'])


def test_rank_limits_credit_only_enabled_attic_and_check_overflow(monkeypatch):
    rows = [dict(host='dodo', bytes=120 << 30, boot_id='boot', age_seconds=0,
                 carveout_bytes=2 << 20, cached=False)]
    monkeypatch.setattr(golden.spark_plan, 'sample', lambda *a: rows)
    measured, budgets = golden.spark_plan.rank_limits(golden.REPO, ['dodo'], {}, None)
    assert budgets == [(120 << 30) + (2 << 20)] and measured == rows
    measured, budgets = golden.spark_plan.rank_limits(golden.REPO, ['dodo'], {'--spark-carveout': 'off'}, None)
    assert budgets == [120 << 30] and measured[0]['carveout_bytes'] == 0
    rows[0]['bytes'] = 2**64 - 1
    with pytest.raises(ValueError, match='supported byte range'):
        golden.spark_plan.rank_limits(golden.REPO, ['dodo'], {}, None)


def test_spark_plan_and_coordinator_share_measurements(spark_env, monkeypatch):
    hosts = ['dodo', 'emu']
    monkeypatch.setenv('STUB_RUN_OUTPUT', PASSED)
    args = family_spark_argv(spark_env)
    args[args.index('--spark-hosts') + 1] = ','.join(hosts)
    assert golden.main(args) == 0
    receipt = json.loads(next(spark_env['home'].glob('Developer/cuteafd/peerswarm.state/caches/builds/gr/golden/a/r1/argv.json')).read_text())
    golden_argv = receipt['golden']
    rows = json.loads(golden_argv[golden_argv.index('--spark-memory-samples') + 1])
    assert [r['host'] for r in rows] == hosts
    assert [w['worker_budget_bytes'] for w in receipt['workers']] == [r['bytes'] for r in rows]
    assert [w['argv'][w['argv'].index('--device-budget-bytes') + 1] for w in receipt['workers']] == [
        str(r['bytes']) for r in rows]


def test_explicit_config_cap_skips_probe_and_reaches_both_processes(spark_env, monkeypatch):
    with spark_env['config'].open('a') as config:
        config.write('\nSPARK_MEMORY_CAP=80GiB\n')
    monkeypatch.setattr(golden.spark_plan, 'sample', lambda *a: pytest.fail('capped arm probed memory'))
    assert golden.main(family_spark_argv(spark_env)) == 0
    receipt = json.loads(next(spark_env['home'].glob('Developer/cuteafd/peerswarm.state/caches/builds/gr/golden/a/r1/argv.json')).read_text())
    assert receipt['spark_memory_policy'] == ['--spark-memory-cap', '80GiB']
    assert receipt['spark_memory_samples'] is None
    for cmd in [receipt['golden'], receipt['workers'][0]['argv']]:
        assert cmd[cmd.index('--spark-memory-cap') + 1] == '80GiB'
        assert '--spark-memory-samples' not in cmd
    assert receipt['workers'][0]['worker_budget_bytes'] == 80 << 30


def test_default_repo_config_supplies_topology_only(spark_env, monkeypatch):
    actual_default = golden.REPO / 'cuteafd.config'
    private_default = spark_env['tmp'] / 'golden-default.config'
    lines = [line for line in actual_default.read_text().splitlines()
             if not line.startswith('SPARK_MEMORY_CAP=')]
    private_default.write_text('\n'.join([*lines, 'SPARK_MEMORY_CAP=83GiB', '']))
    read_config = golden.cards.config
    # Inject only the file used at the default path; keep the actual config parser.
    monkeypatch.setattr(golden.cards, 'config', lambda path:
                        read_config(private_default if Path(path) == actual_default else path))
    args = family_spark_argv(spark_env)
    index = args.index('--config')
    del args[index:index+2]
    assert golden.main(args) == 0
    receipt = json.loads(next(spark_env['home'].glob('Developer/cuteafd/peerswarm.state/caches/builds/gr/golden/a/r1/argv.json')).read_text())
    assert receipt['spark_memory_policy'] == []
    assert receipt['workers'][0]['worker_budget_bytes'] == receipt['spark_memory_samples'][0]['bytes']


def test_worker_cgroup_cannot_replace_measured_budget(spark_env, capsys):
    assert golden.main(spark_argv(spark_env, '--worker-memory-bytes', str(101 << 30))) == 2
    assert 'must exceed worker budget' in capsys.readouterr().err
    assert not runs(spark_env)


def test_idle_readings_only_at_launch_and_no_cached_substitution(spark_env, monkeypatch, capsys):
    def busy(repo, hosts):
        return [dict(host=h, bytes=100 << 30, boot_id='test', age_seconds=1, cached=True,
                     carveout_bytes=0) for h in hosts]
    monkeypatch.setattr(golden.spark_plan, 'sample', busy)
    assert golden.main(spark_argv(spark_env, '--dry-run')) == 0
    assert golden.main(spark_argv(spark_env)) == 2
    assert 'busy at launch' in capsys.readouterr().err
    assert not runs(spark_env)


def test_each_arm_uses_its_current_budget_and_partial_native_selection(spark_env, monkeypatch):
    original = golden.spark_plan.sample
    calls = []
    def measure(repo, hosts):
        calls.append(tuple(hosts))
        return [dict(row, bytes=row['bytes'] + len(calls)*1024, carveout_bytes=2 << 20)
                for row in original(repo, hosts)]
    monkeypatch.setattr(golden.spark_plan, 'sample', measure)
    monkeypatch.setenv('STUB_RUN_OUTPUT', PASSED)
    assert golden.main(spark_argv(spark_env, '--arm', 'b=i1:s1', '--worker-arg=--exlr8-manifest=example')) == 0
    assert len(calls) == 2
    files = sorted(spark_env['home'].glob('Developer/cuteafd/peerswarm.state/caches/builds/gr/golden/*/r1/argv.json'))
    assert len(files) == 2
    for count, path in enumerate(files, 1):
        record = json.loads(path.read_text())
        assert record['expert_layers'] == [3]
        for rank, worker in enumerate(record['workers']):
            assert worker['worker_budget_bytes'] == ((100 + rank) << 30) + (2 << 20) + count * 1024
            assert '--exlr8-manifest=example' in worker['argv']


def test_dry_run_reports_locks_without_argv_and_takes_nothing(spark_env, monkeypatch, capsys):
    taken = []
    monkeypatch.setattr(golden.hwlock, 'hold', lambda *a, **k: taken.append(a))
    assert golden.main(spark_argv(spark_env, '--dry-run')) == 0
    out = capsys.readouterr().out
    assert '# locks (fair queue, in order): sparks,gpu1,rhea,moa' in out
    assert 'native_step5_layer_chain' not in out
    assert 'golden-run: preflight pass' in out
    assert not taken and not runs(spark_env)
    assert not any(c[:2] == ['run', '-d'] for c in docker_calls(spark_env))
    assert not (spark_env['home'] / 'Developer/cuteafd/peerswarm.state/caches/builds/gr/golden').exists()


def family_spark_argv(env, *options, golden_args=()):
    return SPARK_BASE + ['--model', 'org/model', '--arm', 'a=i1:s1', '--gpus', '1',
                         '--config', str(env['config']), '--spark-hosts', 'dodo', '--expert-layers', '3',
                         '--worker-poll', '0.05',
                         *options, '--', '--snapshot', '{snapshot}', '--peers', '{peers}', *golden_args]


@pytest.mark.parametrize('options,golden_args,expected', [
    ([], ['--core-view', 'k8-compact'], 'k8-compact'),
    (['--env', 'CUTEAFD_CORE_VIEW=k6-compact'], ['--core-view=k8-compact'], 'k8-compact'),
    (['--arm-arg=a:--core-view', '--arm-arg=a:fp8-compact'], [], 'fp8-compact'),
    (['--env', 'CUTEAFD_CORE_VIEW=k6-compact'], [], 'k6-compact'),
    (['--worker-arg=--core-view=k8-compact'], ['--core-view', 'k8-compact'], 'k8-compact'),
    (['--worker-env', 'CUTEAFD_CORE_VIEW=k8-compact'], ['--core-view', 'k8-compact'], 'k8-compact'),
    ([], [], None),
])
def test_worker_core_view_argv(spark_env, options, golden_args, expected):
    if expected is not None:
        (spark_env['tmp'] / 'hub/models--org--model/snapshots/rev1/cuteafd-mc.json').write_text('{}')
    assert golden.main(family_spark_argv(spark_env, *options, golden_args=golden_args)) == 0
    command = next(shlex.split(c) for _, c in ssh_calls(spark_env) if 'expertd-native' in c)
    view_options = [a for a in command if a == '--core-view' or a.startswith('--core-view=')]
    assert len(view_options) == (1 if expected is not None else 0)
    if expected is not None:
        assert ('--core-view=' + expected in command or
                command[command.index('--core-view') + 1] == expected)
    else:
        assert not any(a.startswith('CUTEAFD_CORE_VIEW=') for a in command)


def test_core_view_per_arm(spark_env, capsys):
    (spark_env['tmp'] / 'hub/models--org--model/snapshots/rev1/cuteafd-mc.json').write_text('{}')
    argv = family_spark_argv(spark_env, '--arm', 'b=i1:s1', '--env', 'CUTEAFD_CORE_VIEW=k8-compact',
                             '--arm-env', 'b:CUTEAFD_CORE_VIEW=k6-compact', '--dry-run')
    assert golden.main(argv) == 0
    out = capsys.readouterr().out
    assert '# arm a worker argv: --core-view k8-compact' in out
    assert '# arm b worker argv: --core-view k6-compact' in out
    assert not runs(spark_env)
    assert not any(c[:2] == ['run', '-d'] for c in docker_calls(spark_env))


@pytest.mark.parametrize('options,golden_args,source,expected', [
    (['--worker-arg=--core-view', '--worker-arg=k6-compact'], ['--core-view=k8-compact'],
     '--worker-arg --core-view', 'k8-compact'),
    (['--arm-env', 'a:CUTEAFD_CORE_VIEW=k8-compact', '--worker-env', 'CUTEAFD_CORE_VIEW=k6-compact'], [],
     'worker CUTEAFD_CORE_VIEW', 'k8-compact'),
    (['--worker-env', 'CUTEAFD_CORE_VIEW=k8-compact', '--arm-worker-env', 'a:CUTEAFD_CORE_VIEW=k6-compact'],
     ['--core-view=k8-compact'], 'worker CUTEAFD_CORE_VIEW', 'k8-compact'),
    (['--worker-arg=--core-view=k8-compact'], [], '--worker-arg --core-view', 'original'),
])
def test_core_view_mismatch_refused_before_preflight(spark_env, options, golden_args, source, expected, capsys):
    assert golden.main(family_spark_argv(spark_env, *options, golden_args=golden_args)) == 2
    err = capsys.readouterr().err
    assert f'arm a: {source}=' in err
    assert f'disagrees with coordinator core view {expected!r}' in err
    assert not docker_calls(spark_env) and not ssh_calls(spark_env)


@pytest.mark.parametrize('options,expected', [
    (['--arm-env', 'a:CUTEAFD_CORE_VIEW=k8-compact'], 'k8-compact'),
    (['--worker-arg=--core-view=k6-compact'], 'k6-compact'),
    (['--expert-layers', '6', '--worker-arg=--core-view=k{expert_layers}-compact'], 'k6-compact'),
])
def test_native_core_view_env_or_manual_override(spark_env, options, expected, capsys):
    assert golden.main(spark_argv(spark_env, *options, '--dry-run')) == 0
    assert f'# arm a worker argv: --core-view {expected}' in capsys.readouterr().out


def test_spark_hosts_without_lanes_in_config(spark_env, capsys):
    spark_env['config'].write_text('SPARK_0_HOST=dodo\nSPARK_0_LANE_A=10.9.0.1\n')
    assert golden.main(spark_argv(spark_env)) == 2
    assert 'no SPARK_i_HOST/SPARK_i_LANE_A for emu, rhea, moa' in capsys.readouterr().err


def test_fixture_generation_command_mode(env, monkeypatch):
    write_slot(env['home'], 'i1')
    monkeypatch.setenv('STUB_RUN_ENV', str(env['tmp'] / 'run-env.json'))
    fixtures = env['home'] / 'Developer/cuteafd/peerswarm.state/caches/builds/gr/fixtures/chain'
    argv = SPARK_BASE + ['--model', 'org/model', '--arm', 'a=i1:s1', '--gpus', '1', '--command',
                         '--fixtures', str(fixtures), '--fixtures-writable',
                         '--env', 'CUTEAFD_STEP5_CHAIN_FIXTURE_DIR={fixtures}', '--env', 'CARGO_TARGET_DIR={fixtures}',
                         '--env', 'STEP5_QUANT_SNAPSHOT={snapshot}', '--env', 'STEP5_REFERENCE_SNAPSHOT={hub}/models--x/snapshots/r',
                         '--', 'python3', '-m', 'pytest', '-q', 'python/tests/test_step5_chain_fixture.py']
    assert golden.main(argv) == 0
    assert fixtures.is_dir()
    call = runs(env)[0]
    mounts = [call[i + 1] for i, a in enumerate(call) if a == '-v']
    assert f'{fixtures}:{fixtures}' in mounts  # writable
    assert any(m.endswith('/coordinator/workspace:/workspace/cuteafd:ro') for m in mounts)
    assert '--network' not in call and call[call.index('-w') + 1] == '/workspace/cuteafd'
    assert call[-5:] == ['python3', '-m', 'pytest', '-q', 'python/tests/test_step5_chain_fixture.py']
    run_env = json.loads((env['tmp'] / 'run-env.json').read_text())
    assert run_env['CUTEAFD_STEP5_CHAIN_FIXTURE_DIR'] == str(fixtures) == run_env['CUTEAFD_GOLDEN_FIXTURES']
    assert run_env['STEP5_QUANT_SNAPSHOT'] == str(env['tmp'] / 'hub/models--org--model/snapshots/rev1')
    assert run_env['STEP5_REFERENCE_SNAPSHOT'] == str(env['tmp'] / 'hub/models--x/snapshots/r')
    assert run_env['PYTHONDONTWRITEBYTECODE'] == '1' and '/workspace/cuteafd/python/reference' in run_env['PYTHONPATH']
    assert 'CUTEAFD_GOLDEN_PEERS' not in run_env


def write_reference(directory, rows):
    import struct
    directory.mkdir(parents=True, exist_ok=True)
    (directory / 'tokens.bin').write_bytes(struct.pack(f'<{len(rows)}I', *range(len(rows))))
    (directory / 'logits.bin').write_bytes(b''.join(struct.pack(f'<{len(r)}f', *r) for r in rows))
    return directory


@pytest.mark.parametrize('rows,match', [
    ([[0.0] * 8] * 3, 'all 3 x 8 logits are zero (a shape-only placeholder)'),
    ([[1.0, 2.0, 0.0, 0.0], [3.5] * 4], 'row 1 is constant (every logit is 3.5)'),
    ([[0.0] * 4, [1.0, 2.0, 3.0, 4.0]], 'row 0 is constant (every logit is 0.0)'),
    ([[1.0, 2.0, 3.0, 4.0], [1.0, float('nan'), 0.0, 0.0]], 'row 1 column 1 is non-finite'),
    ([[1.0, float('inf'), 0.0, 0.0]], 'row 0 column 1 is non-finite'),
])
def test_golden_refuses_uninformative_reference_before_the_queue(env, capsys, rows, match):
    """#2719: an all-zero / constant / non-finite logits.bin fails at preflight, naming the file."""
    write_slot(env['home'], 'i1')
    ref = write_reference(env['tmp'] / 'ref', rows)
    for argv in (BASE + ['--arm', 'a=i1:s1', '--gpus', '1', '--', '--snapshot', '{snapshot}', '--golden', str(ref),
                         '--skip-routed-experts', '--nll'],
                 BASE + ['--arm', 'a=i1:s1', '--gpus', '1', '--fixtures', str(ref), '--', '--snapshot', '{snapshot}',
                         '--golden={fixtures}', '--skip-routed-experts', '--nll']):
        assert golden.main(argv) == 2
        err = capsys.readouterr().err
        assert match in err and str(ref / 'logits.bin') in err, err
    assert not runs(env) and not list(env['locks'].iterdir())


def test_golden_accepts_informative_reference_and_skips_other_layouts(env, tmp_path):
    ref = write_reference(tmp_path / 'ok', [[0.0, 0.0, 0.0, -1e-30], [5.0, 4.0, 3.0, 2.0]])
    golden.check_reference_logits(ref)
    golden.check_reference_logits(tmp_path / 'missing')  # a fresh dump target or fidelity set
    (tmp_path / 'fidelity').mkdir()
    (tmp_path / 'fidelity/a00.safetensors').write_bytes(b'x')
    golden.check_reference_logits(tmp_path / 'fidelity')
    (ref / 'logits.bin').write_bytes(b'\0' * 12)
    with pytest.raises(ValueError, match='not \\[2 tokens, vocab\\] F32 rows'):
        golden.check_reference_logits(ref)
    assert golden.golden_reference_dirs(['--golden', '/a', '--golden=/b', '--golden', '{fixtures}', '--x']) \
        == [Path('/a'), Path('/b')]
    # A writable fixture directory is being generated; its placeholder state is not scored.
    many = write_reference(tmp_path / 'chunked', [[float(i), 1.0, 2.0] for i in range(9)])
    old = golden.REFERENCE_CHUNK
    try:
        golden.REFERENCE_CHUNK = 24  # two rows per read: rows span several chunks
        golden.check_reference_logits(many)
        (many / 'logits.bin').write_bytes((many / 'logits.bin').read_bytes()[:-12] + b'\0' * 12)
        with pytest.raises(ValueError, match='row 8 is constant'):
            golden.check_reference_logits(many)
    finally:
        golden.REFERENCE_CHUNK = old


@pytest.mark.parametrize('extra,match', [
    (['--fixtures-writable'], 'needs --fixtures'),
    (['--fixtures', '/tmp/elsewhere', '--fixtures-writable'], 'must be under'),
    (['--fixtures', 'TASK/golden/x', '--fixtures-writable'], 'outside golden/'),
    (['--fixtures', 'TASK/fx', '--fixtures-writable', '--spark-hosts', 'dodo'], 'GPU-only'),
    (['--expert-layers', '3'], 'need --spark-hosts'),
    (['--arm-worker-env', 'a:K=V'], 'need --spark-hosts'),
    (['--spark-hosts', 'dodo', '--arm-worker-env', 'zz:K=V'], 'names no arm'),
    (['--worker-memory-bytes', '115964116992'], 'need --spark-hosts'),
    (['--arm-arg', 'zz:--x'], 'names no arm'),
    (['--spark-hosts', 'dodo', '--worker-memory-bytes', '0'], '--worker-memory-bytes must be positive'),
    (['--fixtures', 'relative/dir'], 'absolute'),
])
def test_fixture_and_spark_argument_refusals(env, capsys, extra, match):
    write_slot(env['home'], 'i1')
    task = str(env['home'] / 'Developer/cuteafd/peerswarm.state/caches/builds/gr')
    extra = [e.replace('TASK', task) for e in extra]
    argv = SPARK_BASE + ['--model', 'org/model', '--arm', 'a=i1:s1', '--command', *extra, '--', 'true']
    assert golden.main(argv) == 2
    assert match in capsys.readouterr().err
    assert not runs(env)


def test_kimi_golden_routes_to_its_subcommand():
    args = ['--snapshot', '{snapshot}', '--windows', '/panel', '--peers', '{peers}']
    assert golden.golden_args('kimi', args, sparks=True) == ['kimi-golden', *args]


def test_muse_golden_routes_packing_and_worker_arguments():
    args = ['--snapshot', '{snapshot}', '--golden', '/reference', '--packed-check', '4',
            '--prefill-packing', 'unrestricted', '--peers', '{peers}']
    assert golden.golden_args('muse', args, sparks=True) == ['muse-golden', *args]
    with pytest.raises(ValueError, match='Spark peers come from'):
        golden.golden_args('muse', args, sparks=False)


def test_muse_command_runs_from_sealed_slot_without_sparks(env):
    write_slot(env['home'], 'i1')
    command = ['python3', '-m', 'pytest', '-q',
               'python/tests/test_dense_trellis_k6_exports.py::test_muse_f32_head_chunk_row_invariance']
    argv = ['--task', 'gr', '--family', 'muse', '--model', 'org/model', '--arm', 'a=i1:s1',
            '--gpus', '0', '--command', '--env', 'CUTEAFD_MUSE_HEAD_GPU_TEST=1', '--', *command]
    assert golden.main(argv) == 0
    call = runs(env)[0]
    assert call[-len(command):] == command
    assert call[call.index('-w') + 1] == '/workspace/cuteafd'
    assert '--network' not in call
    assert any('/coordinator/workspace:/workspace/cuteafd:ro' in arg for arg in call)
    record = json.loads((env['home'] / 'Developer/cuteafd/peerswarm.state/caches/builds/gr/golden/a/r1/argv.json').read_text())
    assert record['mode'] == 'command' and record['gpus'] == [0]
    assert record['arm_env']['CUTEAFD_MUSE_HEAD_GPU_TEST'] == '1'


def test_dense_native_test_without_sparks(env, monkeypatch):
    write_slot(env['home'], 'i1')
    monkeypatch.setenv('STUB_RUN_OUTPUT', PASSED.replace('layer_chain', 'dense_chain'))
    test = env['tmp'] / 'chain-test'
    test.write_text('#!/bin/sh\n')
    test.chmod(0o755)
    fixtures = env['tmp'] / 'fixtures'
    fixtures.mkdir()
    order = []
    real_hold = golden.hwlock.hold
    monkeypatch.setattr(golden.hwlock, 'hold', lambda names, *a, **k: (order.append(list(names)), real_hold(names, *a, **k))[1])
    argv = SPARK_BASE + ['--model', 'org/model', '--arm', 'a=i1:s1', '--gpus', '1', '--native-test', str(test),
                         '--fixtures', str(fixtures), '--', 'families::step5::chain::tests::native_step5_dense_chain',
                         '--exact', '--ignored']
    assert golden.main(argv) == 0
    assert order == [['gpu1']]
    call = runs(env)[0]
    mounts = [call[i + 1] for i, a in enumerate(call) if a == '-v']
    assert f'{fixtures}:{fixtures}:ro' in mounts and '--network' not in call


def test_rdma_loopback_native_test_without_sparks(env, monkeypatch):
    write_slot(env['home'], 'i1')
    monkeypatch.setenv('STUB_RUN_OUTPUT', PASSED)
    test = env['tmp'] / 'loopback-test'
    test.write_text('#!/bin/sh\n')
    test.chmod(0o755)
    argv = SPARK_BASE + ['--model', 'org/model', '--arm', 'a=i1:s1', '--gpus', '1', '--native-test', str(test),
                         '--rdma', '--', 'transport::tests::loopback', '--exact', '--ignored']
    assert golden.main(argv) == 0
    call = runs(env)[0]
    assert '--network' in call and '--device=/dev/infiniband' in call


def test_spark_port_checked_only_at_grant():
    """A run queued behind another golden must not fail preflight on its port."""
    import inspect
    source = inspect.getsource(golden.check_spark)
    assert "if at_grant else '-'" in source
    assert "if port!='-':" in golden.REMOTE_CHECK
    assert inspect.signature(golden.preflight).parameters['at_grant'].default is True


def test_namespace_root_keeps_mount_loading_paths_identical(env, monkeypatch):
    root = env['tmp'] / 'namespace'
    snapshot = root / 'hf-home/hub/models--org--model/snapshots/rev1'
    snapshot.mkdir(parents=True)
    (snapshot / 'config.json').write_text('{"vocab_size": 8}')
    monkeypatch.setenv('CUTEAFD_NAMESPACE_ROOT', str(root))
    monkeypatch.setenv('CUTEAFD_HF_HUB', str(root / 'hf-home/hub'))
    host, container, extra = golden.resolve_model(str(snapshot))
    assert str(host) == container == str(snapshot)
    assert not extra
    assert (Path(container) / 'config.json').read_bytes() == (host / 'config.json').read_bytes()
    assert golden.hub_root() == root / 'hf-home/hub'


def test_command_mode_does_not_auto_mount_host_executables_and_prefers_usr_local_bin(env):
    write_slot(env['home'], 'i1')
    host_exe = env['tmp'] / 'host-nsys'
    host_exe.write_text('#!/bin/sh\n')
    host_exe.chmod(0o755)
    data_file = env['tmp'] / 'inputs.bin'
    data_file.write_bytes(b'data')
    argv = BASE + ['--arm', 'a=i1:s1', '--gpus', '1', '--command', '--',
                   '/usr/local/bin/nsys', '/usr/bin/env', str(host_exe), f'--input={data_file}']
    assert golden.main(argv) == 0
    call = runs(env)[0]
    mounts = [call[i + 1] for i, a in enumerate(call) if a == '-v']
    assert not any('/usr/local/bin/nsys:' in m for m in mounts)
    assert not any('/usr/bin/env:' in m for m in mounts)
    assert f'{host_exe}:{host_exe}:ro' not in mounts
    assert f'{data_file}:{data_file}:ro' in mounts
    assert call[-4:] == ['/usr/local/bin/nsys', '/usr/bin/env', str(host_exe), f'--input={data_file}']
    path_env = next(call[i + 1].split('=', 1)[1] for i, a in enumerate(call)
                    if a == '-e' and call[i + 1].startswith('PATH=')).split(':')
    assert path_env.index('/usr/local/bin') < path_env.index('/usr/local/cuda/bin')

    # Explicit --mount mounts a host executable when the caller asks for it.
    explicit = BASE + ['--arm', 'a=i1:s1', '--gpus', '1', '--command', '--overwrite',
                       '--mount', str(host_exe), '--', str(host_exe)]
    assert golden.main(explicit) == 0
    mounts = [runs(env)[-1][i + 1] for i, a in enumerate(runs(env)[-1]) if a == '-v']
    assert f'{host_exe}:{host_exe}:ro' in mounts


CLI_HELP = """Usage: cuteafd glm-golden --snapshot <SNAPSHOT>
Options:
      --snapshot <SNAPSHOT>
      --device <DEVICE> [default: 0]
      --split-device <SPLIT_DEVICE>
      --skip-routed-experts
      --nll
      --trace <TRACE>
      --golden <GOLDEN>
      --save-logits <SAVE_LOGITS>
      --resume-at <RESUME_AT>
      --resume-span <RESUME_SPAN>
      --resume-decode <RESUME_DECODE>
      --peers <PEERS>
      --core-view <CORE_VIEW> [default: original]
      --prefill-rows <PREFILL_ROWS>
      --prefill-waves <PREFILL_WAVES>
"""


def test_sealed_help_has_no_gpu_or_host_network(monkeypatch, tmp_path):
    commands = []
    def run(cmd, **kwargs):
        commands.append(cmd)
        return subprocess.CompletedProcess(cmd, 0, CLI_HELP, '')
    monkeypatch.setattr(golden, 'run', run)
    assert golden.sealed_help({'root': str(tmp_path), 'image_id': IMAGE}, 'glm-golden') == CLI_HELP
    cmd = commands[0]
    assert '--gpus' not in cmd and '--device' not in cmd
    assert cmd[cmd.index('--network') + 1] == 'none'
    assert cmd[-2:] == ['glm-golden', '--help']
    assert cmd[cmd.index('--entrypoint') + 1] == '/usr/bin/timeout'
    assert cmd[cmd.index(IMAGE) + 1] == '45'


@pytest.mark.parametrize('args,message', [
    (['--snapshot', '{snapshot}', '--max-context', '4096'], 'unrecognized arguments'),
    (['--nll'], '--dump-dir'),
    (['--dump-dir', '{out}/dump', '--device', '0'], 'unrecognized arguments'),
])
def test_sealed_cli_refusals_precede_lock(env, monkeypatch, capsys, args, message):
    write_slot(env['home'], 'i1')
    help_text = CLI_HELP if '--max-context' in args else (
        'Usage: cuteafd dsv4-golden --dump-dir <DUMP_DIR>\nOptions:\n      --dump-dir <DUMP_DIR>\n      --nll\n')
    monkeypatch.setattr(golden, 'sealed_help', lambda *a: help_text)
    taken = []
    monkeypatch.setattr(golden.hwlock, 'hold', lambda *a, **k: taken.append(a))
    assert golden.main(BASE + ['--arm', 'a=i1:s1', '--', *args]) == 2
    assert message in capsys.readouterr().err
    assert not taken and not runs(env)


def test_v41_uses_rtx_gpus_not_device(env, monkeypatch, capsys):
    write_slot(env['home'], 'i1')
    text = 'Usage: cuteafd v41-golden\nOptions:\n      --rtx-gpus <RTX_GPUS> [default: 1]\n'
    monkeypatch.setattr(golden, 'sealed_help', lambda *a: text)
    args = BASE.copy()
    args[3] = 'v41'
    assert golden.main(args + ['--arm', 'a=i1:s1', '--preflight-only', '--', '--device', '0']) == 2
    assert 'unrecognized arguments' in capsys.readouterr().err
    assert golden.main(args + ['--arm', 'a=i1:s1', '--preflight-only', '--', '--rtx-gpus', '1']) == 0


def test_physical_gpu_one_is_logical_zero(env, capsys):
    write_slot(env['home'], 'i1')
    base = BASE + ['--arm', 'a=i1:s1', '--gpus', '1', '--preflight-only', '--', '--snapshot', '{snapshot}']
    assert golden.main(base + ['--device', '1']) == 2
    assert 'container-visible logical ordinal' in capsys.readouterr().err
    assert golden.main(base + ['--device', '0']) == 0


@pytest.mark.parametrize('flag,value', [('--prefill-rows', '80'), ('--prefill-rows', '4160'),
                                       ('--prefill-waves', '5')])
def test_invalid_prefill_shape_precedes_lock(env, monkeypatch, capsys, flag, value):
    write_slot(env['home'], 'i1')
    taken = []
    monkeypatch.setattr(golden.hwlock, 'hold', lambda *a, **k: taken.append(a))
    assert golden.main(BASE + ['--arm', 'a=i1:s1'] + GOLDEN + [flag, value]) == 2
    assert flag in capsys.readouterr().err
    assert not taken and not runs(env)


def test_sparknest_requires_rdma_before_lock(env, monkeypatch, capsys):
    write_slot(env['home'], 'i1')
    monkeypatch.setenv('CUTEAFD_NAMESPACE_ROOT', str(env['tmp'] / 'hub'))
    base = BASE + ['--arm', 'a=i1:s1', '--preflight-only']
    assert golden.main(base + GOLDEN) == 2
    assert 'add --rdma' in capsys.readouterr().err
    assert golden.main(base + ['--rdma'] + GOLDEN) == 0


def test_missing_reference_env_derived_from_sealed_image(env, monkeypatch):
    write_slot(env['home'], 'i1')
    monkeypatch.delenv('CUTEAFD_REFERENCE_IMAGE', raising=False)
    monkeypatch.delenv('CUTEAFD_REFERENCE_IMAGE_SHA256', raising=False)
    assert golden.main(BASE + ['--arm', 'a=i1:s1'] + GOLDEN) == 0
    record = json.loads((env['home'] / 'Developer/cuteafd/peerswarm.state/caches/builds/gr/golden/a/r1/argv.json').read_text())
    assert record['env']['CUTEAFD_REFERENCE_IMAGE'] == IMAGE
    assert record['env']['CUTEAFD_REFERENCE_IMAGE_SHA256'] == IMAGE


def test_v41_prefill_uses_live_row_floor(env, monkeypatch, capsys):
    write_slot(env['home'], 'i1')
    text = 'Usage: cuteafd v41-golden\nOptions:\n      --prefill-batch-tokens <ROWS>\n        [default: 80]\n'
    monkeypatch.setattr(golden, 'sealed_help', lambda *a: text)
    args = BASE.copy()
    args[3] = 'v41'
    args += ['--arm', 'a=i1:s1', '--preflight-only', '--', '--prefill-batch-tokens']
    assert golden.main(args + ['80']) == 2
    assert 'page-aligned' in capsys.readouterr().err
    assert golden.main(args + ['128']) == 2
    assert 'live rows' in capsys.readouterr().err
    assert golden.main(args + ['256']) == 0


def test_arm_specific_cli_options_are_validated(env, capsys):
    write_slot(env['home'], 'i1')
    assert golden.main(BASE + ['--arm', 'a=i1:s1', '--arm-arg', 'a:--max-context',
                               '--arm-arg', 'a:4096', '--preflight-only'] + GOLDEN) == 2
    assert '--max-context' in capsys.readouterr().err


def test_dump_dir_is_required_and_writable(env, monkeypatch):
    write_slot(env['home'], 'i1')
    text = 'Usage: cuteafd dsv4-golden --dump-dir <DUMP_DIR>\nOptions:\n      --dump-dir <DUMP_DIR>\n'
    monkeypatch.setattr(golden, 'sealed_help', lambda *a: text)
    assert golden.main(BASE + ['--arm', 'a=i1:s1', '--preflight-only', '--',
                               '--dump-dir', '{out}/dump']) == 0


def test_clap_multiline_defaults_and_optional_values():
    text = """Usage: cuteafd glmf-golden [OPTIONS] --snapshot <SNAPSHOT>

Options:
      --snapshot <SNAPSHOT>
          Checkpoint snapshot directory

      --expert-usage[=<EXPERT_USAGE>]
          Count routes
          [default: true]
          [possible values: true, false]

      --prefill-rows <PREFILL_ROWS>
          Rows; zero selects automatic resolution
          [default: 0]

      --prefill-waves <PREFILL_WAVES>
          Waves; zero selects automatic resolution
          [default: 0]

      --resume-at <RESUME_AT>
          --resume-at accepts multiple positions.

  -h, --help
          Print help
"""
    state = dict(golden=['glmf-golden', '--snapshot', '{snapshot}', '--expert-usage=false'],
                 family='glmf', gpus=[1], snapshot_container='/model', hub='/hub', sparks=None)
    golden.validate_golden_cli(state, {}, text)
    parser, defaults = golden.cli_from_help(text)
    assert defaults['--prefill-rows'] == '0'
    assert parser.parse_args(['--snapshot', '/model', '--expert-usage=false']).expert_usage == 'false'
    assert parser.parse_args(['--snapshot', '/model', '--expert-usage']).expert_usage is None


def test_arm_dump_dir_must_be_writable(env, monkeypatch, capsys):
    write_slot(env['home'], 'i1')
    text = 'Usage: cuteafd dsv4-golden --dump-dir <DUMP_DIR>\nOptions:\n      --dump-dir <DUMP_DIR>\n      --nll\n'
    monkeypatch.setattr(golden, 'sealed_help', lambda *a: text)
    assert golden.main(BASE + ['--arm', 'a=i1:s1', '--arm-arg', 'a:--dump-dir',
                               '--arm-arg', 'a:/readonly/dump', '--preflight-only', '--', '--nll']) == 2
    assert 'write outputs under the arm directory' in capsys.readouterr().err


def test_sealed_help_failure_does_not_print_argv(env, monkeypatch, capsys):
    write_slot(env['home'], 'i1')
    def failed(*args):
        raise subprocess.CalledProcessError(2, ['private-program', 'private-argument'])
    monkeypatch.setattr(golden, 'sealed_help', failed)
    assert golden.main(BASE + ['--arm', 'a=i1:s1', '--preflight-only'] + GOLDEN) == 2
    error = capsys.readouterr().err
    assert 'sealed CLI/container check failed' in error
    assert 'private-program' not in error and 'private-argument' not in error


def test_required_native_library_is_supplied_by_slot_environment():
    text = 'Usage: cuteafd golden --native-lib <NATIVE_LIB> --golden <GOLDEN>\nOptions:\n' + (
        '      --native-lib <NATIVE_LIB>\n      --golden <GOLDEN>\n')
    parser, _ = golden.cli_from_help(text)
    assert parser.parse_args(['--golden', '/golden']).native_lib is None
    with pytest.raises(ValueError, match='--golden'):
        parser.parse_args([])


def test_hidden_diagnostic_flags_are_accepted():
    text = 'Usage: cuteafd glm-golden --snapshot <SNAPSHOT>\nOptions:\n      --snapshot <SNAPSHOT>\n      --nll\n'
    parser, _ = golden.cli_from_help(text)
    assert parser.parse_args(['--snapshot', '/m', '--skip-routed-experts']).skip_routed_experts
    with pytest.raises(ValueError, match='--not-a-flag'):
        parser.parse_args(['--snapshot', '/m', '--not-a-flag'])


def test_hidden_flag_lists_cover_every_hidden_daemon_arg():
    """Every `#[arg(long, hide = true)]` daemon field must be in exactly one list
    (or be a launcher-only option golden runs never pass)."""
    import re as _re
    root = Path(__file__).resolve().parents[2] / 'rust/crates/cuteafd-daemon/src'
    launcher_only = {'--peer-expert-ranges', '--deprecated-peer-expert-ranges'}
    found = {}
    for path in root.rglob('*.rs'):
        text = path.read_text()
        for m in _re.finditer(r'#\[arg\(([^\]]*hide = true[^\]]*)\)\]\s*(?:///[^\n]*\n\s*)*pub (\w+): ([^,\n]+)', text):
            attrs, name, ty = m.groups()
            explicit = _re.search(r'long = "([\w-]+)"', attrs)
            flag = '--' + (explicit[1] if explicit else name.replace('_', '-'))
            found[flag] = ty.strip()
    assert found, 'no hidden daemon args found (pattern drift)'
    for flag, ty in found.items():
        if flag in launcher_only:
            continue
        expected = golden.HIDDEN_FLAGS if ty == 'bool' else golden.HIDDEN_OPTIONS
        assert flag in expected, f'{flag} ({ty}) is hidden in the daemon but missing from golden-run'
    for flag in golden.HIDDEN_FLAGS + golden.HIDDEN_OPTIONS:
        assert flag in found, f'{flag} is listed in golden-run but no daemon declares it hidden'


def test_hidden_options_take_an_operand():
    text = 'Usage: cuteafd glmf-golden --snapshot <SNAPSHOT>\nOptions:\n      --snapshot <SNAPSHOT>\n'
    parser, _ = golden.cli_from_help(text)
    parsed = parser.parse_args(['--snapshot', '/m', '--save-logits', '/out/l', '--skip-experts'])
    assert parsed.save_logits == '/out/l' and parsed.skip_experts


# --------------------------------------------------------------------------- --sm121-host

STUB_SMI = '#!/bin/sh\nprintf "%s\\n" "${STUB_SMI:-NVIDIA GB10, 12.1}"\n'
SM121_BASE = ['--task', 'gr', '--family', 'glmf', '--model', 'org/model', '--arm', 'a=i1:s1']
SELFTEST = ['python3', '-u', 'native/tests/block_dspark_selftest.py', '/opt/cuteafd/lib/libcuteafd_native.so']


def elf(path, machine=183):
    """A minimal ELF header: e_machine 183 is aarch64, 62 x86-64."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b'\x7fELF\x02\x01\x01' + b'\0' * 11 + machine.to_bytes(2, 'little') + b'\0' * 44)
    path.chmod(0o755)
    return path


@pytest.fixture
def sm121_env(env, monkeypatch):
    """A Spark leg sealed on the build seed itself (ssh runs locally as that host)."""
    bindir = env['tmp'] / 'bin'
    for name, text in (('ssh', STUB_SSH), ('nvidia-smi', STUB_SMI)):
        (bindir / name).write_text(text)
        (bindir / name).chmod(0o755)
    (env['home'] / '.cache/huggingface').mkdir(parents=True)
    (env['home'] / '.cache/huggingface/hub').symlink_to(env['tmp'] / 'hub')
    monkeypatch.setenv('STUB_SSH_LOG', str(env['tmp'] / 'ssh.log'))
    monkeypatch.delenv('CUTEAFD_DEV_MEMORY', raising=False)
    root = write_spark_slot(env['home'], 'i1', packages={})
    ws = root / 'workspace'
    (ws / 'docker/seccomp-code-bench.json').write_text('{}')
    (ws / 'scripts/build/dev-toolchain.py').write_text('print("tc1")\n')
    (ws / 'scripts/build/assert-build-filesystem.py').write_text('')
    (ws / 'BUILD_IDENTITY.json').write_text(json.dumps({'commit': 'c0ffee', 'dirty': False}))
    build = root.parents[2] / 'build/expert/native'
    return dict(env, ssh=env['tmp'] / 'ssh.log', root=root, build=build,
                test=elf(build / 'cuteafd_native_selftest'))


def sm121_run(env):
    """The container command the runner sent to the Spark."""
    for host, command in ssh_calls(env):
        argv = shlex.split(command)
        if argv[:3] == ['docker', 'run', '--rm']:
            return host, argv
    return None, None


def test_sm121_command_runs_the_spark_leg_under_the_seed_locks(sm121_env, monkeypatch):
    env = sm121_env
    logits = env['tmp'] / 'logits.bin'
    logits.write_bytes(b'\0' * 32)
    monkeypatch.setenv('STUB_LOGITS', str(logits))
    order, at_release = [], []
    real_hold = golden.hwlock.hold

    class Hold:
        def __init__(self, names, *a, **k):
            order.append(list(names))
            self.inner = real_hold(names, *a, **k)

        def __enter__(self):
            return self.inner.__enter__()

        def __exit__(self, *exc):
            scratch = env['home'] / SPARK_BUILDS / 'gr/golden-sm121'
            at_release.append((json.loads(env['state'].read_text()), scratch.exists()))
            return self.inner.__exit__(*exc)
    monkeypatch.setattr(golden.hwlock, 'hold', Hold)
    assert golden.main(SM121_BASE + ['--sm121-host', 'kakapo', '--command', '--env', 'K=V', '--', *SELFTEST]) == 0
    assert order == [['kakapo']]
    assert at_release == [({}, False)]  # container and Spark scratch gone before the locks
    host, argv = sm121_run(env)
    assert host == 'kakapo' and not runs(dict(env, log=env['tmp'] / 'none.log'))
    assert argv[argv.index('--memory') + 1] == argv[argv.index('--memory-swap') + 1] == '16g'
    assert argv[argv.index('--device') + 1] == 'nvidia.com/gpu=all' and '--network' not in argv
    assert argv[argv.index('-w') + 1] == '/workspace/cuteafd'
    assert argv[argv.index('--label') + 1] == 'cuteafd.golden-run=gr/a'
    mounts = [argv[i + 1] for i, a in enumerate(argv) if a == '-v']
    leg = str(env['root'])
    assert f'{leg}/workspace:/workspace/cuteafd:ro' in mounts
    assert f'{leg}/workspace/.cuteafd-wip/libcuteafd_native.so:/opt/cuteafd/lib/libcuteafd_native.so:ro' in mounts
    assert not any('/coordinator/' in m for m in mounts)
    assert all(m.endswith(':ro') for m in mounts if not m.endswith(':/out'))
    # {out} is scratch under the Spark's own canonical builds tree, never the pre-PeerSwarm root.
    (scratch,) = [m.rsplit(':', 1)[0] for m in mounts if m.endswith(':/out')]
    assert Path(scratch).is_relative_to(env['home'] / SPARK_BUILDS / 'gr/golden-sm121'), scratch
    assert not any(f'/{golden.cuteafd_paths.LEGACY_REMOTE_CACHE_ROOT}/' in m for m in mounts), mounts
    assert f"seccomp={leg}/workspace/docker/seccomp-code-bench.json" in argv
    image = argv.index('spark:tc')
    assert argv[argv.index('--entrypoint') + 1] == 'timeout' and argv[image + 1:image + 3] == ['--kill-after=30', '3660']
    assert argv[-len(SELFTEST):] == SELFTEST and 'K=V' in argv
    out = env['home'] / 'Developer/cuteafd/peerswarm.state/caches/builds/gr/golden/a/r1'
    assert (out / 'logits/logits.bin').read_bytes() == b'\0' * 32  # {out} copied back from the Spark
    record = json.loads((out / 'argv.json').read_text())
    assert (record['host'], record['compute_cap'], record['mode'], record['exit']) == ('kakapo', '12.1', 'command', 0)
    assert record['slot_root'] == f'kakapo:{leg}' and record['toolchain'] == 'tc1'
    assert record['source_commit'] == 'c0ffee' and record['memory'] == '16g'
    summary = (out.parents[1] / 'summary.md').read_text()
    assert 'SM121 host kakapo (NVIDIA GB10), memory cap 16g, locks kakapo' in summary


@pytest.mark.parametrize('extra,environ,expected', [
    ([], {'CUTEAFD_DEV_MEMORY': '24g'}, '24g'),
    (['--memory-bytes', '8589934592'], {'CUTEAFD_DEV_MEMORY': '24g'}, '8589934592'),
])
def test_sm121_memory_cap(sm121_env, monkeypatch, extra, environ, expected):
    for key, value in environ.items():
        monkeypatch.setenv(key, value)
    assert golden.main(SM121_BASE + ['--sm121-host', 'kakapo', '--command', *extra, '--', 'true']) == 0
    _, argv = sm121_run(sm121_env)
    assert argv[argv.index('--memory') + 1] == expected


def test_sm121_native_test_resolves_in_the_spark_build_tree(sm121_env, monkeypatch):
    env = sm121_env
    monkeypatch.setenv('STUB_RUN_OUTPUT', PASSED)
    assert golden.main(SM121_BASE + ['--sm121-host', 'kakapo', '--native-test', 'native/cuteafd_native_selftest',
                                     '--', 'name', '--exact']) == 0
    _, argv = sm121_run(env)
    mounts = [argv[i + 1] for i, a in enumerate(argv) if a == '-v']
    assert f"{env['test']}:/opt/cuteafd/test/cuteafd_native_selftest:ro" in mounts
    assert argv[-3:] == ['/opt/cuteafd/test/cuteafd_native_selftest', 'name', '--exact']
    record = json.loads((env['home'] / 'Developer/cuteafd/peerswarm.state/caches/builds/gr/golden/a/r1/argv.json').read_text())
    assert record['native_test'] == str(env['test'])
    assert record['native_test_sha256'] == hashlib.sha256(env['test'].read_bytes()).hexdigest()


def test_sm121_native_test_needs_a_passing_summary(sm121_env, monkeypatch):
    monkeypatch.setenv('STUB_RUN_OUTPUT', 'test result: FAILED. 0 passed; 1 failed; 0 ignored')
    assert golden.main(SM121_BASE + ['--sm121-host', 'kakapo', '--native-test', 'native/cuteafd_native_selftest',
                                     '--', 'name']) == 1
    record = json.loads((sm121_env['home'] / 'Developer/cuteafd/peerswarm.state/caches/builds/gr/golden/a/r1/argv.json').read_text())
    assert record['problem'] == 'tests failed'


@pytest.mark.parametrize('setup,args,message', [
    ('noslot', [], 'no sealed spark-expert slot i1:s1'),
    ('elsewhere', [], 'wip.sh sealed this Spark leg on cassowary: use --sm121-host cassowary'),
    ('rtx', [], 'not a single-GPU GB10 (SM121) host: NVIDIA RTX PRO 6000 12.0'),
    ('stale', [], 'is stale: toolchain tc0, slot sources tc-tc1'),
    ('x86', ['--native-test', 'native/x86_selftest'], 'is not an aarch64 ELF'),
    ('', ['--native-test', '../../../../../bin/sh'], 'is outside'),
    ('', ['--native-test', '/usr/bin/true'], 'is outside'),
    ('', ['--native-test', 'native/missing'], 'is not an executable file on this host'),
    ('', ['--mount', '/nonexistent/sm121'], "--mount '/nonexistent/sm121' does not exist on kakapo"),
    ('', ['--gpus', '1'], 'drop --gpus'),
    ('', ['--spark-hosts', 'dodo'], 'drop --spark-hosts'),
    ('', ['--rdma'], 'drop --rdma'),
    ('', ['--memory-bytes', '0'], 'CUTEAFD_DEV_MEMORY must be a docker size'),
    ('golden', [], '--sm121-host runs --native-test or --command'),
    ('raptor', [], '--sm121-host raptor is not a GB10 Spark'),
])
def test_sm121_refusals_precede_any_lock(sm121_env, monkeypatch, capsys, setup, args, message):
    import shutil
    env = sm121_env
    host, mode = 'kakapo', ['--command']
    if setup in ('noslot', 'elsewhere'):
        shutil.rmtree(env['root'])
    if setup == 'elsewhere':  # raptor's record of the seed wip.sh sealed the Spark leg on
        record = golden.cuteafd_paths.builds_root(golden.REPO) / 'wip-i1/slots/s1/seed-host'
        record.parent.mkdir(parents=True, exist_ok=True)
        record.write_text('cassowary\n')
    if setup == 'rtx':
        monkeypatch.setenv('STUB_SMI', 'NVIDIA RTX PRO 6000, 12.0')
    if setup == 'stale':
        monkeypatch.setenv('STUB_TOOLCHAIN', 'tc0')
    if setup == 'x86':
        elf(env['build'] / 'x86_selftest', machine=62)
    if setup == 'golden':
        mode = []
    if setup == 'raptor':
        host = 'raptor'
    if any(a == '--native-test' for a in args):
        mode = []
    taken = []
    monkeypatch.setattr(golden.hwlock, 'hold', lambda *a, **k: taken.append(a))
    assert golden.main(SM121_BASE + ['--sm121-host', host, *mode, *args, '--', 'true']) == 2
    assert message in capsys.readouterr().err
    assert not taken and sm121_run(env) == (None, None)


def test_sm121_pool_spark_takes_its_serving_lock(sm121_env, capsys):
    assert golden.main(SM121_BASE + ['--sm121-host', 'dodo', '--command', '--dry-run', '--', 'true']) == 0
    assert '# locks (fair queue, in order): sparks' in capsys.readouterr().out
    assert golden.sm121_locks('rhea') == ['rhea'] and golden.sm121_locks('cassowary') == ['cassowary']


def test_raptor_default_gpus_unchanged(env, capsys):
    write_slot(env['home'], 'i1')
    assert golden.main(SM121_BASE + ['--command', '--dry-run', '--', 'true']) == 0
    assert '# locks (fair queue, in order): gpu0,gpu1' in capsys.readouterr().out


def test_sm121_lock_wait_expiry_runs_nothing(sm121_env, capsys):
    import time
    ready = sm121_env['locks'] / 'blocker.json'
    ps_root = os.environ.get('PEERSWARM_ROOT', str(ROOT))
    blocker = subprocess.Popen(
        [golden.hwlock.peerswarm_bin(), '--root', ps_root, 'resource', 'hold',
         '--locks', 'kakapo', '--exclusive', '--wait', '10', '--owner', 'test-blocker',
         '--ready-file', str(ready)],
        env={**os.environ, 'PEERSWARM_STATE_DIR': str(sm121_env['locks']), 'PEERSWARM_ROOT': ps_root},
    )
    try:
        deadline = time.monotonic() + 10
        while not ready.is_file():
            assert time.monotonic() < deadline and blocker.poll() is None
            time.sleep(0.05)
        assert golden.main(SM121_BASE + ['--sm121-host', 'kakapo', '--command', '--wait', '1', '--', 'true']) == 75
    finally:
        blocker.terminate()
        blocker.wait(timeout=10)
    assert 'kakapo' in capsys.readouterr().err
    assert sm121_run(sm121_env) == (None, None)


def test_sm121_timeout_removes_container_and_scratch(sm121_env, monkeypatch):
    env = sm121_env
    monkeypatch.setenv('STUB_RUN_SLEEP', '30')
    assert golden.main(SM121_BASE + ['--sm121-host', 'kakapo', '--command', '--timeout', '1', '--', 'true']) == 1
    record = json.loads((env['home'] / 'Developer/cuteafd/peerswarm.state/caches/builds/gr/golden/a/r1/argv.json').read_text())
    assert record['exit'] == 124 and 'timed out' in record['problem']
    assert json.loads(env['state'].read_text()) == {}
    assert not (env['home'] / SPARK_BUILDS / 'gr/golden-sm121').exists()


def test_sm121_sigterm_removes_container_and_releases_locks(sm121_env, monkeypatch):
    env = sm121_env
    monkeypatch.setenv('STUB_RUN_SLEEP', '30')
    code = signalled_main(SM121_BASE + ['--sm121-host', 'kakapo', '--command', '--', 'true'],
                          lambda: coordinator_running(env))
    assert code == 130
    assert json.loads(env['state'].read_text()) == {}
    assert not (env['home'] / SPARK_BUILDS / 'gr/golden-sm121').exists()
    for name in ('kakapo',):
        with open(env['locks'] / f'{name}.lock', 'a') as handle:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)


def test_sm121_slot_changed_at_grant_is_refused(sm121_env, monkeypatch, capsys):
    env = sm121_env
    real_hold = golden.hwlock.hold

    def hold(names, *a, **k):
        meta = env['root'] / 'META.json'
        data = json.loads(meta.read_text())
        data['built_unix'] = 1
        meta.write_text(json.dumps(data))
        (env['root'] / 'FINGERPRINT').write_text(hashlib.sha256(meta.read_bytes()).hexdigest() + '\n')
        return real_hold(names, *a, **k)
    monkeypatch.setattr(golden.hwlock, 'hold', hold)
    assert golden.main(SM121_BASE + ['--sm121-host', 'kakapo', '--command', '--', 'true']) == 2
    assert 'changed since enqueue' in capsys.readouterr().err
    assert sm121_run(env) == (None, None)


def test_the_lock_turn_records_its_timeouts_as_hwlock_max_run(env, monkeypatch):
    # Every golden turn is bounded: --timeout per run plus fixed per-run slack,
    # so it can backfill and so a waiter behind it may trust its release time.
    monkeypatch.setattr(golden.cards._cdi, 'cdi_names', lambda specs=(): {'0', '1', 'all'})
    write_slot(env['home'], 'i1')
    seen = []
    real_hold = golden.hwlock.hold

    def hold(names, *args, **kwargs):
        seen.append(kwargs.get('max_run'))
        return real_hold(names, *args, **kwargs)
    monkeypatch.setattr(golden.hwlock, 'hold', hold)
    argv = BASE + ['--arm', 'a=i1:s1', '--arm', 'b=i1:s1', '--repeats', '2', '--timeout', '100'] + GOLDEN
    assert golden.main(argv) == 0
    assert seen == [4 * (100 + golden.LOCAL_ARM_SLACK_S)]


def test_a_short_local_oracle_advertises_a_short_max_run(env, monkeypatch, capsys):
    # No Spark workers, no copy-back: --timeout 90 + 120 s local slack + the
    # 15 s at-grant preflight, so it can backfill a short free GPU window.
    monkeypatch.setattr(golden.cards._cdi, 'cdi_names', lambda specs=(): {'0', '1', 'all'})
    write_slot(env['home'], 'i1')
    argv = BASE + ['--arm', 'a=i1:s1', '--timeout', '90', '--preflight', 'true', '--preflight-timeout', '15',
                   '--dry-run'] + GOLDEN
    assert golden.main(argv) == 0
    assert '--max-run 225\n' in capsys.readouterr().out


def test_a_spark_run_keeps_the_remote_slack(spark_env, capsys):
    # Workers on four Sparks: --timeout 3600 + --worker-ready-timeout 1500 + 900 s.
    assert golden.main(spark_argv(spark_env, '--dry-run')) == 0
    assert '--max-run 6000\n' in capsys.readouterr().out


def test_sm121_copy_back_keeps_the_remote_slack(sm121_env, capsys):
    assert golden.main(SM121_BASE + ['--sm121-host', 'kakapo', '--timeout', '90', '--command', '--dry-run',
                                     '--', 'true']) == 0
    assert '--max-run 990\n' in capsys.readouterr().out


def test_a_partial_enclosing_hold_is_refused_before_any_ticket(env, monkeypatch, capsys):
    # The inner ticket would queue for gpu0 while its own parent holds gpu0.
    monkeypatch.setattr(golden.cards._cdi, 'cdi_names', lambda specs=(): {'0', '1', 'all'})
    write_slot(env['home'], 'i1')
    taken = []
    monkeypatch.setattr(golden.hwlock, 'hold', lambda *a, **k: taken.append(a))
    monkeypatch.setenv('CUTEAFD_HW_LOCKS_HELD', 'gpu0')
    assert golden.main(BASE + ['--arm', 'a=i1:s1', '--gpus', '0,1'] + GOLDEN) == 2
    assert 'rerun under hwlock.py --locks gpu0,gpu1' in capsys.readouterr().err
    assert not taken and not runs(env)


STEP5_CHECK_HEADERS_HELP = """Usage: cuteafd step5-golden --snapshot <SNAPSHOT>
Options:
      --snapshot <SNAPSHOT>
      --device <DEVICE> [default: 0]
      --split-device <SPLIT_DEVICE>
      --peers <PEERS>
      --core-view <CORE_VIEW> [default: original]
      --graph-oracle
      --nll
      --last-layer <LAST_LAYER> [default: 87]
      --dump-layer0 <DUMP_LAYER0>
      --check-headers
"""


@pytest.mark.parametrize('extra_opts,golden_tail,bad_token', [
    ([], ['--snapshot', '{model}', '--peers', '{peers}'], '{model}'),
    ([], ['--snapshot={model}', '--peers', '{peers}'], '{model}'),
    (['--arm-arg=a:--trace={unknown_var}'], ['--snapshot', '{snapshot}', '--peers', '{peers}'], '{unknown_var}'),
    (['--env', 'FOO={model}'], ['--snapshot', '{snapshot}', '--peers', '{peers}'], '{model}'),
    (['--arm-env', 'a:BAR={MODEL}'], ['--snapshot', '{snapshot}', '--peers', '{peers}'], '{MODEL}'),
    (['--worker-arg=--exl3-schedule={model}'], ['--snapshot', '{snapshot}', '--peers', '{peers}'], '{model}'),
    (['--worker-env', 'WVAR={model}'], ['--snapshot', '{snapshot}', '--peers', '{peers}'], '{model}'),
    (['--arm-worker-env', 'a:WVAR={bad-key}'], ['--snapshot', '{snapshot}', '--peers', '{peers}'], '{bad-key}'),
])
def test_unknown_placeholder_refused_before_locks_or_workers(spark_env, monkeypatch, capsys,
                                                             extra_opts, golden_tail, bad_token):
    taken = []
    monkeypatch.setattr(golden.hwlock, 'hold', lambda *a, **k: taken.append(a))
    argv = SPARK_BASE + ['--model', 'org/model', '--arm', 'a=i1:s1', '--gpus', '1',
                         '--config', str(spark_env['config']), '--spark-hosts', 'dodo',
                         '--expert-layers', '3', '--dry-run', *extra_opts, '--', *golden_tail]
    assert golden.main(argv) == 2
    err = capsys.readouterr().err
    assert f'unknown placeholder {bad_token!r}' in err
    assert '{snapshot}' in err
    assert not taken and not runs(spark_env) and not ssh_calls(spark_env) and not docker_calls(spark_env)


@pytest.mark.parametrize('extra_opts,command_tail', [
    ([], ['bash', '-c', 'echo ${HOME}']),
    ([], ['find', '/tmp', '-exec', 'echo', '{}', '+']),
    ([], ['python3', '-c', 'd={}']),
    (['--env', 'JSON_CFG={}', '--arm-env', 'a:SHELL_REF=${HOME}'], ['bash', '-c', 'echo ${HOME} {}']),
])
def test_shell_and_python_brace_syntax_passes_placeholder_check(env, monkeypatch, capsys,
                                                                extra_opts, command_tail):
    write_slot(env['home'], 'i1')
    taken = []
    monkeypatch.setattr(golden.hwlock, 'hold', lambda *a, **k: taken.append(a))
    argv = BASE + ['--arm', 'a=i1:s1', '--gpus', '1', '--command', '--dry-run',
                   *extra_opts, '--', *command_tail]
    rc = golden.main(argv)
    out = capsys.readouterr()
    assert rc == 0, out.err
    assert 'golden-run: preflight pass' in out.out
    assert not taken and not runs(env)
    assert golden.substitute(['--x=${HOME}', '{}', '{snapshot}'], '/s') == ['--x=${HOME}', '{}', '/s']


@pytest.mark.parametrize('options,extra_golden', [
    ([], ['--core-view', 'k8-compact']),
    (['--env', 'CUTEAFD_CORE_VIEW=k6-compact'], []),
    (['--arm-arg=a:--core-view=fp8-compact'], []),
])
def test_compact_core_view_without_mc_manifest_refused_before_locks(spark_env, monkeypatch, capsys,
                                                                    options, extra_golden):
    taken = []
    monkeypatch.setattr(golden.hwlock, 'hold', lambda *a, **k: taken.append(a))
    argv = family_spark_argv(spark_env, *options, '--dry-run', golden_args=extra_golden)
    assert golden.main(argv) == 2
    err = capsys.readouterr().err
    assert 'cuteafd-mc.json' in err and 'plain checkpoint' in err
    assert not taken and not runs(spark_env) and not ssh_calls(spark_env) and not docker_calls(spark_env)


def test_missing_snapshot_dir_in_golden_args_refused_before_locks(env, monkeypatch, capsys):
    write_slot(env['home'], 'i1')
    taken = []
    monkeypatch.setattr(golden.hwlock, 'hold', lambda *a, **k: taken.append(a))
    missing = env['tmp'] / 'does-not-exist'
    argv = BASE + ['--arm', 'a=i1:s1', '--gpus', '1', '--dry-run', '--',
                   '--snapshot', str(missing), '--device', '0']
    assert golden.main(argv) == 2
    assert 'is not a checkpoint directory with config.json' in capsys.readouterr().err
    assert not taken and not runs(env) and not docker_calls(env)


@pytest.mark.parametrize('family,exempt_flag', [
    ('step5', '--dump-layer0={out}/l0'),
    ('kimi', '--skip-routed-experts'),
])
def test_missing_expert_layers_refused_for_step5_and_kimi_sparks(spark_env, monkeypatch, capsys, family, exempt_flag):
    taken = []
    monkeypatch.setattr(golden.hwlock, 'hold', lambda *a, **k: taken.append(a))
    base = ['--task', 'gr', '--family', family, '--model', 'org/model', '--arm', 'a=i1:s1', '--gpus', '1',
            '--config', str(spark_env['config']), '--spark-hosts', 'dodo', '--dry-run', '--',
            '--snapshot', '{snapshot}', '--peers', '{peers}']
    assert golden.main(base) == 2
    assert f'{family}-golden with --spark-hosts requires --expert-layers' in capsys.readouterr().err
    assert not taken and not runs(spark_env) and not ssh_calls(spark_env) and not docker_calls(spark_env)

    # Exempt diagnostic modes (layer0 / skip-routed-experts) pass without --expert-layers.
    monkeypatch.setenv('STUB_GOLDEN_HELP', STEP5_CHECK_HEADERS_HELP + '      --skip-routed-experts\n')
    assert golden.main(base + [exempt_flag]) == 0
    assert not taken and not runs(spark_env)


@pytest.mark.parametrize('extra_opts,golden_extra,match', [
    (['--env', 'CUTEAFD_GOLDEN_EXPERT_LAYERS=4'], [], 'disagrees with --expert-layers'),
    (['--worker-env', 'CUTEAFD_GOLDEN_EXPERT_LAYERS=4'], [], 'disagrees with --expert-layers'),
    (['--worker-arg=--snapshot=/wrong'], [], 'conflicts with golden-run managed worker launch flags'),
    (['--worker-arg=--world=2'], [], 'conflicts with golden-run managed worker launch flags'),
    (['--worker-arg=--rank=1'], [], 'conflicts with golden-run managed worker launch flags'),
    (['--worker-arg=--listen=0.0.0.0:9999'], [], 'conflicts with golden-run managed worker launch flags'),
    (['--worker-arg=--exlr8-prefill-activations=a8'], ['--exlr8-prefill-activations=a16'],
     'disagrees with coordinator --exlr8-prefill-activations'),
])
def test_coordinator_worker_mismatches_refused_before_locks(spark_env, monkeypatch, capsys,
                                                            extra_opts, golden_extra, match):
    taken = []
    monkeypatch.setattr(golden.hwlock, 'hold', lambda *a, **k: taken.append(a))
    argv = family_spark_argv(spark_env, *extra_opts, '--dry-run', golden_args=golden_extra)
    assert golden.main(argv) == 2
    assert match in capsys.readouterr().err
    assert not taken and not runs(spark_env) and not ssh_calls(spark_env) and not docker_calls(spark_env)


def test_coordinator_snapshot_disagreeing_with_worker_model_refused(spark_env, monkeypatch, capsys):
    other = spark_env['tmp'] / 'other-snap'
    other.mkdir()
    (other / 'config.json').write_text(json.dumps({'vocab_size': 8}))
    taken = []
    monkeypatch.setattr(golden.hwlock, 'hold', lambda *a, **k: taken.append(a))
    argv = SPARK_BASE + ['--model', 'org/model', '--arm', 'a=i1:s1', '--gpus', '1',
                         '--config', str(spark_env['config']), '--spark-hosts', 'dodo',
                         '--expert-layers', '3', '--dry-run', '--',
                         '--snapshot', str(other), '--peers', '{peers}']
    assert golden.main(argv) == 2
    assert 'disagrees with Spark worker --model snapshot' in capsys.readouterr().err
    assert not taken and not runs(spark_env) and not ssh_calls(spark_env)


def test_resolved_worker_placeholders_reach_worker_launch_command(spark_env):
    with spark_env['config'].open('a') as config:
        config.write('\nSPARK_MEMORY_CAP=80GiB\n')
    argv = family_spark_argv(spark_env, '--worker-env', 'EXPERT_HINT={expert_layers}',
                            '--worker-arg=--exlr8-manifest={snapshot}/expert.json')
    assert golden.main(argv) == 0
    command = next(shlex.split(c) for _, c in ssh_calls(spark_env) if 'expertd-native' in c)
    snapshot = command[command.index('--snapshot') + 1]
    assert f'--exlr8-manifest={snapshot}/expert.json' in command
    assert command[command.index('--spark-memory-cap') + 1] == '80GiB'
    assert command[command.index('--device-budget-bytes') + 1] == str(80 << 30)
    assert 'EXPERT_HINT=3' in command
    assert not any('{expert_layers}' in tok for tok in command)


@pytest.mark.parametrize('cap_args,expected_cap', [([], '80GiB'), (['--spark-memory-cap', '75GiB'], '75GiB')])
def test_cpu_only_check_headers_preflight_runs_with_exact_env_and_zero_gpus(spark_env, monkeypatch, cap_args, expected_cap):
    with spark_env['config'].open('a') as config:
        config.write('\nSPARK_MEMORY_CAP=80GiB\nSPARK_RESERVE=2GiB\n')
    monkeypatch.setattr(golden.spark_plan, 'sample', lambda *a: pytest.fail('offline header check probed rank memory'))
    capture = spark_env['tmp'] / 'check-headers-argv.json'
    monkeypatch.setenv('STUB_GOLDEN_HELP', STEP5_CHECK_HEADERS_HELP + '      --spark-memory-cap <CAP>\n')
    monkeypatch.setenv('STUB_CHECK_HEADERS_CAPTURE', str(capture))
    taken = []
    monkeypatch.setattr(golden.hwlock, 'hold', lambda *a, **k: taken.append(a))
    argv = family_spark_argv(
        spark_env,
        '--gpus', '0,1',
        '--env', 'CUTEAFD_GPU_GRAPH_RESERVE=1GB',
        '--dry-run',
        golden_args=['--split-device', '1', '--graph-oracle', '--last-layer', '91', *cap_args],
    )
    assert golden.main(argv) == 0
    assert not taken and not runs(spark_env)
    assert not any(c[:2] == ['run', '-d'] for c in docker_calls(spark_env))
    assert not (spark_env['home'] / 'Developer/cuteafd/peerswarm.state/caches/builds/gr/golden').exists()

    checks = header_checks(spark_env)
    assert len(checks) == 1
    cmd = json.loads(capture.read_text())
    assert '--gpus' not in cmd and not any(a.startswith('nvidia.com/gpu') for a in cmd)
    assert '--device' not in cmd and '--device=/dev/infiniband' not in cmd
    assert cmd[cmd.index('--network') + 1] == 'none'
    assert IMAGE in cmd
    env_map = dict(cmd[i + 1].split('=', 1) for i, a in enumerate(cmd) if a == '-e')
    assert env_map['CUTEAFD_GPU_GRAPH_RESERVE'] == '1GB'
    assert env_map['CUTEAFD_GOLDEN_EXPERT_LAYERS'] == '3'
    assert env_map['CUTEAFD_GOLDEN_PEERS'] == f'10.9.0.1:{golden.DEFAULT_EXPERT_PORT}'
    assert env_map['CUTEAFD_PROGRAM_MANIFEST'] == '/opt/cuteafd/share/PROGRAMS.json'
    assert env_map['CUTEAFD_NATIVE_LIB'] == '/opt/cuteafd/lib/libcuteafd_native.so'
    tail = cmd[cmd.index('cuteafd'):]
    assert tail[:2] == ['cuteafd', 'step5-golden']
    assert tail.count('--spark-memory-cap') == 1 and tail[tail.index('--spark-memory-cap') + 1] == expected_cap
    assert tail[tail.index('--spark-reserve') + 1] == '2GiB'
    assert '--spark-memory-samples' not in tail
    assert '--graph-oracle' in tail and '--split-device' in tail and '--check-headers' in tail
    assert f'10.9.0.1:{golden.DEFAULT_EXPERT_PORT}' in tail


def test_check_headers_failure_refuses_run_before_locks_or_workers(spark_env, monkeypatch, capsys):
    monkeypatch.setenv('STUB_GOLDEN_HELP', STEP5_CHECK_HEADERS_HELP)
    monkeypatch.setenv('STUB_CHECK_HEADERS_EXIT', '1')
    monkeypatch.setenv('STUB_CHECK_HEADERS_ERR',
                       'Error: Step-5 graph oracle requires explicit nonzero graph reserve on rank 0')
    taken = []
    monkeypatch.setattr(golden.hwlock, 'hold', lambda *a, **k: taken.append(a))
    argv = family_spark_argv(
        spark_env,
        '--gpus', '0,1',
        golden_args=['--split-device', '1', '--graph-oracle', '--last-layer', '91'],
    )
    assert golden.main(argv) == 2
    err = capsys.readouterr().err
    assert 'CPU-only --check-headers preflight failed (exit 1)' in err
    assert 'explicit nonzero graph reserve on rank 0' in err
    assert not taken and not runs(spark_env)
    assert not any('expertd-native' in c for _, c in ssh_calls(spark_env))
    assert not (spark_env['home'] / 'Developer/cuteafd/peerswarm.state/caches/builds/gr/golden').exists()


def test_check_headers_unavailable_fails_closed_before_locks_or_workers(spark_env, monkeypatch, capsys):
    monkeypatch.setenv('STUB_GOLDEN_HELP', STEP5_CHECK_HEADERS_HELP)
    real_run = golden.subprocess.run

    def timeout_on_check_headers(cmd, *args, **kwargs):
        if isinstance(cmd, (list, tuple)) and '--check-headers' in cmd:
            raise subprocess.TimeoutExpired(cmd, 150)
        return real_run(cmd, *args, **kwargs)

    monkeypatch.setattr(golden.subprocess, 'run', timeout_on_check_headers)
    taken = []
    monkeypatch.setattr(golden.hwlock, 'hold', lambda *a, **k: taken.append(a))
    argv = family_spark_argv(spark_env, '--gpus', '0,1', golden_args=['--split-device', '1', '--graph-oracle'])
    assert golden.main(argv) == 2
    assert 'CPU-only --check-headers preflight could not run' in capsys.readouterr().err
    assert not taken and not runs(spark_env)
    assert not any('expertd-native' in c for _, c in ssh_calls(spark_env))


def native_owner(role, bank, record, *, rank=0, cache=0, split='whole'):
    return dict(role=role, rank=rank, bank=bank, cache=cache, split=split, record=record)


def native_records(target, swa=None, draft=None):
    return dict(schema='cuteafd.kv-records/2', source='built', target=target, swa=swa, draft=draft)


def native_record_pair(tmp_path, monkeypatch):
    monkeypatch.setattr(golden, 'numpy_python', lambda: [sys.executable])
    expected = {}
    for arm, fmt, ring in [('a', 'fp8', 'bf16'), ('b', 'i8:i4', 'i8')]:
        target = [native_owner('target', 'global_pages', f'gqa_rows-{fmt}-v1[4x128]', cache=5)]
        swa = [native_owner('swa', 'ring', f'gqa_rows-{ring}-v1[4x128]', cache=i) for i in (0,2,10)]
        draft = [native_owner('draft', 'window', 'dflash:gqa_planes-fp8-v1[4x128]')] if arm == 'b' else None
        expected[arm] = native_records(target, swa, draft)
    path = tmp_path / 'expected.json'
    path.write_text(json.dumps(expected))
    planned = golden.golden_kv_records.expectations(path.read_bytes(), expected, [('a','b')])
    (tmp_path/'kv-record-declaration.json').write_bytes(path.read_bytes())
    state = {'root': str(tmp_path), 'vocab': 8, 'expected_kv_records': planned,
             'expected_kv_file_sha256': hashlib.sha256(path.read_bytes()).hexdigest(), 'expected_kv_sha256': {
        arm: golden.golden_kv_records.declaration_hash(record) for arm, record in planned.items()}}
    for name, record in expected.items():
        folder = tmp_path / name / 'r1'
        folder.mkdir(parents=True)
        (folder/'logits-sha256.json').write_text('{"plain-width":"same-actual-digest"}')
        (folder/'tokens.bin').write_bytes(bytes([1,0,0,0,5,0,0,0]))
        (folder/'kv-records.json').write_text(json.dumps({'kv_records':record, 'vocab':8}))
        (folder/'log').write_text('golden kv_records ' + json.dumps(record) + '\n')
        cli = ['inkling2-mini-golden', '--snapshot', '/weights/pin', '--gqa-kv-cache', 'fp8' if name == 'a' else 'i8:i4']
        receipt = dict(mode='golden', arm=name, repeat=1, exit=0, source_dirty=False,
                       snapshot='/weights/pin', image_id=IMAGE, artifact_manifest_sha256='cd'*32,
                       source_commit='ef'*20, seal_sha256='ab'*32, fixtures='/inputs', spark_packages=None,
                       gpus=[0], locks=['gpu0'], timeout_s=180, env={}, arm_env={}, expert_layers=None,
                       golden=cli, container=f'golden-run-{name}', workers=[],
                       argv=['docker','run','--name',f'golden-run-{name}','--label',f'cuteafd.golden-run=test/{name}',
                             '-v',str(folder.resolve())+':/out',IMAGE,'cuteafd',*cli])
        (folder/'argv.json').write_text(json.dumps(receipt))
    return expected, state


def check_native_pair(state):
    result, = golden.compare_pairs(state, [('a', 'b')], 1)
    return result


def test_native_records_match_preregistered_arms(tmp_path, monkeypatch):
    expected, state = native_record_pair(tmp_path, monkeypatch)
    (tmp_path/'expected.json').write_text('{}')  # Loaded before running the arms.
    assert check_native_pair(state)['byte_identical']
    assert state['expected_kv_records'] == expected


@pytest.mark.parametrize('field,change', [
    ('target','gqa_rows-i4-v1[4x128]'), ('target','gqa_rows-i8:i4-v1[2x128]'),
    ('swa',None), ('draft',None), ('draft','block_dspark:gqa_rows-i8:i4-v1[4x128]'),
    ('swa','absent-key'), ('draft','absent-key'), ('target','absent-key'), ('schema','unknown'),
    ('target',None), ('swa',123), ('target','unknown'), ('target','gqa_rows-fp8-v1[0x128]'),
])
def test_native_records_reject_role_drift_or_unknown(tmp_path, monkeypatch, field, change):
    expected, state = native_record_pair(tmp_path, monkeypatch)
    record = dict(expected['b'])
    if change == 'absent-key':
        del record[field]
    else:
        record[field] = change
    # Even coordinated drift in both producer receipts must fail the external expectation.
    folder = tmp_path/'b/r1'
    (folder/'kv-records.json').write_text(json.dumps({'kv_records':record, 'vocab':8}))
    (folder/'log').write_text('golden kv_records ' + json.dumps(record) + '\n')
    assert 'error' in check_native_pair(state)


@pytest.mark.parametrize('case', ['swapped','both-a','both-b','missing-file','missing-object','duplicate-key',
                                  'missing-header','two-headers','snapshot','artifact_manifest_sha256','image_id',
                                  'fixtures','non-kv-arg','env'])
def test_native_records_reject_ambiguous_arms_and_run_drift(tmp_path, monkeypatch, case):
    expected, state = native_record_pair(tmp_path, monkeypatch)
    folder = tmp_path/'b/r1'
    file = folder/'kv-records.json'
    if case in ('swapped','both-a','both-b'):
        for name, source in zip(('a','b'), {'swapped':('b','a'), 'both-a':('a','a'), 'both-b':('b','b')}[case]):
            dest = tmp_path/name/'r1'
            (dest/'kv-records.json').write_text(json.dumps({'kv_records':expected[source], 'vocab':8}))
            (dest/'log').write_text('golden kv_records ' + json.dumps(expected[source]) + '\n')
    elif case == 'missing-file':
        file.unlink()
    elif case == 'missing-object':
        file.write_text('{}')
    elif case == 'duplicate-key':
        file.write_text('{"vocab":8,"kv_records":null,"kv_records":'+json.dumps(expected['b'])+'}')
    elif case in ('missing-header','two-headers'):
        f = folder/'log'
        f.write_text('' if case == 'missing-header' else f.read_text()*2)
    else:
        f = folder/'argv.json'
        run = json.loads(f.read_text())
        if case == 'non-kv-arg':
            run['golden'] += ['--prefill','64']
            run['argv'] += ['--prefill','64']
        elif case == 'env':
            run['env']['CUTEAFD_CORE_VIEW'] = 'original'
        else:
            run[case] += '-changed'
        f.write_text(json.dumps(run))
    assert 'error' in check_native_pair(state)


def test_native_records_require_predeclared_records_and_complete_pairs(tmp_path, monkeypatch):
    expected, _ = native_record_pair(tmp_path, monkeypatch)
    file = tmp_path/'expected.json'
    for bad in ({'a':expected['a']},
                {'a':expected['a'],'b':{**expected['b'],'draft':'unknown'}}):
        file.write_text(json.dumps(bad))
        with pytest.raises(ValueError):
            golden.golden_kv_records.expectations(file.read_bytes(), ['a','b'], [('a','b')])


@pytest.mark.parametrize('file,body', [
    ('result.json', {'kv_format':'fp8'}),
    ('fidelity.json', {'provenance':{}}),
    ('kv-records.json', {'kv_records':{'schema':'wrong'}}),
])
def test_native_pair_rejects_old_or_unidentified_result_beside_matching_header(tmp_path, monkeypatch, file, body):
    _, state = native_record_pair(tmp_path, monkeypatch)
    dump = tmp_path/'a/r1/logits'
    dump.mkdir()
    (dump/file).write_text(json.dumps(body))
    assert 'error' in check_native_pair(state)


def test_preregistered_native_pair_requires_producer_evidence_in_actual_harness(env, monkeypatch):
    write_slot(env['home'], 'i1')
    logits = env['tmp']/'logits.bin'
    np.arange(32, dtype='<f4').tofile(logits)
    monkeypatch.setenv('STUB_LOGITS', str(logits))
    expected = native_records([native_owner('target', 'kv', 'gqa_rows-fp8-v1[4x128]')])
    arm_file = env['tmp']/'declared.json'
    arm_file.write_text(json.dumps({'a':expected, 'b':{**expected,'target':[native_owner('target', 'kv', 'gqa_rows-i8-v1[4x128]')]}}))
    args = BASE + ['--arm','a=i1:s1','--arm','b=i1:s1','--compare-logits','a:b',
                   '--expect-kv-records',str(arm_file),'--vocab','8'] + GOLDEN
    # Stub coordinator returns identical numerical output without native records.
    assert golden.main(args) == 1
    plan_file, = env['tmp'].rglob('plan.json')
    assert json.loads(plan_file.read_text())['expected_kv_records'] == json.loads(arm_file.read_text())
    assert (plan_file.parent/'kv-record-declaration.json').read_bytes() == arm_file.read_bytes()
    assert json.loads(plan_file.read_text())['expected_kv_file_sha256'] == hashlib.sha256(arm_file.read_bytes()).hexdigest()
    assert not list(plan_file.parent.glob('kv-record-pair-*.json'))


@pytest.mark.parametrize('case,reason', [
    ('unknown-manifest-field','manifest fields'), ('missing-manifest-field','manifest fields'),
    ('manifest-type','manifest fields'), ('old-v1','unknown native KV schema'),
    ('unknown-version','unknown native KV schema'), ('missing-source','manifest fields'),
    ('planned','requires records from built'), ('unknown-source','requires records from built'),
    ('null-target','nonempty owner list'), ('empty-target','nonempty owner list'),
    ('empty-swa','nonempty owner list'), ('empty-draft','nonempty owner list'),
    ('aggregate','nonempty owner list'), ('not-owner','invalid owner fields'),
    ('extra-owner-field','invalid owner fields'), ('missing-owner-field','invalid owner fields'),
    ('role','wrong owner role'), ('bank','unknown bank'), ('split','unknown split'),
    ('negative-rank','invalid rank'), ('bool-rank','invalid rank'), ('string-cache','invalid cache'),
    ('negative-cache','invalid cache'), ('float-cache','invalid cache'), ('record-type','unknown physical'),
    ('record-version','unknown physical'), ('record-shape','unknown physical'),
    ('draft-species','unknown physical'), ('unknown-format','unknown physical'),
    ('duplicate-split','duplicate or unordered'), ('duplicate-record','duplicate or unordered'),
    ('reverse-cache','duplicate or unordered'), ('lexical-cache','duplicate or unordered'),
])
def test_native_declaration_refuses_serialized_invalid_owner(tmp_path, case, reason):
    r = native_owner('target', 'msa', 'gqa_page_planes-fp8-v1[2x128]', split='heads')
    manifest = native_records([dict(r, cache=2), dict(r, cache=10), dict(r, rank=1)],
        draft=[native_owner('draft','paged','block_dspark:gqa_planes-bf16-v1[2x128]')])
    muts = {
        'unknown-manifest-field': lambda: manifest.update(extra=True),
        'missing-manifest-field': lambda: manifest.pop('draft'),
        'missing-source': lambda: manifest.pop('source'),
        'old-v1': lambda: manifest.update(schema='cuteafd.kv-records/1'),
        'unknown-version': lambda: manifest.update(schema='cuteafd.kv-records/3'),
        'planned': lambda: manifest.update(source='planned'), 'unknown-source': lambda: manifest.update(source=True),
        'null-target': lambda: manifest.update(target=None), 'empty-target': lambda: manifest.update(target=[]),
        'empty-swa': lambda: manifest.update(swa=[]), 'empty-draft': lambda: manifest.update(draft=[]),
        'aggregate': lambda: manifest.update(target=r['record']), 'not-owner': lambda: manifest.update(target=['unowned']),
        'extra-owner-field': lambda: manifest['target'][0].update(extra=1),
        'missing-owner-field': lambda: manifest['target'][0].pop('rank'),
        'duplicate-split': lambda: manifest['target'].insert(1, dict(r, cache=2, split='whole')),
        'duplicate-record': lambda: manifest['target'].insert(1, dict(r, cache=2, record='gqa_planes-bf16-v1[2x128]')),
        'reverse-cache': lambda: manifest['target'].reverse(),
        'lexical-cache': lambda: manifest['target'].sort(key=lambda x:(x['rank'],str(x['cache']))),
        'draft-species': lambda: manifest['draft'][0].update(record='unknown:gqa_planes-fp8-v1[2x128]'),
    }
    entries = {'role':('role','draft'), 'bank':('bank','implicit'), 'split':('split','unspecified'),
               'negative-rank':('rank',-1), 'bool-rank':('rank',False), 'string-cache':('cache','0'),
               'negative-cache':('cache',-1), 'float-cache':('cache',2.0), 'record-type':('record',True),
               'record-version':('record','gqa_rows-i8-v2[4x128]'), 'record-shape':('record','gqa_rows-i8-v1[0x128]'),
               'unknown-format':('record','gqa_planes-x-v1[2x128]')}
    if case == 'manifest-type':
        manifest = [manifest]
    elif case in entries:
        k, v = entries[case]
        manifest['target'][0][k] = v
    else:
        muts[case]()
    path = tmp_path/'expected.json'
    path.write_text(json.dumps({'a':manifest,'b':manifest}))
    with pytest.raises(ValueError, match=reason):
        golden.golden_kv_records.expectations(path.read_bytes(), ['a','b'], [('a','b')])


@pytest.mark.parametrize('case', ['drop-rank','extra-owner','rank-swap-same-total','local-width','mixed',
                                  'wrong-role','wrong-bank','wrong-split','wrong-swa','wrong-draft'])
def test_native_records_compare_each_local_owner(tmp_path, monkeypatch, case):
    expected, state = native_record_pair(tmp_path, monkeypatch)
    manifest = expected['b']
    manifest['target'] = [native_owner('target','msa',f'gqa_planes-{fmt}-v1[2x128]',rank=rank, split='heads')
                          for rank, fmt in enumerate(('bf16','i8'))]
    raw = json.dumps(expected).encode()
    (tmp_path/'kv-record-declaration.json').write_bytes(raw)
    state['expected_kv_file_sha256'] = hashlib.sha256(raw).hexdigest()
    state['expected_kv_sha256']['b'] = golden.golden_kv_records.declaration_hash(manifest)
    actual = json.loads(json.dumps(manifest))
    a, b = actual['target']
    if case == 'drop-rank':
        actual['target'].pop()
    elif case == 'extra-owner':
        actual['target'].append(dict(b, cache=1))
    elif case == 'rank-swap-same-total':
        a['record'], b['record'] = b['record'], a['record']
    elif case == 'local-width':
        b['record'] = b['record'].replace('[2x128]', '[4x128]')
    elif case == 'mixed':
        b['record'] = a['record']
    elif case == 'wrong-bank':
        b['bank'] = 'kv'
    elif case == 'wrong-split':
        b['split'] = 'layers'
    elif case == 'wrong-role':
        b['role'] = 'swa'
    elif case == 'wrong-swa':
        actual['swa'][1]['record'] = 'gqa_rows-bf16-v1[4x128]'
    elif case == 'wrong-draft':
        actual['draft'][0]['record'] = 'recurrent:gqa_planes-fp8-v1[4x128]'
    folder = tmp_path/'b/r1'
    (folder/'kv-records.json').write_text(json.dumps({'kv_records':actual, 'vocab':8}))
    (folder/'log').write_text('golden kv_records '+json.dumps(actual)+'\n')
    assert 'error' in check_native_pair(state)


def test_native_records_reject_candidate_only_row_dump(tmp_path, monkeypatch):
    _, state = native_record_pair(tmp_path, monkeypatch)
    (tmp_path/'b/r1/row-00000001.safetensors').touch()
    assert 'different sets of row dump' in check_native_pair(state)['error']


def test_native_records_reject_candidate_only_logits_file(tmp_path, monkeypatch):
    _, state = native_record_pair(tmp_path, monkeypatch)
    (tmp_path/'b/r1/logits.bin').touch()
    assert 'different sets of logits' in check_native_pair(state)['error']


def test_native_records_reject_modified_declaration_hash(tmp_path, monkeypatch):
    _, state = native_record_pair(tmp_path, monkeypatch)
    state['expected_kv_sha256']['a'] = '00' * 32
    assert 'hash mismatch' in check_native_pair(state)['error']


def test_native_records_reject_header_only_rank_as_boolean(tmp_path, monkeypatch):
    expected, state = native_record_pair(tmp_path, monkeypatch)
    manifest = json.loads(json.dumps(expected['a']))
    manifest['target'][0]['rank'] = False  # Python compares False equal to 0.
    (tmp_path/'a/r1/log').write_text('golden kv_records '+json.dumps(manifest)+'\n')
    assert 'invalid rank' in check_native_pair(state)['error']


def test_native_pair_with_sparks_verifies_packages_and_preserves_worker_settings(tmp_path, monkeypatch):
    _, state = native_record_pair(tmp_path, monkeypatch)
    for name in ('a', 'b'):
        folder = tmp_path/name/'r1'
        packages = folder.parent/'spark-packages'
        manifest = packages/'fp8/manifest.json'
        manifest.parent.mkdir(parents=True)
        manifest.write_text('{"package":"fixture"}')
        path = folder/'argv.json'
        run = json.loads(path.read_text())
        run['spark_packages'] = {'fp8/manifest.json':hashlib.sha256(manifest.read_bytes()).hexdigest()}
        run['argv'][2:2] = ['-v', str(packages)+':/opt/cuteafd/spark:ro']
        worker = 'golden-test-worker-'+name
        run['workers'] = [dict(host='fixture-host',rank=0,container=worker,seal_sha256='ab'*32,image_id=IMAGE,
            argv=['docker','run','--name',worker,'--label',f'cuteafd.golden-run=test/{name}',IMAGE,'expertd-native'])]
        path.write_text(json.dumps(run))
    assert check_native_pair(state)['byte_identical']
    manifest.write_text('{"package":"other"}')
    assert 'worker package files' in check_native_pair(state)['error']
    manifest.write_text('{"package":"fixture"}')
    run['workers'][0]['argv'].append('--different-worker-argument')
    path.write_text(json.dumps(run))
    assert 'workers' in check_native_pair(state)['error']


@pytest.mark.parametrize('case', ['sidecar-only','header-only','auxiliary-only','unclean','wrong-repeat','boolean-exit',
    'missing-snapshot-both','argv-suffix','unexpected-option','empty-option','missing-option','missing-container'])
def test_native_pair_separate_receipts(tmp_path, monkeypatch, case):
    expected, state = native_record_pair(tmp_path, monkeypatch)
    b = tmp_path/'b/r1'
    if case == 'sidecar-only':
        (b/'kv-records.json').write_text(json.dumps({'kv_records':expected['a'], 'vocab':8}))
    elif case == 'header-only':
        (b/'log').write_text('golden kv_records '+json.dumps(expected['a'])+'\n')
    elif case == 'auxiliary-only':
        (b/'result.json').write_text(json.dumps({'kv_records':expected['a']}))
    else:
        paths = [b/'argv.json']
        if case in ('missing-snapshot-both', 'missing-container'):
            paths.append(tmp_path/'a/r1/argv.json')
        for path in paths:
            r = json.loads(path.read_text())
            if case == 'unclean':
                r['source_dirty'] = 0
            elif case == 'wrong-repeat':
                r['repeat'] = True
            elif case == 'boolean-exit':
                r['exit'] = False
            elif case == 'missing-snapshot-both':
                r['snapshot'] = ''
            elif case == 'argv-suffix':
                r['argv'][-1] = 'fp8'
            elif case == 'missing-container':
                r['container'] = ''
            else:
                delta = {'unexpected-option':['--unrelated','fp8'],
                         'empty-option':['--gqa-kv-cache='], 'missing-option':['--gqa-kv-cache']}[case]
                r['argv'].extend(delta)
                r['golden'].extend(delta)
            path.write_text(json.dumps(r))
    assert 'error' in check_native_pair(state)


def test_native_declaration_requires_complete_named_pairs(tmp_path):
    record = native_records([native_owner('target','kv','gqa_rows-fp8-v1[4x128]')])
    path = tmp_path/'declaration.json'
    path.write_text(json.dumps({'a':record, 'b':record}))
    # Identical controls are permitted if explicitly declared for each arm.
    assert golden.golden_kv_records.expectations(path.read_bytes(), ['a','b'], [('a','b')])['a'] == record
    for arms, pairs in [(['a','b'], []), (['a','b'], [('a','absent')]), (['a'], [('a','a')])]:
        with pytest.raises(ValueError, match='name every arm'):
            golden.golden_kv_records.expectations(path.read_bytes(), arms, pairs)


def test_native_pair_refuses_contradictory_per_window_probe(tmp_path, monkeypatch):
    expected, state = native_record_pair(tmp_path, monkeypatch)
    for arm in ('a','b'):
        folder = tmp_path/arm/'r1'
        provenance = {'kv_records':expected[arm]}
        report = {'reference_manifest_sha256':'cd'*32, 'score':{'records':[{'window':'fixture','position':1,'role':'gen'}]},
                  'provenance':provenance}
        (folder/'fidelity.json').write_text(json.dumps(report))
        (folder/'fixture.json').write_text(json.dumps({'probe':{'prompt_ids':[1, 5], 'provenance':provenance}}))
    assert check_native_pair(state)['byte_identical']
    (tmp_path/'a/r1/fixture.json').write_text(json.dumps({'probe':{'prompt_ids':[1, 5], 'provenance':{'kv_records':expected['b']}}}))
    assert 'probe fixture disagrees' in check_native_pair(state)['error']


@pytest.mark.parametrize('args,reason', [
    (['--gqa-kv-cache', '--next'], 'missing golden argument'),
    (['--gqa-kv-cache='], 'empty golden argument'),
])
def test_native_records_reject_malformed_option(args, reason):
    with pytest.raises(ValueError, match=reason):
        golden.golden_kv_records.without_record_options(args, {'target'})


def test_native_records_require_generated_container_identity():
    with pytest.raises(ValueError, match='container identity'):
        golden.golden_kv_records.launch_settings(['docker','run'], '', 'a')


def test_native_records_reject_unsafe_window_identifier(tmp_path, monkeypatch):
    expected, state = native_record_pair(tmp_path, monkeypatch)
    (tmp_path/'b/r1/fidelity.json').write_text(json.dumps({'reference_manifest_sha256':'cd'*32, 'score':{'records':[{'window':'../invalid'}]},
                                                          'provenance':{'kv_records':expected['b']}}))
    assert 'invalid probe window identifier' in check_native_pair(state)['error']


@pytest.mark.parametrize('case,reason', [
    ('raw-whitespace', 'file hash mismatch'), ('changed-declaration','differs from saved plan'),
    ('nested-duplicate','duplicate field'), ('trailing-json','Extra data'), ('trailing-text','Extra data'),
    ('nonfinite','invalid JSON number'),
])
def test_native_records_bind_original_bytes_and_exact_parsed_declaration(tmp_path, monkeypatch, case, reason):
    expected, state = native_record_pair(tmp_path, monkeypatch)
    path = tmp_path/'kv-record-declaration.json'
    raw = path.read_bytes()
    if case == 'raw-whitespace':
        raw += b' \n'
    elif case == 'changed-declaration':
        raw = json.dumps({'a':expected['b'], 'b':expected['a']}).encode()
    elif case == 'nested-duplicate':
        raw = raw.replace(b'"cache": 5', b'"cache": 9,"cache": 5', 1)
    elif case == 'nonfinite':
        raw = raw.replace(b'"cache": 5', b'"cache": NaN', 1)
    else:
        raw += b' {}' if case == 'trailing-json' else b' prose'
    path.write_bytes(raw)
    if case != 'raw-whitespace':
        state['expected_kv_file_sha256'] = hashlib.sha256(raw).hexdigest()
    assert reason in check_native_pair(state)['error']


def test_native_records_receipt_keeps_raw_and_canonical_hashes(tmp_path, monkeypatch):
    expected, state = native_record_pair(tmp_path, monkeypatch)
    assert check_native_pair(state)['byte_identical']
    receipt = json.loads((tmp_path/'kv-record-pair-a-b-r1.json').read_bytes())
    raw = (tmp_path/'kv-record-declaration.json').read_bytes()
    assert receipt['declaration_file_sha256'] == hashlib.sha256(raw).hexdigest()
    assert receipt['matched_records'] == expected
    for name, record in expected.items():
        canonical = json.dumps(record,sort_keys=True,separators=(',',':')).encode()
        assert receipt['declaration_sha256'][name] == hashlib.sha256(canonical).hexdigest()
        assert receipt['producer_file_sha256'][name] == {
            file: hashlib.sha256((tmp_path/name/'r1'/file).read_bytes()).hexdigest()
            for file in ('kv-records.json','log','argv.json','tokens.bin')}


@pytest.mark.parametrize('case', ['tokens-missing', 'tokens-different', 'reference-hash', 'prompt-ids',
                                  'row-position', 'row-role', 'missing-reference', 'unknown-role', 'invalid-prompt'])
def test_native_records_bind_saved_tokens_and_scored_fixture_identity(tmp_path, monkeypatch, case):
    expected, state = native_record_pair(tmp_path, monkeypatch)
    for arm in ('a','b'):
        folder = tmp_path/arm/'r1'
        (folder/'tokens.bin').unlink()
        if arm == 'a' or case != 'tokens-missing':
            (folder/'tokens.bin').write_bytes(b'\x04\0\0\0' if arm == 'a' or case != 'tokens-different' else b'\x05\0\0\0')
        row = {'window':'fixture', 'position':2 if arm == 'a' or case != 'row-position' else 1,
               'role':'ctx' if arm == 'b' and case == 'row-role' else 'gen'}
        if case == 'unknown-role':
            row['role'] = 'unknown'
        pin = 'ab'*32 if arm == 'a' or case != 'reference-hash' else 'cd'*32
        report = {'reference_manifest_sha256':pin, 'score':{'records':[row]}, 'provenance':{'kv_records':expected[arm]}}
        if case == 'missing-reference':
            del report['reference_manifest_sha256']
        (folder/'fidelity.json').write_text(json.dumps(report))
        prompt = [3, 5 if arm == 'a' or case != 'prompt-ids' else 7, 4]
        if case == 'invalid-prompt':
            prompt[1] = True
        (folder/'fixture.json').write_text(json.dumps({'probe':{'prompt_ids':prompt,'provenance':report['provenance']}}))
    assert 'error' in check_native_pair(state)


@pytest.mark.parametrize('case,err', [
    ('absent','missing token evidence'), ('unrelated','missing token evidence'), ('empty','invalid token byte'),
    ('partial','invalid token byte'), ('out-of-vocab','outside vocabulary'), ('no-output','no reportable output'),
    ('extra-digest','different sets of digest'),
])
def test_native_records_require_output_local_valid_tokens(tmp_path, monkeypatch, case, err):
    _, state = native_record_pair(tmp_path, monkeypatch)
    assert check_native_pair(state)['byte_identical']
    for arm in ('a','b'):
        directory = tmp_path/arm/'r1'
        tokens = directory/'tokens.bin'
        if case == 'absent':
            tokens.unlink()
        elif case == 'unrelated':
            (directory/'elsewhere').mkdir()
            tokens.rename(directory/'elsewhere/tokens.bin')
        elif case in ('empty','partial','out-of-vocab'):
            tokens.write_bytes({'empty':b'','partial':b'abc','out-of-vocab':(8).to_bytes(4, 'little')}[case])
        elif case == 'no-output':
            (directory/'logits-sha256.json').unlink()
        elif case == 'extra-digest' and arm == 'b':
            (directory/'extra').mkdir()
            (directory/'extra/logits-sha256.json').write_text('{}')
    assert err in check_native_pair(state)['error']
    assert not (tmp_path/'kv-record-pair-a-b-r1.json').exists()


@pytest.mark.parametrize('case,err', [
    ('aligned',None), ('wrong-row','row dump positions'), ('bool-row','row dump positions'),
    ('unrelated-window','missing token evidence'), ('outside-prompt','outside the saved prompt'),
    ('raw-extent','raw logits extent'), ('unrelated-raw','missing token evidence')])
def test_native_records_bind_actual_row_outputs_to_prompt(tmp_path, monkeypatch, case, err):
    expected, state = native_record_pair(tmp_path, monkeypatch)
    for arm in ('a','b'):
        directory = tmp_path/arm/'r1'
        (directory/'tokens.bin').unlink()
        (directory/'logits-sha256.json').unlink()
        scored = {'window':'one','position':2 if case == 'outside-prompt' else 1,'role':'gen'}
        provenance = {'kv_records':expected[arm]}
        (directory/'fidelity.json').write_text(json.dumps({'provenance':provenance, 'reference_manifest_sha256':'ab'*32,
                                                           'score':{'records':[scored]}}))
        (directory/'one.json').write_text(json.dumps({'probe':{'prompt_ids':[3,4],'provenance':provenance}}))
        rows = directory/('other' if case == 'unrelated-window' else 'one')
        rows.mkdir()
        (rows/'row-00000000.safetensors').touch()
        pos = {'wrong-row':2, 'bool-row':True}.get(case,1)
        (rows/'manifest.jsonl').write_text(json.dumps({'position':pos})+'\n')
        if case in ('raw-extent', 'unrelated-raw'):
            (directory/('two.raw-logits.bin' if case == 'unrelated-raw' else 'one.raw-logits.bin')).write_bytes(b'x')
    files = [(rows.name, 'rows')]
    if case in ('raw-extent', 'unrelated-raw'):
        files.append(('two.raw-logits.bin' if case == 'unrelated-raw' else 'one.raw-logits.bin', 'bin'))
    if err:
        with pytest.raises(ValueError, match=err):
            golden.golden_kv_records.check_pair(tmp_path,'a','b',1,expected,8,files)
    else:
        # Exercise just provenance; the numeric reader has its own real safetensors tests.
        proofs, widths = golden.golden_kv_records.check_pair(tmp_path,'a','b',1,expected,8,files)
        assert 'one/manifest.jsonl' in proofs['a']
        assert widths == {'a':8, 'b':8}

@pytest.mark.parametrize('arms,value,reason', [
    (('a',), None, 'missing or invalid native vocabulary'),
    (('b',), True, 'missing or invalid native vocabulary'),
    (('a','b'), 0, 'missing or invalid native vocabulary'),
    (('a',), 9, 'native vocabulary differs from comparison width'),
    (('b',), 9, 'native vocabulary differs from comparison width'),
    (('a','b'), 9, 'native vocabulary differs from comparison width'),
])
def test_native_pair_requires_each_producers_vocabulary(tmp_path, monkeypatch, arms, value, reason):
    _, state = native_record_pair(tmp_path, monkeypatch)
    assert check_native_pair(state)['byte_identical']
    receipt = tmp_path/'kv-record-pair-a-b-r1.json'
    assert json.loads(receipt.read_bytes())['vocab'] == 8
    assert json.loads(receipt.read_bytes())['producer_vocab'] == {'a':8, 'b':8}
    for arm in arms:
        path = tmp_path/arm/'r1/kv-records.json'
        data = json.loads(path.read_bytes())
        if value is None:
            del data['vocab']
        else:
            data['vocab'] = value
        path.write_text(json.dumps(data))
    assert check_native_pair(state)['error'] == f'{arms[0]}: {reason}'
    assert not receipt.exists()


def test_native_pair_refuses_correct_length_different_valid_tokens(tmp_path, monkeypatch):
    _, state = native_record_pair(tmp_path, monkeypatch)
    (tmp_path/'b/r1/tokens.bin').write_bytes(struct.pack('<II', 1, 6))
    assert check_native_pair(state)['error'] == "a:b: native golden inputs differ outside expected KV records: ['tokens']"
    assert not (tmp_path/'kv-record-pair-a-b-r1.json').exists()


def test_native_pair_metric_only_produces_no_identity_receipt(tmp_path, monkeypatch):
    _, state = native_record_pair(tmp_path, monkeypatch)
    del state['expected_kv_records']
    for arm in ('a','b'):
        (tmp_path/arm/'r1/kv-records.json').unlink()
        (tmp_path/arm/'r1/tokens.bin').unlink()
    metrics = check_native_pair(state)
    assert metrics['byte_identical']
    assert not any('kv' in key for key in metrics)
    assert not list(tmp_path.glob('kv-record-pair-*.json'))


@pytest.mark.parametrize('bad_arm', ['a','b'])
def test_native_pair_requires_consistent_nested_dump_vocabulary(tmp_path, monkeypatch, bad_arm):
    expected, state = native_record_pair(tmp_path, monkeypatch)
    for arm in ('a','b'):
        directory = tmp_path/arm/'r1/logits'
        directory.mkdir()
        (directory/'kv-records.json').write_text(json.dumps({'kv_records':expected[arm], 'vocab':8}))
    assert check_native_pair(state)['byte_identical']
    path = tmp_path/bad_arm/'r1/logits/kv-records.json'
    path.write_text(json.dumps({'kv_records':expected[bad_arm], 'vocab':9}))
    assert check_native_pair(state)['error'] == f'{bad_arm}: dump vocabulary differs from comparison width'
    assert not (tmp_path/'kv-record-pair-a-b-r1.json').exists()
