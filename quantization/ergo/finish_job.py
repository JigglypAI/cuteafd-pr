"""Launch the restartable CPU-only Ergo finalization job and wait for the producer unit."""
from __future__ import annotations

import argparse
from datetime import datetime, timedelta, timezone
import fcntl
import json
import os
from pathlib import Path
import re
import socket
import stat
from statistics import median
from zoneinfo import ZoneInfo
import subprocess
import sys
import time

from inkling2.publish import manifest_digest
from kimi_k3.uniform_k2.storage import atomic_json, canonical, sha256_file
from . import lineage, provenance, recipe, transfer
from .finish import ADOPTION_ROOT, add_paths, finish, load, validate_completion
from .handoff import handoff, layout, retire

CACHE = Path('/home/tj/Developer/cuteafd/peerswarm.state/caches/ergo-mc-192')


def producer_state(unit):
    if not re.fullmatch(r'[a-zA-Z0-9_@.-]+[.]service', unit) or unit.startswith('-'):
        raise ValueError('an exact production service unit is required')
    result = subprocess.run(['systemctl', '--user', 'show', unit, '-p', 'ActiveState', '-p', 'LoadState',
                             '-p', 'Result'], capture_output=True, text=True)
    fields = dict(line.split('=', 1) for line in result.stdout.splitlines() if '=' in line)
    if result.returncode and fields.get('LoadState') != 'not-found':
        raise RuntimeError('cannot inspect the production service')
    if fields.get('ActiveState') == 'failed' or fields.get('Result', '') not in ('', 'success'):
        raise RuntimeError('production service reported failure')
    if fields.get('ActiveState') in ('active', 'activating', 'deactivating', 'reloading'):
        return 'running'
    if fields.get('LoadState') == 'not-found' or fields.get('ActiveState') == 'inactive':
        return 'stopped'
    raise RuntimeError('unknown production service state')


def progress(root, unit):
    report = dict(status='waiting-for-production', unit=unit, time=datetime.now(timezone.utc).isoformat())
    path = root / 'frontier.json'
    if path.is_file():
        frontier = load(path)
        count = frontier['next_layer']
        report.update(phase=frontier['phase'], completed_layers=count)
        if count:
            timings = [load(root / 'timing' / f'layer-{i:03}.json') for i in range(count)]
            report['completed_layer_encodes'] = sum(t['encode_operations'] for t in timings)
            report['last_layer_seconds'] = timings[-1]['elapsed_seconds']
            if count > 1 and count < recipe.LAYERS:
                report['remaining_decoder_seconds_at_median_moe_time'] = round(
                    median(t['elapsed_seconds'] for t in timings[1:]) * (recipe.LAYERS - count))
                last = datetime.fromisoformat(timings[-1]['completed_at'])
                eta = last + timedelta(seconds=report['remaining_decoder_seconds_at_median_moe_time'])
                report['decoder_eta_asia_taipei'] = eta.astimezone(ZoneInfo('Asia/Taipei')).isoformat()
    return report


def wait(root, unit):
    last_notice = 0.0
    while producer_state(unit) == 'running':
        now = time.monotonic()
        if not last_notice or now - last_notice >= 1800:
            print(json.dumps(progress(root, unit)), flush=True)
            last_notice = now
        time.sleep(60)
    identity, active_key, _ = lineage.active_identity_for_root(root)
    validate_completion(root, identity)
    attempt = load(root / 'attempt.json')
    if attempt.get('status') != 'closed' or attempt.get('identity_sha256') != active_key:
        raise ValueError('numerical producer has not closed this attempt')


def retire_received(checkout, root, published, placed, *, lineage_identities=None):
    # Only the verified public OIDs, sizes and placement receipt leave MaxQ.
    trimmed = {k: published[k] for k in ('schema', 'status', 'identity', 'repo_id', 'revision', 'manifest_sha256')}
    if lineage_identities is not None:
        trimmed['lineage_identities'] = lineage_identities
    trimmed['files'] = {n: {k: r[k] for k in ('sha256', 'bytes', 'hub_oid')} for n, r in published['files'].items()}
    ssh_command = ['env', 'PYTHONPATH=' + str(checkout / 'quantization'), 'python3', '-m',
                   'ergo.finish_job', 'retire-received', str(root)]
    data = canonical([trimmed, placed]).encode() + b'\n'
    result = subprocess.run(transfer.receiver_ssh(checkout, ssh_command), input=data, capture_output=True)
    if result.returncode:
        raise RuntimeError('raptor transfer retirement failed: ' + result.stderr.decode(errors='replace')[-2000:])
    identity = {k: published[k] for k in ('repo_id', 'revision', 'manifest_sha256')}
    if json.loads(result.stdout) != identity:
        raise ValueError('raptor retirement does not match the published revision')


def publisher_env():
    # The numerical overlay pins a different Hub for Transformers. The
    # publisher imports only the checkout and the task venv's qualified SDK.
    env = dict(os.environ, PYTHONPATH=str(Path(__file__).resolve().parents[1]), PYTHONNOUSERSITE='1',
               CUDA_VISIBLE_DEVICES='', HF_HUB_DISABLE_XET='1', HF_HUB_OFFLINE='0')
    env.pop('PYTHONHOME', None)
    return env


def check_token_file(path):
    if not path.is_absolute() or any(p.is_symlink() for p in (path, *path.parents)):
        raise ValueError('publication credential requires an absolute host-local regular file')
    try:
        info = path.stat()
        private_parent = any(p.stat().st_uid == os.getuid() and p.stat().st_mode & 0o011 == 0
                             for p in path.parents)
    except OSError:
        raise ValueError('publication credential file is unavailable') from None
    if (not stat.S_ISREG(info.st_mode) or info.st_uid != os.getuid() or not info.st_mode & 0o400
            or (info.st_mode & 0o077 and not private_parent)):
        raise ValueError('publication credential requires an owner-readable private file or directory')
    return info


def lifecycle(args):
    host = socket.gethostname().split('.')[0].lower()
    if host != 'maxq':
        raise ValueError('run the postproduction job on MaxQ')
    root = args.root.resolve(strict=True)
    if args.adoption_root != ADOPTION_ROOT:
        raise ValueError('expected the Ergo task leaf under SparkNest import-sources')
    receipts = root / 'finish'
    output, publication, stage = (args.adoption_root / n for n in ('package', 'publication', 'hf-stage'))
    token = args.token_file or Path.home() / '.cache/huggingface/token'
    if not (publication / 'publication-complete.json').is_file():
        check_token_file(token)
    def verify_producer():
        provenance.verify(args.producer_checkout, root, args.producer_attestation,
                          args.attestation_sha256, args.producer_identity)

    verify_producer()
    wait(root, args.producer_unit)
    verify_producer()
    receipts.mkdir(mode=0o700, exist_ok=True)
    with (receipts / 'lifecycle.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if (receipts / 'lifecycle-complete.json').exists():
            saved = load(receipts / 'lifecycle-complete.json')
            published = load(receipts / 'publication-complete.json')
            if (saved['repo_id'] != recipe.TARGET_REPO or published['repo_id'] != saved['repo_id']
                    or saved['revision'] != published['revision'] or saved['manifest_sha256'] != manifest_digest(published['files'])
                    or load(receipts / 'handoff-cleanup-complete.json')['identity'] != saved):
                raise ValueError('completed lifecycle receipts differ')
            return saved
        completed = receipts / 'numerical-complete.json'
        if not completed.exists():
            finish(root, args.snapshot, args.remote_checkout, args.remote_root, host, args.adoption_root)
        _, active_key, run_lineage = lineage.active_identity_for_root(root)
        proof = load(completed)
        if (proof.get('status') != 'passed' or proof['repository'] != recipe.TARGET_REPO or proof['output'] != str(output)
                or proof != load(publication / 'numerical-complete.json') or proof['source_identity_sha256'] != active_key
                or proof['plain_loader']['status'] != 'passed' or proof['encode_operations'] != 32770
                or (output.exists() and proof['validation_sha256'] != sha256_file(output / 'package-validation.json'))):
            raise ValueError('numerical completion or validated package differs')
        # The SDK loads HTTP configuration on import. Use a fresh CPU process
        # and keep the token solely on stdin for the duration of this call.
        token_stat = None if (publication / 'publication-complete.json').is_file() else check_token_file(token)
        with (open(os.devnull, 'rb') if token_stat is None else open(
                token, 'rb', opener=lambda path, flags: os.open(path, flags | os.O_NOFOLLOW))) as secret:
            if token_stat is not None and not os.path.samestat(token_stat, os.fstat(secret.fileno())):
                raise ValueError('publication credential file changed before use')
            subprocess.run([sys.executable, '-P', '-s', '-m', 'ergo.publish', '--root', str(publication),
                            '--output', str(output)], stdin=secret, check=True, env=publisher_env())
        published = load(publication / 'publication-complete.json')
        atomic_json(receipts / 'publication-complete.json', published)
        placement = layout(host)
        placed = handoff(publication, output, stage, layout=placement)
        atomic_json(receipts / 'handoff-complete.json', placed)
        if run_lineage is not None:
            retire_received(args.remote_checkout, args.remote_root, published, placed,
                            lineage_identities=run_lineage.writer_identity_list)
        else:
            retire_received(args.remote_checkout, args.remote_root, published, placed)
        local = retire(publication, output, layout=placement)
        atomic_json(receipts / 'handoff-cleanup-complete.json', local)
        identity = {k: published[k] for k in ('repo_id', 'revision', 'manifest_sha256')}
        if local['identity'] != identity or local['status'] != 'passed':
            raise ValueError('standalone task cleanup receipt differs')
        atomic_json(receipts / 'lifecycle-complete.json', identity)
        return identity


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='action', required=True)
    for action in ('launch', 'run'):
        p = sub.add_parser(action)
        add_paths(p)
        p.add_argument('--producer-unit', required=True)
        p.add_argument('--producer-identity', required=True)
        p.add_argument('--producer-checkout', required=True, type=Path)
        p.add_argument('--producer-attestation', required=True, type=Path)
        p.add_argument('--attestation-sha256', required=True)
        p.add_argument('--token-file', type=Path)
        if action == 'launch':
            p.add_argument('--maxq-checkout', type=Path, required=True)
            p.add_argument('--maxq-python', type=Path, default=CACHE / 'venv/bin/python')
            p.add_argument('--vendor-site', type=Path, default=CACHE / 'vendor/site')
    sub.add_parser('retire-received').add_argument('root', type=Path)
    args = parser.parse_args()
    if args.action == 'retire-received':
        if socket.gethostname().split('.')[0].lower() != 'raptor':
            parser.error('private staging cleanup belongs on raptor')
        published, placed = transfer.read(sys.stdin.buffer)
        print(json.dumps(transfer.clean_groups(args.root, published, placed)))
    elif args.action == 'run':
        os.umask(0o077)
        os.environ['CUDA_VISIBLE_DEVICES'] = ''
        print(json.dumps(lifecycle(args)), flush=True)
    else:
        paths = (args.root, args.snapshot, args.remote_checkout, args.remote_root,
                 args.maxq_checkout, args.maxq_python, args.vendor_site, args.adoption_root,
                 args.producer_checkout, args.producer_attestation)
        if args.token_file is not None:
            paths += (args.token_file,)
        if any(not p.is_absolute() for p in paths):
            parser.error('supply absolute host paths')
        if args.adoption_root != ADOPTION_ROOT:
            parser.error('expected --adoption-root ' + str(ADOPTION_ROOT))
        command = ['peerswarm', 'job', 'run', '--name', 'ergo192-finish', '--peer', 'codex', '--item', '192',
                   '--host', 'maxq', '--notify-master', '--workdir', str(args.maxq_checkout),
                   '--', 'env', 'CUDA_VISIBLE_DEVICES=', 'PYTHONDONTWRITEBYTECODE=1',
                   'PYTHONPATH=' + str(args.vendor_site) + ':' + str(args.maxq_checkout / 'quantization'),
                   str(args.maxq_python), '-m', 'ergo.finish_job', 'run', '--producer-unit', args.producer_unit,
                   '--producer-identity', args.producer_identity, '--attestation-sha256', args.attestation_sha256]
        for key in ('root', 'snapshot', 'remote_root', 'remote_checkout', 'adoption_root', 'token_file',
                    'producer_checkout', 'producer_attestation'):
            value = getattr(args, key)
            if value is not None:
                command.extend(['--' + key.replace('_', '-'), str(value)])
        subprocess.run(command, check=True)


if __name__ == '__main__':
    main()
