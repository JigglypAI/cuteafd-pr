"""Check native golden KV producer receipts against expectations saved before the run."""
import hashlib
import json
from pathlib import Path
import re


_SCHEMA = 'cuteafd.kv-records/2'
_RECORD = re.compile(r'(?:gqa_(?:rows|planes)-(?:bf16|fp8|i8|i8:i4|i4)|gqa_page_planes-fp8)-v1\[[1-9][0-9]*x[1-9][0-9]*\]')
_DRAFT = re.compile(r'(?:dflash|block_dspark|recurrent|native_mtp):(' + _RECORD.pattern + ')')
_OPTIONS = {'--gqa-kv-cache': 'target', '--swa-kv-cache': 'swa', '--draft-kv-cache': 'draft'}


def parse(text):
    def unique(pairs):
        out = {}
        for key, value in pairs:
            if key in out:
                raise ValueError(f'duplicate field {key!r} in KV provenance')
            out[key] = value
        return out
    return json.loads(text, object_pairs_hook=unique)


_BANKS = {'target': ('kv', 'msa', 'global_cache', 'global_pages'),
          'swa': ('ring',), 'draft': ('mtp', 'paged', 'window')}
_OWNER_FIELDS = {'role', 'rank', 'bank', 'cache', 'split', 'record'}


def declaration_hash(record):
    encoded = json.dumps(record, sort_keys=True, separators=(',', ':')).encode('ascii')
    return hashlib.sha256(encoded).hexdigest()


def validate(records):
    if not isinstance(records, dict) or set(records) != {'schema', 'source', 'target', 'swa', 'draft'}:
        raise ValueError('invalid native KV manifest fields')
    if records['schema'] != _SCHEMA:
        raise ValueError('unknown native KV schema')
    if records['source'] != 'built':
        raise ValueError('native KV comparison requires records from built caches')
    for role, banks in _BANKS.items():
        owners = records[role]
        if owners is None and role != 'target':
            continue
        if not isinstance(owners, list) or not owners:
            raise ValueError(f'{role}: expected nonempty owner list')
        previous = None
        for entry in owners:
            if not isinstance(entry, dict) or set(entry) != _OWNER_FIELDS:
                raise ValueError(f'{role}: invalid owner fields')
            if entry['role'] != role:
                raise ValueError(f'{role}: wrong owner role')
            if entry['bank'] not in banks:
                raise ValueError(f'{role}: unknown bank')
            if entry['split'] not in ('whole', 'layers', 'heads'):
                raise ValueError(f'{role}: unknown split')
            for field in ('rank', 'cache'):
                if type(entry[field]) is not int or entry[field] < 0:
                    raise ValueError(f'{role}: invalid {field}')
            record = entry['record']
            pattern = _DRAFT if role == 'draft' else _RECORD
            if not isinstance(record, str) or not pattern.fullmatch(record):
                raise ValueError(f'{role}: unknown physical KV record')
            key = (entry['rank'], entry['bank'], entry['cache'])
            if previous is not None and previous >= key:
                raise ValueError(f'{role}: duplicate or unordered owner')
            previous = key
    return records


def expectations(path, arms, pairs):
    expected = parse(Path(path).read_text())
    if not pairs or not isinstance(expected, dict) or set(expected) != set(arms) or set(arms) != {arm for pair in pairs for arm in pair}:
        raise ValueError('expected native KV records must name every arm and a comparison pair')
    for record in expected.values():
        validate(record)
    return expected


def without_record_options(tokens, allowed):
    result = []
    i = 0
    while i < len(tokens):
        token = tokens[i]
        name, equals, value = token.partition('=')
        if _OPTIONS.get(name) in allowed:
            if not equals:
                i += 1
                if i >= len(tokens) or tokens[i].startswith('--'):
                    raise ValueError(f'missing golden argument for {name}')
                value = tokens[i]
            if not value:
                raise ValueError(f'empty golden argument for {name}')
        else:
            result.append(token)
        i += 1
    return result


def launch_settings(argv, container, arm, directory=None, packages=None):
    normalized = list(argv)
    if not isinstance(container, str) or not container:
        raise ValueError('missing generated container identity')
    for i, value in enumerate(argv[:-1]):
        arg = argv[i + 1]
        if value == '--name' and arg == container:
            normalized[i + 1] = '<generated-container>'
        elif value == '--label' and arg.startswith('cuteafd.golden-run=') and arg.endswith('/' + arm):
            normalized[i + 1] = arg.removesuffix('/' + arm) + '/<arm>'
        elif value == '-v' and directory is not None and arg == str(directory.resolve()) + ':/out':
            normalized[i + 1] = '<arm-output>:/out'
        elif value == '-v' and packages is not None and arg == str(packages) + ':/opt/cuteafd/spark:ro':
            normalized[i + 1] = '<arm-packages>:/opt/cuteafd/spark:ro'
    return normalized


def arm_inputs(directory, arm, repeat, expected, allowed):
    actual = parse((directory / 'kv-records.json').read_text())
    if not isinstance(actual, dict) or validate(actual.get('kv_records')) != expected:
        raise ValueError(f'{arm}: actual native KV records differ from preregistration')
    with (directory / 'log').open() as log:
        headers = [parse(line.removeprefix('golden kv_records ')) for line in log if line.startswith('golden kv_records ')]
    if len(headers) != 1 or validate(headers[0]) != expected:
        raise ValueError(f'{arm}: missing, ambiguous or inconsistent actual KV header')

    run = parse((directory / 'argv.json').read_text())
    if (run.get('mode') != 'golden' or run.get('arm') != arm or type(run.get('repeat')) is not int
            or run['repeat'] != repeat or type(run.get('exit')) is not int or run['exit'] != 0
            or run.get('source_dirty') is not False):
        raise ValueError(f'{arm}: missing or unsuccessful clean native golden receipt')
    # Native producers also publish structured results beside their dumps. An old
    # or contradictory result in a qualified arm cannot borrow a newer header.
    for filename, location in (('result.json', None), ('fidelity.json', 'provenance'),
                               ('width-invariance.json', None), ('wide-batch-128.json', None),
                               ('kv-records.json', None)):
        for path in directory.rglob(filename):
            if path == directory/'kv-records.json':
                continue
            body = parse(path.read_text())
            if location is not None:
                # Both fidelity producers write one probe per scored window. Bind every
                # file named in the aggregate to the same cache receipt.
                windows = {row['window'] for row in body['score']['records']}
                for window in windows:
                    if not isinstance(window, str) or not window or Path(window).name != window:
                        raise ValueError(f'{arm}: invalid probe window identifier')
                    probe = parse(path.with_name(window + '.json').read_text())['probe']
                    if validate(probe['provenance']['kv_records']) != expected:
                        raise ValueError(f'{arm}: probe {window} disagrees with the expected KV records')
                body = body[location]
            if not isinstance(body, dict) or validate(body.get('kv_records')) != expected:
                raise ValueError(f'{arm}: native metadata {path.relative_to(directory)} disagrees with the expected KV records')

    fields = ('snapshot', 'image_id', 'seal_sha256', 'artifact_manifest_sha256', 'source_commit',
              'fixtures', 'spark_packages', 'gpus', 'locks', 'timeout_s', 'env', 'arm_env', 'expert_layers')
    for key in ('snapshot','image_id','seal_sha256','artifact_manifest_sha256','source_commit'):
        if not run.get(key):
            raise ValueError(f'{arm}: missing native golden provenance {key}')
    inputs = {k: run[k] for k in fields}
    packages = None
    if run['spark_packages'] is not None:
        packages = directory.parent / 'spark-packages'
        digests = {str(path.relative_to(packages)): hashlib.sha256(path.read_bytes()).hexdigest()
                   for path in packages.rglob('manifest.json')}
        if not packages.is_dir() or digests != run['spark_packages']:
            raise ValueError(f'{arm}: worker package files differ from saved digests')
    inputs['golden'] = without_record_options(run['golden'], allowed)
    # Preserve the entire launch vector. Only the generated container name and the arm's output
    # mount vary by construction. KV options may vary only for preregistered differing roles.
    golden = run['golden']
    if not golden or run['argv'][-len(golden):] != golden:
        raise ValueError(f'{arm}: saved golden arguments differ from the actual invocation')
    inputs['argv'] = launch_settings(run['argv'][:-len(golden)], run['container'], arm, directory, packages)
    inputs['workers'] = [{**worker, 'container': '<worker>', 'argv': launch_settings(
        worker['argv'], worker['container'], arm)} for worker in run['workers']]
    return inputs


def check_pair(root, left, right, repeat, expected):
    allowed = {role for role in ('target','swa','draft') if expected[left][role] != expected[right][role]}
    try:
        a, b = (arm_inputs(Path(root)/name/f'r{repeat}', name, repeat, expected[name], allowed)
                for name in (left, right))
    except (KeyError, TypeError, AttributeError) as error:
        raise ValueError(f'incomplete/malformed native golden pair receipt: {error}') from error
    if a != b:
        changed = [key for key in a if a[key] != b[key]]
        raise ValueError(f'{left}:{right}: native golden inputs differ outside expected KV records: {changed}')
