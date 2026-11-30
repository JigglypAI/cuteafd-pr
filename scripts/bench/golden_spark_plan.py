"""CPU admission for Spark workers started by golden-run."""
import json
import math
import subprocess


def sample(repo, hosts):
    command = ['bash', '-c', 'source scripts/lib/release-common.sh; release_spark_memory_samples "$@"',
               'golden-run', *hosts]
    result = subprocess.run(command, cwd=repo, capture_output=True, text=True, timeout=150)
    if result.returncode:
        detail = result.stderr.strip().splitlines()
        raise ValueError('cannot measure Spark memory' + (': ' + detail[-1] if detail else ''))
    return json.loads(result.stdout)


def validate_samples(rows, hosts):
    if not isinstance(rows, list) or len(rows) != len(hosts):
        raise ValueError('missing Spark memory measurements')
    for host, row in zip(hosts, rows):
        if (not isinstance(row, dict) or row.get('host') != host or not isinstance(row.get('boot_id'), str) or not row['boot_id']
                or type(row.get('bytes')) is not int or row['bytes'] <= 0
                or type(row.get('carveout_bytes')) is not int or row['carveout_bytes'] < 0
                or row['carveout_bytes'] % (2 << 20) or type(row.get('cached')) is not bool
                or type(row.get('age_seconds')) not in (int, float)
                or not math.isfinite(row['age_seconds']) or row['age_seconds'] < 0):
            raise ValueError(f'{host}: invalid Spark memory measurement')
    return rows


def options(argv):
    """Value-bearing CLI options, supporting both Clap spellings."""
    result = {}
    for index, token in enumerate(argv):
        if token.startswith('--'):
            key, equals, value = token.partition('=')
            result[key] = value if equals else (argv[index + 1] if index + 1 < len(argv)
                                                  and not argv[index + 1].startswith('--') else None)
    return result


SPARK_POLICY = {'--spark-memory-cap': 'SPARK_MEMORY_CAP', '--spark-reserve': 'SPARK_RESERVE',
                '--spark-carveout': 'SPARK_CARVEOUT', '--memory-padding': 'MEMORY_PADDING'}


def policy_args(cli, config):
    return [item for flag, key in SPARK_POLICY.items() if flag not in cli and config.get(key)
            for item in (flag, config[key])]


def rank_limits(repo, hosts, policy, container_limit):
    """All golden workers own routed experts. Serving credits measured attic bytes only to these ranks."""
    cap = policy.get('--spark-memory-cap')
    if cap is not None:
        # An explicit serving cap replaces the live sample in spark_memory::runtime_bytes.
        cmd = ['bash', '-c', 'source scripts/lib/release-common.sh; release_size_bytes "$1"',
               'golden-run', cap]
        try:
            result = subprocess.run(cmd, cwd=repo, capture_output=True, text=True, timeout=15)
        except (OSError, subprocess.TimeoutExpired) as error:
            raise ValueError(f'could not read --spark-memory-cap {cap!r}: {error}') from error
        if result.returncode or not result.stdout.strip().isdigit():
            raise ValueError(f'invalid --spark-memory-cap {cap!r}')
        budgets = [int(result.stdout)] * len(hosts)
        rows = None
    else:
        rows = validate_samples(sample(repo, hosts), hosts)
        if any(row['cached'] for row in rows):
            raise ValueError('Spark is busy at launch; require fresh idle measurements')
        if policy.get('--spark-carveout') == 'off':
            # The coordinator must install the same effective values, even for older sealed binaries.
            rows = [dict(row, carveout_bytes=0) for row in rows]
        budgets = [row['bytes'] + row['carveout_bytes'] for row in rows]
    for host, budget in zip(hosts, budgets):
        if not 0 < budget < 2**64:
            raise ValueError(f'{host}: Spark worker budget outside the supported byte range')
        if container_limit is not None and container_limit <= budget:
            raise ValueError(f'{host}: --worker-memory-bytes must exceed worker budget {budget}')
    return rows, budgets
