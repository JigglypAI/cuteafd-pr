"""Bounded GitHub history and causal evidence for exact PR activity receipts."""
from datetime import datetime, timezone
from email.parser import Parser
from email.utils import parsedate_to_datetime
import json
import re
import subprocess
import time


MAX_NODES = 10000
MAX_PAGES = 100
CAS_OBSERVATION_SECONDS = 20
SHA = re.compile(r'[0-9a-f]{40}\Z')
FIELDS = 'id number repository { nameWithOwner } updatedAt lastEditedAt headRefOid'
CONNECTIONS = {
    'timelineItems': '''__typename ... on Node { id }
        ... on PullRequestCommit { commit { oid } }
        ... on MergedEvent { createdAt commit { oid } }
        ... on ClosedEvent { createdAt }''',
    'userContentEdits': 'id editedAt createdAt updatedAt deletedAt diff',
}
ISSUE_FIELDS = ('number', 'node_id', 'html_url', 'title', 'body', 'state', 'created_at', 'updated_at',
                'closed_at', 'labels', 'assignees', 'milestone', 'locked', 'user')
PULL_FIELDS = (*ISSUE_FIELDS, 'draft', 'merged', 'merged_at', 'merge_commit_sha')


def clock():
    return datetime.now(timezone.utc).isoformat(timespec='milliseconds')


def timestamp(value):
    parsed = datetime.fromisoformat(value)
    if parsed.utcoffset() is None:
        raise ValueError('missing timestamp offset')
    return parsed


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def body(row):
    value = row['body']
    require(value is None or isinstance(value, str), 'invalid PR body')
    return '' if value is None else value


class GithubRequestRefused(ValueError):
    """An explicit HTTP 4xx response (never include the response body)."""


def gh_response(args, status, timeout):
    """Use only the explicit HTTP status and body of the actual request."""
    out = subprocess.run(['gh', 'api', '--include', *args], capture_output=True, text=True, timeout=timeout)
    header, separator, raw = out.stdout.partition('\n\n')
    line, _, fields = header.partition('\n')
    refused = re.fullmatch(r'HTTP/[\d.]+ (4\d\d)(?: .*)?', line)
    if separator and refused:
        raise GithubRequestRefused(f'GitHub refused request (HTTP {refused.group(1)})')
    if out.returncode:
        raise ValueError(f'GitHub request failed (gh exit {out.returncode}; result unclear)')
    require(separator and re.fullmatch(r'HTTP/[\d.]+ ' + str(status) + r'(?: .*)?', line),
            'ambiguous GitHub response status')
    return Parser().parsestr(fields), json.loads(raw)


def server_date(headers):
    dates = headers.get_all('Date')
    require(dates and len(dates) == 1, 'missing or ambiguous GitHub server date')
    server = parsedate_to_datetime(dates[0])
    require(server.utcoffset() is not None, 'missing GitHub server offset')
    return server


def mutation(method, endpoint, fields, status, timeout):
    args = ['--method', method, endpoint]
    for key, value in fields.items():
        args.extend(('-f', f'{key}={value}'))
    _, response = gh_response(args, status, timeout)
    require(isinstance(response, dict), 'missing mutation response')
    return response


def pages(repo, number, pull, issue, connection, deadline, post):
    owner, name = repo.split('/')
    query = '''query($owner:String!,$repo:String!,$number:Int!,$cursor:String){
        repository(owner:$owner,name:$repo){pullRequest(number:$number){%s
        %s(first:100,after:$cursor){totalCount pageInfo{hasNextPage endCursor} nodes{%s}}}}}''' % (
        FIELDS, connection, CONNECTIONS[connection])
    updated = timestamp(issue['updated_at'])
    cursor, total, metadata = None, None, None
    seen_ids, seen_cursors, result = set(), set(), []
    for _ in range(MAX_PAGES):
        remaining = deadline - time.monotonic()
        require(remaining > 0, 'PR proof deadline expired')
        args = ['graphql', '-f', 'query='+query, '-f', 'owner='+owner, '-f', 'repo='+name, '-F', f'number={number}']
        if cursor is not None:
            args.extend(('-f', 'cursor='+cursor))
        headers, reply = gh_response(args, 200, min(15, remaining))
        require(not reply.get('errors'), 'incomplete GraphQL response')
        server = server_date(headers)
        require(server > updated if post else server >= updated,
                'GitHub revision second still open or inconsistent')
        pr = reply['data']['repository']['pullRequest']
        meta = {key: pr[key] for key in ('id', 'number', 'repository', 'headRefOid', 'updatedAt', 'lastEditedAt')}
        require(meta['id'] == pull['node_id'] and meta['number'] == number
                and meta['repository']['nameWithOwner'].lower() == repo.lower()
                and meta['headRefOid'] == pull['head']['sha'] and timestamp(meta['updatedAt']) == updated
                and (metadata is None or meta == metadata), 'PR changed while collecting history')
        metadata = meta
        data = pr[connection]
        nodes, count = data['nodes'], data['totalCount']
        require(isinstance(nodes, list) and type(count) is int and 0 <= count <= MAX_NODES
                and (total is None or total == count), 'incomplete GraphQL history')
        total = count
        for node in nodes:
            nid = node['id']
            require(isinstance(nid, str) and nid and nid not in seen_ids, 'missing/duplicate history node')
            seen_ids.add(nid)
            if connection == 'timelineItems':
                require(node['__typename'] in ('PullRequestCommit', 'MergedEvent', 'ClosedEvent'),
                        'manual or unknown timeline activity')
            else:
                for key in ('editedAt', 'createdAt', 'updatedAt'):
                    timestamp(node[key])
                if node['deletedAt'] is not None:
                    timestamp(node['deletedAt'])
                require(isinstance(node['diff'], str), 'unreadable content edit')
        result.append(dict(after=cursor, server_at=server.isoformat(), pr=pr))
        info = data['pageInfo']
        cursor = info['endCursor']
        require((isinstance(cursor, str) and cursor) if nodes else cursor is None, 'malformed end cursor')
        require(type(info['hasNextPage']) is bool, 'missing page continuation')
        if not info['hasNextPage']:
            require(len(seen_ids) == total, 'missing history nodes')
            return result
        require(nodes and isinstance(cursor, str) and cursor and cursor not in seen_cursors,
                'empty or repeated history cursor')
        seen_cursors.add(cursor)
    raise ValueError('PR proof pagination exceeds bound')


def history(repo, number, pull, issue, deadline, post=False):
    timeline = pages(repo, number, pull, issue, 'timelineItems', deadline, post)
    edits = pages(repo, number, pull, issue, 'userContentEdits', deadline, post)
    require(timeline[0]['pr']['lastEditedAt'] == edits[0]['pr']['lastEditedAt'], 'edit metadata changed')
    return dict(captured_at=clock(), timeline_pages=timeline, edit_pages=edits)


def nodes(snapshot, key):
    connection, name = ('timelineItems', 'timeline_pages') if key == 'timeline' else ('userContentEdits', 'edit_pages')
    return [n for page in snapshot[name] for n in page['pr'][connection]['nodes']]


def last_edit(snapshot):
    return snapshot['edit_pages'][0]['pr']['lastEditedAt']


def compare_fields(first, second, keys):
    for key in keys:
        if key == 'body':
            require(body(first) == body(second), 'inconsistent REST body')
        else:
            require(first[key] == second[key], f'inconsistent REST field {key}')


def same_revision(pull, issue, expected, repo, number):
    compare_fields(pull, issue, ISSUE_FIELDS)
    require(pull.get('active_lock_reason') == issue.get('active_lock_reason'), 'lock reason differs')
    if 'merged_at' in issue['pull_request']:
        require(issue['pull_request']['merged_at'] == pull['merged_at'], 'issue/pull merge markers differ')
    issue_url = f'https://api.github.com/repos/{repo}/issues/{number}'
    pull_url = f'https://api.github.com/repos/{repo}/pulls/{number}'
    require(type(issue['id']) is int and issue['id'] > 0 and type(pull['id']) is int and pull['id'] > 0
            and isinstance(pull['node_id'], str) and pull['node_id'] and type(pull['user']['id']) is int
            and pull['user']['id'] > 0 and isinstance(pull['user']['login'], str) and pull['user']['login']
            and pull['issue_url'] == issue['url'] == issue_url and issue['pull_request']['url'] == pull_url
            and SHA.fullmatch(expected['head_sha']) and type(expected['draft']) is bool
            and issue['number'] == number and issue['html_url'] == f'https://github.com/{repo}/pull/{number}'
            and pull['title'] == expected['title'] and body(pull) == expected['body']
            and pull['draft'] is expected['draft'] and pull['head']['sha'] == expected['head_sha']
            and pull['head']['ref'] == expected['head_ref'] and pull['base']['ref'] == expected['base_ref']
            and all(pull[ref]['repo']['full_name'].lower() == repo.lower() for ref in ('head', 'base')),
            'PR representation differs from expected operation')


def validate_mutation(kind, response, expected, pull, merge_sha):
    if kind == 'api_create':
        compare_fields(response, pull, (*ISSUE_FIELDS, 'draft', 'merged_at'))
        require(response['merged'] is False and pull['merged'] is False and pull['state'] == 'open'
                and response['head']['sha'] == expected['head_sha']
                and all(response[ref]['ref'] == pull[ref]['ref'] and
                        response[ref]['repo']['full_name'] == pull[ref]['repo']['full_name'] for ref in ('head', 'base')),
                'create did not return this revision')
    elif kind == 'api_merge':
        require(response.get('merged') is True and response.get('sha') == merge_sha and
                response.get('message') == 'Pull Request successfully merged', 'unproven API merge')
    elif kind == 'cas_push':
        old, new = response['old_base_sha'], response['new_base_sha']
        ref = 'refs/heads/' + expected['base_ref']
        lines = [line for line in response['porcelain'].splitlines() if '\t' in line]
        require(old != new and SHA.fullmatch(old) and new == expected['head_sha'] == merge_sha and
                response['ref'] == ref and len(lines) == 1, 'unproven CAS')
        flag, refs, summary = lines[0].split('\t')
        match = re.fullmatch(r'([0-9a-f]{7,40})\.\.([0-9a-f]{7,40})', summary)
        require(flag == ' ' and refs == new+':'+ref and match and old.startswith(match[1]) and new.startswith(match[2]),
                'push did not perform the exact expected ref update')
    else:
        raise ValueError('unknown mutation')


def validate_receipt(receipt, repo, number):
    proof, pull, issue = receipt['proof'], receipt['pull'], receipt['issue']
    expected, kind = receipt['expected'], proof['operation']['kind']
    same_revision(pull, issue, expected, repo, number)
    same_revision(proof['confirmed_pull'], proof['confirmed_issue'], expected, repo, number)
    for key in ('id', 'active_lock_reason', 'state_reason', 'pull_request'):
        for first, second in ((pull, proof['confirmed_pull']), (issue, proof['confirmed_issue'])):
            require((key in first) == (key in second) and first.get(key) == second.get(key), 'REST metadata changed')
    for ref in ('base', 'head'):
        require(pull[ref].get('sha') == proof['confirmed_pull'][ref].get('sha'), 'ref changed during confirmation')
    compare_fields(pull, proof['confirmed_pull'], PULL_FIELDS)
    compare_fields(issue, proof['confirmed_issue'], ISSUE_FIELDS)
    after, confirmed = proof['after'], proof['confirmed_after']
    for k in ('timeline', 'edits'):
        require(nodes(after, k) == nodes(confirmed, k), 'unstable post-operation history')
    require(last_edit(after) == last_edit(confirmed), 'unstable post-operation edits')
    sha = receipt.get('merge_sha')
    validate_mutation(kind, proof['operation']['response'], expected, pull, sha)
    start, finish = map(timestamp, (receipt['started_at'], receipt['finished_at']))
    require(start <= finish <= timestamp(after['captured_at']) <= timestamp(confirmed['captured_at'])
            and (timestamp(confirmed['captured_at']) - finish).total_seconds() <= 120, 'uncertain operation time')
    updated = timestamp(issue['updated_at'])
    if kind != 'cas_push':
        require(start.replace(microsecond=0) <= updated <= finish, 'revision outside causal mutation interval')
    timeline = nodes(after, 'timeline')
    if receipt['operation'] == 'create':
        require(kind == 'api_create' and proof['before'] is None and not nodes(after, 'edits') and last_edit(after) is None
                and issue['labels'] == [] and issue['assignees'] == [] and issue['milestone'] is None
                and issue['locked'] is False and pull['created_at'] == pull['updated_at']
                and pull['closed_at'] is None and pull['merged_at'] is None, 'manual PR creation activity')
        commits = expected['commit_oids']
        require(isinstance(commits, list) and all(SHA.fullmatch(oid) for oid in commits)
                and len(set(commits)) == len(commits) and expected['head_sha'] in commits
                and all(n['__typename'] == 'PullRequestCommit' for n in timeline)
                and [n['commit']['oid'] for n in timeline] == commits, 'unexpected initial commits')
    else:
        before = proof['before']
        prior = receipt['before_issue']
        require(receipt['operation'] == 'merge' and kind in ('api_merge', 'cas_push') and 0 <= (start-timestamp(before['captured_at'])).total_seconds() <= 120
                and prior['state'] == 'open' and pull['merged'] is True and issue['state'] == 'closed'
                and SHA.fullmatch(sha) and pull['merge_commit_sha'] == sha, 'uncertain merge')
        compare_fields(prior, issue, ('id', 'node_id', 'number', 'url', 'created_at', 'html_url', 'title', 'body',
                                      'labels', 'assignees', 'milestone', 'locked', 'user'))
        require(prior.get('active_lock_reason') == issue.get('active_lock_reason'), 'PR lock reason changed')
        require(not nodes(before, 'edits') and not nodes(after, 'edits')
                and last_edit(before) is None and last_edit(after) is None,
                'PR content edited during operation')
        previous = nodes(before, 'timeline')
        require(all(n['__typename'] == 'PullRequestCommit' and SHA.fullmatch(n['commit']['oid']) for n in previous)
                and timeline[:-2] == previous, 'timeline prefix changed during merge')
        events = timeline[-2:]
        if kind == 'cas_push':
            validate_cas_window(receipt, repo, number, events)
        else:
            require(pull['merged_at'] == pull['closed_at'] == pull['updated_at']
                    and [n['__typename'] for n in events] == ['MergedEvent', 'ClosedEvent']
                    and events[0]['commit']['oid'] == sha
                    and all(timestamp(n['createdAt']) == timestamp(pull['merged_at']) for n in events),
                    'timeline does not match a single synchronous merge and closure')


def validate_cas_window(receipt, repo, number, events):
    proof = receipt['proof']
    require('merged_at' in receipt['issue']['pull_request'], 'missing CAS issue merge marker')
    anchor = proof['operation']['response']['before_push']
    prior = anchor['pull']
    same_revision(prior, receipt['before_issue'], receipt['expected'], repo, number)
    require(prior['state'] == 'open' and prior['merged'] is False and prior['closed_at'] is None
            and prior['merged_at'] is None, 'PR was not open immediately before push')
    lower = timestamp(anchor['server_at'])
    first = proof['after']
    upper = timestamp(first['edit_pages'][-1]['server_at'])
    for snapshot, bound in ((proof['before'], lower), (first, upper)):
        require(all(timestamp(page['server_at']) <= bound for page in snapshot['timeline_pages'] + snapshot['edit_pages']),
                'GitHub clock moved backwards during proof')
    require(0 <= (upper - lower).total_seconds() <= 120
            and timestamp(proof['confirmed_after']['edit_pages'][-1]['server_at']) >= upper,
            'invalid CAS server clock interval')
    observed = timestamp(proof['observation_started_at'])
    require(timestamp(receipt['finished_at']) <= observed <= timestamp(first['captured_at'])
            and (timestamp(proof['confirmed_after']['captured_at']) - observed).total_seconds() <= CAS_OBSERVATION_SECONDS,
            'CAS observation exceeded post-promotion budget')
    require(sorted(n['__typename'] for n in events) == ['ClosedEvent', 'MergedEvent'],
            'CAS must have exactly one merge and one close')
    merged = next(n for n in events if n['__typename'] == 'MergedEvent')
    require(merged['commit']['oid'] == receipt['merge_sha'], 'wrong CAS merge event SHA')
    closed = next(n for n in events if n['__typename'] == 'ClosedEvent')
    merged_event_at = timestamp(merged['createdAt'])
    closed_event_at = timestamp(closed['createdAt'])
    pull = receipt['pull']
    lifecycle_times = (timestamp(pull['merged_at']), timestamp(pull['closed_at']), merged_event_at, closed_event_at)
    updated = timestamp(pull['updated_at'])
    require(all(lower <= value <= upper for value in (*lifecycle_times, updated)),
            'CAS lifecycle outside GitHub clock bounds')
    require(updated == max(lifecycle_times), 'unexplained CAS PR update')
    require(closed_event_at >= merged_event_at, 'CAS close event preceded merge')
