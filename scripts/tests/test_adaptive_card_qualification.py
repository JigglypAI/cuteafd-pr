"""CPU-only adaptive A/B decisions over measured-card schema fixtures."""
from copy import deepcopy
import importlib.util
import json
from pathlib import Path
import sys

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'scripts/lib'))
import card_qualification as qual

SPEC = importlib.util.spec_from_file_location('adaptive_wip_cards', ROOT / 'scripts/bench/wip-cards.py')
runner = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(runner)

POLICY = dict(cards=['card'], levels=[1, 8], baseline='dev', candidate='cand', bar=.98, margin=.03, psi_max=5)


def window(value, index, prompt):
    return dict(window=index, aggregate_tok_s=value, errors=0, contaminated=False,
                window_health=dict(dirty=False, window_wall_s=2.1, effective_cpu_psi_pct=1.5, graph_captures_delta=0),
                graph=dict(available=True, devices=[dict(totals=dict(evictions=0))]),
                throttle=dict(verdict='clean', covered_s=2.0, reason_covered_s=2.0, throttle_s=0.0),
                thermal=dict(from_s=0, to_s=2, gpus=[
                    dict(index=0, interval=dict(power_limit_mean_w=425)),
                    dict(index=1, interval=dict(power_limit_mean_w=425))]),
                selected_attempt=0, prompt_sha256=prompt, output_sha256=prompt + '-out')


def point(level, value, p):
    return dict(c=level, phase='levels', level_repeats=2,
                windows=[window(value, i, f'p{p}-C{level}-{i}') for i in (1, 2)])


def pair(p, ratios=(1.05, 1.08), card='card', bases=(100, 500)):
    rows = [dict(card=card, arm=arm, repeat=p, status='pass', exit_code=0, simulated=False,
                 ab_verdict='eligible', launcher={'commit': 'base'}, artifacts={'raptor': {'slot': arm}}, nonce_seed=f'{card}-{p}', prompt_token_hashes=[f'{card}-{p}-hash'],
                 sweep=[point(c, v * (r if arm == 'cand' else 1), p)
                        for c, r, v in zip(POLICY['levels'], ratios, bases)])
            for arm in ('dev', 'cand')]
    # A/B, B/A, A/B, always pairing by role, not position.
    return rows if p % 2 else rows[::-1]


def decide(rows, n, **overrides):
    return qual.evaluate(rows, completed_pairs=n, **{**POLICY, **overrides})


def test_one_clean_pair_passes_only_every_level():
    result = decide(pair(1), 1)
    assert result['decision'] == 'pass' and result['early_pass']
    assert [r['n'] for r in result['levels']] == [1, 1]
    assert [r['median'] for r in result['levels']] == [1.05, 1.08]
    assert decide(pair(1, (1.05, 1.009)), 1)['decision'] == 'continue'
    assert decide(pair(1, (1.01, 1.01)), 1)['decision'] == 'pass'
    assert decide(pair(1), 1, margin=.10)['decision'] == 'continue'
    assert decide(pair(1, (.98, .98)), 1, margin=0)['decision'] == 'pass'


def test_all_cards_must_be_clean_and_clear():
    rows = pair(1) + pair(1, (1.05, .99), card='other')
    assert decide(rows, 1, cards=['card', 'other'])['decision'] == 'continue'


def test_three_pairs_required_and_median_is_paired_not_ratio_of_arm_medians():
    # Per-arm median ratio = 0.6, paired median = 1.01; the latter decides.
    rows = pair(1, (.6, 1.05), bases=(100, 500))
    rows += pair(2, (1.01, 1.01), bases=(20, 900))
    assert decide(rows, 2)['decision'] == 'continue'
    rows += pair(3, (1.02, .99), bases=(1000, 80))
    result = decide(rows, 3)
    assert result['decision'] == 'pass' and not result['early_pass']
    assert [r['n'] for r in result['levels']] == [3, 3]
    assert result['levels'][0]['median'] == pytest.approx(1.01)
    assert decide(pair(1, (.97, .97)) + pair(2, (.97, .97)) + pair(3, (2., 2.)), 3)['decision'] == 'fail'


@pytest.mark.parametrize('change', [
    lambda w: w['window_health'].update(dirty=True),
    lambda w: w['window_health'].pop('effective_cpu_psi_pct'),
    lambda w: w['window_health'].update(effective_cpu_psi_pct=5.1),
    lambda w: w['throttle'].update(verdict='throttled'),
    lambda w: w['throttle'].update(verdict='unknown'),
    lambda w: w.pop('throttle'),
    lambda w: w['thermal']['gpus'][1]['interval'].update(power_limit_mean_w=300),
    lambda w: w.pop('thermal'),
    lambda w: w['graph']['devices'][0]['totals'].update(evictions=1),
    lambda w: w['graph']['devices'][0]['totals'].pop('evictions'),
    lambda w: w.update(output_sha256='different'),
    lambda w: w.pop('output_sha256'),
    lambda w: w.update(prompt_sha256='different'),
    lambda w: w.pop('prompt_sha256'),
    lambda w: w.update(selected_attempt=1),
    lambda w: w['window_health'].update(graph_captures_delta=1),
    lambda w: w['throttle'].update(throttle_s=.01),
    lambda w: w.update(aggregate_tok_s=float('nan')),
])
def test_no_early_exit_for_dirty_or_missing_window_evidence(change):
    rows = pair(1)
    change(rows[1]['sweep'][1]['windows'][0])
    assert decide(rows, 1)['decision'] == 'continue'


def test_three_pairs_can_use_common_clean_window_subset_without_dropping_pair():
    rows = pair(1, (.99, .99))
    w = rows[1]['sweep'][1]['windows'][0]
    w['window_health']['dirty'] = True
    w['aggregate_tok_s'] *= 10
    rows += pair(2, (1, 1)) + pair(3, (.98, .98))
    result = decide(rows, 3)
    assert result['decision'] == 'pass'
    level = result['levels'][1]
    assert level['n'] == 3 and level['evidence'][0]['counted_windows'] == 1
    assert level['evidence'][0]['ratio'] == .99


@pytest.mark.parametrize('break_pair', [
    lambda rows: rows[1].update(status='failed'),
    lambda rows: rows[1].update(exit_code=81),
    lambda rows: rows[1].update(ab_verdict='rerun'),
    lambda rows: rows[1].update(simulated=True),
    lambda rows: rows[1].update(prompt_token_hashes=['other']),
    lambda rows: rows[1].update(nonce_seed='other'),
    lambda rows: rows[1].update(matched_pair={'status':'unverifiable'}),
    lambda rows: rows[1]['sweep'].pop(),
    lambda rows: rows[1]['sweep'].append(deepcopy(rows[1]['sweep'][0])),
    lambda rows: rows[1]['sweep'][0]['windows'].pop(),
    lambda rows: rows[1]['sweep'][0]['windows'][0].update(output_sha256='mismatch'),
    lambda rows: rows[1]['sweep'][0]['windows'][0]['graph']['devices'][0]['totals'].update(evictions=1),
    lambda rows: rows.pop(),
])
def test_bad_pair_cannot_be_hidden_by_two_later_fast_pairs(break_pair):
    rows = pair(1)
    break_pair(rows)
    assert decide(rows, 1)['decision'] == 'continue'
    result = decide(rows + pair(2, (3, 3)) + pair(3, (4, 4)), 3)
    assert result['decision'] == 'fail'
    assert any(r['n'] < 3 for r in result['levels'])


def test_changed_sealed_identity_cannot_complete_three_pairs():
    rows = pair(1) + pair(2) + pair(3)
    rows[-1]['artifacts']['raptor']['slot'] = 'new-slot'
    assert decide(rows, 3)['decision'] == 'fail'
    rows = pair(1)
    rows[0].pop('launcher')
    assert decide(rows, 1)['decision'] == 'continue'


def test_reusing_pair_seed_is_not_independent_evidence():
    rows = pair(1) + pair(2) + pair(3)
    for row in rows[-2:]:
        row['nonce_seed'] = rows[0]['nonce_seed']
    assert decide(rows, 3)['decision'] == 'fail'


@pytest.mark.parametrize(('bar', 'margin', 'psi'), [
    (0, .03, 5), (float('nan'), .03, 5), (.98, -.001, 5), (.98, float('inf'), 5), (.98, .03, None),
])
def test_invalid_policy(bar, margin, psi):
    with pytest.raises(ValueError):
        decide(pair(1), 1, bar=bar, margin=margin, psi_max=psi)


def test_no_duplicate_row_in_expected_plan():
    rows = pair(1)
    with pytest.raises(ValueError, match='duplicate'):
        decide(rows + [rows[0]], 1)


def test_split_chain_numbering_and_alternating_order(tmp_path):
    paths = []
    for p in (1, 2, 3):
        path = tmp_path / f'p{p}.json'
        path.write_text(json.dumps({'rows': [dict(r, repeat=1) for r in pair(p)]}))
        paths.append(path)
    rows = qual.read_pair_summaries(paths, ['card'], 'dev', 'cand')
    assert [r['repeat'] for r in rows] == [1, 1, 2, 2, 3, 3]
    assert decide(rows, 3)['decision'] == 'pass'
    with pytest.raises(ValueError, match='order'):
        qual.read_pair_summaries([paths[0], paths[2]], ['card'], 'dev', 'cand')
    # Repeating summary 1 as pair 3 matches order but not independent seeds.
    rows = qual.read_pair_summaries([paths[0], paths[1], paths[0]], ['card'], 'dev', 'cand')
    assert decide(rows, 3)['decision'] == 'fail'


@pytest.mark.parametrize(('ratios', 'expected_pairs'), [((1.04, 1.1), 1), ((1.04, .99), 3)])
def test_runner_stops_only_after_complete_round_and_never_starts_later_jobs(tmp_path, ratios, expected_pairs):
    arms = {'dev': {'repo': 'base'}, 'cand': {'repo': 'candidate'}}
    plan = list(runner.schedule([{'name': 'card'}], arms, 3, True))
    assert [arm for _, arm, _, _ in plan] == ['dev', 'cand', 'cand', 'dev', 'dev', 'cand']
    started = []
    rows = []
    def outcomes():
        for _, arm, _, p in plan:
            started.append((p, arm))
            yield next(r for r in pair(p, ratios) if r['arm'] == arm)
    assert runner.record_outcomes(tmp_path, rows, arms, outcomes(), POLICY) == 0
    assert started == [(p, arm) for _, arm, _, p in plan[:2 * expected_pairs]]
    final = json.loads((tmp_path / 'qualification.json').read_text())
    assert final['completed_pairs'] == expected_pairs
    assert all(level['n'] == expected_pairs for level in final['levels'])


@pytest.mark.parametrize('args', [
    ['--adaptive-bar', '.98', '--repeats', '3'],
    ['--adaptive-margin', '.03'],
    ['--adaptive-bar', '.98', '--interleave', '--arm', 'dev=dev:s', '--arm', 'cand=cand:s', '--levels', '1,8'],
    ['--adaptive-bar', '.98', '--interleave', '--matched-prompts', '--arm', 'dev=dev:s', '--arm', 'cand=cand:s',
     '--levels', '1,8', '--nonce-seed', 'fixed'],
])
def test_cli_requires_unambiguous_matched_adaptive_mode(monkeypatch, args):
    monkeypatch.setattr(sys, 'argv', ['wip-cards', *args])
    with pytest.raises(SystemExit) as failure:
        runner.main()
    assert failure.value.code == 2


def test_runner_withholds_all_comparisons_after_dirty_level(tmp_path, capsys):
    rows = pair(1) + pair(2) + pair(3)
    rows[1]['sweep'][0]['contaminated'] = True
    assert runner.record_outcomes(tmp_path, [], {'dev': {}, 'cand': {}}, iter(rows), POLICY) == 1
    assert 'median=' not in capsys.readouterr().out
    verdict = json.loads((tmp_path / 'qualification.json').read_text())
    assert [(level['n'], level['median']) for level in verdict['levels']] == [(2, None), (3, None)]
    summary = json.loads((tmp_path / 'summary.json').read_text())
    assert not summary['medians'] and not summary['paired_deltas']
    assert 'Adaptive comparisons withheld' in (tmp_path / 'summary.md').read_text()


def test_complete_below_bar_preserves_medians_and_continue_withholds(tmp_path):
    rows = pair(1, (.91, .91)) + pair(2, (.92, .92)) + pair(3, (.93, .93))
    for row in rows:
        first = row['sweep'][0]['windows'][0]
        row['sweep C1'] = first['aggregate_tok_s']
        row['prompt_identity'] = {'sweep C1': first['prompt_sha256']}
    arms = {'dev': {}, 'cand': {}}
    for count in (4, 5):
        result = runner.write_summary(tmp_path, rows[:count], arms, qualification=POLICY)
        if count == 4:
            assert result['decision'] == 'continue'
            assert all(level['median'] is None for level in result['levels'])
        else:
            assert result is None
        summary = json.loads((tmp_path / 'summary.json').read_text())
        assert not summary['medians'] and not summary['paired_deltas']
        assert 'Adaptive comparisons withheld' in (tmp_path / 'summary.md').read_text()

    result = runner.write_summary(tmp_path, rows, arms, qualification=POLICY)
    assert result['decision'] == 'fail'
    assert all(level['median'] == pytest.approx(.92) for level in result['levels'])
    summary = json.loads((tmp_path / 'summary.json').read_text())
    assert [m['sweep C1'] for m in summary['medians']] == [100, 92]
    delta, = summary['paired_deltas']
    assert delta['pairs'] == 3 and delta['median_percent'] == pytest.approx(-8)
    markdown = (tmp_path / 'summary.md').read_text()
    assert 'Adaptive comparisons withheld' not in markdown and '| card | sweep C1 |' in markdown


def test_selected_attempt_cannot_borrow_discarded_timing():
    rows = pair(1)
    for row in rows:
        w = row['sweep'][0]['windows'][0]
        w['selected_attempt'] = 1
        w['attempts'] = [dict(w, attempt=0, window_health={'dirty': True}), dict(w, attempt=1)]
    result = decide(rows + pair(2) + pair(3), 3)
    assert result['decision'] == 'pass'
    w['window_health'] = w['attempts'][0]['window_health']
    result = decide(rows + pair(2) + pair(3), 3)
    assert result['decision'] == 'fail'
    assert 'inconsistent selected attempt' in result['levels'][0]['evidence'][0]['reason']


def test_warm_pass_cannot_replace_final_attempt():
    rows = pair(1) + pair(2) + pair(3)
    row = rows[0]
    warm = deepcopy(row['sweep'])
    warm[0]['windows'][0]['aggregate_tok_s'] *= 2
    row['passes'] = runner.pass_snapshots({'passes': [{'points': warm}, {'points': row['sweep']}]}, [])
    row['headline_pass'] = 2
    assert decide(rows, 3)['decision'] == 'pass'
    row['sweep'] = warm
    result = decide(rows, 3)
    assert result['decision'] == 'fail'
    assert all(level['median'] is None for level in result['levels'])


def test_each_attempt_keeps_its_own_time_and_selection():
    p = pair(1)[0]['sweep'][0]
    w = p['windows'][0]
    w['selected_attempt'] = 1
    w['attempts'] = [dict(w, attempt=i, window_health=dict(dirty=i == 0, window_wall_s=duration))
                     for i, duration in enumerate((1.5, 2.5))]
    band, = runner.sweep_window_rows({'points': [p]})
    attempts = band['windows'][0]['attempts']
    assert [(a['selected'], a['window_wall_s']) for a in attempts] == [(False, 1.5), (True, 2.5)]


def test_single_window_decode_and_prefill_keep_attempt_telemetry():
    attempts = []
    for i in (0, 1):
        port = dict(host='coordinator', device='mlx5_0', port=1, sampled_start_s=i, sampled_end_s=i + .9,
                    engine_sent_bytes=12, state='DOWN' if i == 0 else 'ACTIVE')
        attempts.append(dict(attempt=i, aggregate_tok_s=100 + i, tok_s=500 + i,
                             thermal=dict(from_s=i + .1, to_s=i + .8),
                             fabric=dict(timed=True, name='wave', ports=[port])))
    point = dict(selected_attempt=1, attempts=attempts)
    decode, prefill = runner.sweep_window_rows(dict(points=[dict(point, c=1)], prefill=[dict(point, length=8192)]))
    for band, base in ((decode, 100), (prefill, 500)):
        assert [(a['selected'], a['value']) for a in band['attempts']] == [(False, base), (True, base + 1)]
        for i, a in enumerate(band['attempts']):
            assert a['thermal_bounds'] == attempts[i]['thermal']
            assert a['fabric_samples'] == [dict(host='coordinator', device='mlx5_0', port=1,
                                                sampled_start_s=i, sampled_end_s=i + .9)]
            assert a['fabric_rerun_reasons'] == (['wave: port down while used: coordinator mlx5_0/1'] if i == 0 else [])


@pytest.mark.parametrize('fields', [{}, dict(attempt=None, fabric=dict(timed=True, ports=None))])
def test_missing_attempt_identity_is_neither_selected_nor_discarded(fields):
    w = window(100, 1, 'prompt')
    w['attempts'] = [dict(w, **fields)]
    band, = runner.sweep_window_rows(dict(points=[dict(w, c=1)]))
    attempt, = band['attempts']
    assert attempt['selected'] is None and attempt['fabric_samples'] == []
    assert not qual.selected_attempt_matches(w)


@pytest.mark.parametrize('change', [
    lambda w: w['window_health'].pop('window_wall_s'),
    lambda w: w['window_health'].update(window_wall_s=None),
    lambda w: w['window_health'].update(window_wall_s=False),
    lambda w: w['window_health'].update(window_wall_s=0),
    lambda w: w['window_health'].update(window_wall_s=-1),
    lambda w: w['window_health'].update(window_wall_s=float('inf')),
    lambda w: w['thermal'].pop('from_s'),
    lambda w: w['thermal'].update(from_s=None),
    lambda w: w['thermal'].update(from_s=2),
    lambda w: w['thermal'].update(from_s=3),
    lambda w: w['thermal'].update(to_s=None),
    lambda w: w['thermal'].update(to_s=float('nan')),
])
def test_invalid_selected_timing_cannot_pass_even_when_history_agrees(change):
    rows = pair(1)
    w = rows[1]['sweep'][0]['windows'][0]
    change(w)
    w['attempts'] = [dict(w, attempt=0)]
    assert qual.selected_attempt_matches(w)
    assert decide(rows, 1)['decision'] == 'continue'
    verdict = decide(rows + pair(2) + pair(3), 3)
    assert verdict['decision'] == 'fail'
    assert [(level['n'], level['median']) for level in verdict['levels']] == [(2, None), (3, None)]
    assert 'wall duration or thermal interval' in verdict['levels'][0]['evidence'][0]['reason']


def test_missing_single_window_duration_withholds_adaptive_report(tmp_path, capsys):
    rows = pair(1) + pair(2) + pair(3)
    for row in rows:
        point = row['sweep'][0]
        w = point['windows'][0]
        row['sweep'][0] = dict(w, c=1)
        row['sweep C1'] = w['aggregate_tok_s']
        row['prompt_identity'] = {'sweep C1': w['prompt_sha256']}
    rows[0]['sweep'][0]['window_health'].pop('window_wall_s')
    assert runner.record_outcomes(tmp_path, [], {'dev': {}, 'cand': {}}, iter(rows), POLICY) == 1
    assert 'median=' not in capsys.readouterr().out
    summary = json.loads((tmp_path / 'summary.json').read_text())
    assert len(summary['rows']) == 6 and not summary['medians'] and not summary['paired_deltas']
    assert 'Adaptive comparisons withheld' in (tmp_path / 'summary.md').read_text()
