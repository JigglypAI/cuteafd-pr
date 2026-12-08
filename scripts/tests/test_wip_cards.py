"""Lean pure-Python pairing math tests for scripts/bench/wip-cards.py (prompt-matched, symmetric, throttled)."""
import importlib.util
import json
import statistics
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
SPEC = importlib.util.spec_from_file_location('wip_cards', ROOT / 'scripts/bench/wip-cards.py')
cards = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(cards)


def _retry_row(arm, repeat, windows):
    def attempts(selected, value):
        return [
            {
                'attempt': k,
                'aggregate_tok_s': value if k == selected else value * 0.9,
                'prompt_sha256': 'h',
                'window_health': {'dirty': k < selected, 'dirty_reasons': ['cpu_psi>5.0%'] if k < selected else []},
            }
            for k in range(selected + 1)
        ]

    values = [value for _, value in windows]
    if len(windows) == 1:
        selected, value = windows[0]
        point = {
            'c': 1,
            'phase': 'levels',
            'aggregate_tok_s': value,
            'prompt_sha256': 'h',
            'selected_attempt': selected,
            'window_health': {'dirty': False},
            'attempts': attempts(selected, value),
        }
    else:
        point = {
            'c': 1,
            'phase': 'levels',
            'aggregate_tok_s': sorted(values)[len(values) // 2],
            'prompt_sha256': 'h',
            'level_repeats': len(windows),
            'window_health': {'dirty': False},
            'level_summary': {'total_windows': len(windows), 'clean_windows': len(windows)},
            'windows': [
                {
                    'window': i + 1,
                    'aggregate_tok_s': value,
                    'selected_attempt': selected,
                    'window_health': {'dirty': False},
                    'attempts': attempts(selected, value),
                }
                for i, (selected, value) in enumerate(windows)
            ],
        }
    return dict(
        card='c',
        arm=arm,
        repeat=repeat,
        status='pass',
        simulated=False,
        prompt_identity={'sweep C1': 'h'},
        **{'sweep C1': point['aggregate_tok_s']},
        sweep_windows=cards.sweep_window_rows({'points': [point]}),
    )


def _k_window_row(arm, repeat, specs, *, metric_c=8, pass1_specs=None, card='ml4-exl3-min'):
    def make_point(win_specs):
        clean_idx = [i for i, s in enumerate(win_specs) if not s[1]]
        used_idx = clean_idx if clean_idx else list(range(len(win_specs)))
        band_contam = not clean_idx
        med_val = statistics.median(win_specs[i][0] for i in used_idx)
        windows = []
        for i, (val, contam, sel, psha, osha) in enumerate(win_specs):
            dirty_h = {
                'dirty': True,
                'dirty_reasons': ['graph_captures>20'],
                'graph_captures_delta': 436,
                'effective_cpu_psi_pct': 0.05,
            }
            clean_h = {
                'dirty': False,
                'dirty_reasons': [],
                'graph_captures_delta': 0,
                'effective_cpu_psi_pct': 0.04,
            }
            sel_h = dirty_h if contam else clean_h
            attempts = [
                {
                    'attempt': k,
                    'aggregate_tok_s': val if k == sel else val * 0.99,
                    'prompt_sha256': psha,
                    'output_sha256': osha,
                    'window_health': sel_h if k == sel else dirty_h,
                }
                for k in range(sel + 1)
            ]
            windows.append(
                dict(
                    window=i + 1,
                    aggregate_tok_s=val,
                    contaminated=contam,
                    selected_attempt=sel,
                    window_health=sel_h,
                    prompt_sha256=psha,
                    output_sha256=osha,
                    attempts=attempts,
                )
            )
        rep = windows[used_idx[0]]
        return dict(
            c=metric_c,
            phase='levels',
            aggregate_tok_s=med_val,
            prompt_sha256='agg:' + ':'.join(s[3] for s in win_specs),
            output_sha256='agg:' + ':'.join(s[4] for s in win_specs),
            window_health=rep['window_health'],
            contaminated=band_contam,
            selected_attempt=rep['selected_attempt'],
            level_repeats=len(win_specs),
            level_summary=dict(
                total_windows=len(win_specs),
                clean_windows=len(clean_idx),
                dirty_windows=len(win_specs) - len(clean_idx),
                used_windows=used_idx,
                selected_window=used_idx[0],
                total_attempts=sum(len(w['attempts']) for w in windows),
            ),
            windows=windows,
        )

    headline_pt = make_point(specs)
    if pass1_specs is not None:
        sweep = {
            'decode_prompts': 'decode-fixed-v1',
            'passes': [
                {'pass': 1, 'points': [make_point(pass1_specs)], 'prefill': []},
                {'pass': 2, 'points': [headline_pt], 'prefill': []},
            ],
        }
    else:
        sweep = {'decode_prompts': 'decode-fixed-v1', 'points': [headline_pt], 'prefill': []}
    metric = f'sweep C{metric_c}'
    row = dict(
        card=card,
        arm=arm,
        repeat=repeat,
        status='pass',
        simulated=False,
        decode_prompts='decode-fixed-v1',
        prompt_identity={metric: headline_pt['prompt_sha256']},
        output_identity={metric: headline_pt['output_sha256']},
        **{metric: headline_pt['aggregate_tok_s']},
        sweep_windows=cards.sweep_window_rows(sweep),
    )
    cards.record_window_health(row, metric, headline_pt)
    return row


def test_summary_medians_paired_not_ratio_of_medians():
    rows = [
        dict(card='c', arm=arm, repeat=i, status='pass', simulated=False, C1=v, prompt_identity={'C1': 'h'})
        for i, values in enumerate(((10, 20), (100, 110), (20, 40)), 1)
        for arm, v in zip(('base', 'candidate'), values)
    ]
    medians, paired = cards.summary_math(rows, ['base', 'candidate'])
    assert medians[0]['C1'] == 20 and medians[1]['C1'] == 40
    delta = next(p for p in paired if p['metric'] == 'C1')
    assert (delta['median_delta'], delta['median_percent'], delta['pairs']) == (10, 100, 3)
    rows[0]['simulated'] = True
    assert next(p for p in cards.summary_math(rows, ['base', 'candidate'])[1] if p['metric'] == 'C1')['pairs'] == 2


def test_summary_pairs_decode_metrics_only_on_matched_prompts_and_suppresses_unmatched_ratio(tmp_path):
    def row(arm, repeat, c1, identity):
        made = dict(card='c', arm=arm, repeat=repeat, status='pass', simulated=False, C1=c1, **{'8K': 1000.0 + repeat})
        if identity:
            made.update(prompt_identity={'C1': identity}, decode_prompts='decode-fixed-v1')
        return made

    rows = [
        row('base', 1, 100.0, 'h'),
        row('cand', 1, 110.0, 'h'),
        row('base', 2, 100.0, None),
        row('cand', 2, 150.0, 'h'),
        row('base', 3, 100.0, None),
        row('cand', 3, 120.0, None),
    ]
    _medians, paired = cards.summary_math(rows, ['base', 'cand'], ('C1', '8K'))
    c1 = next(p for p in paired if p['metric'] == 'C1')
    assert c1['pairs'] == 1 and c1['unmatched_prompt_repeats'] == [2] and c1['unverifiable_prompt_repeats'] == [3]
    assert c1['median_percent'] == pytest.approx(10.0)
    other = next(p for p in paired if p['metric'] == '8K')
    assert other['pairs'] == 3 and 'unmatched_prompt_repeats' not in other

    # Changed prompt set is unmatched too, never a speed change.
    rows[1]['prompt_identity'] = {'C1': 'h2'}
    c1_diff = next(p for p in cards.summary_math(rows, ['base', 'cand'], ('C1',))[1])
    assert c1_diff['pairs'] == 0 and c1_diff['unmatched_prompt_repeats'] == [1, 2]

    # Table suppresses Ratio for unmatched decode prompts even when medians differ.
    unmatched_rows = [
        dict(card='c', arm='base', repeat=1, status='pass', simulated=False, C1=100.0, **{'8K': 1000.0}),
        dict(card='c', arm='cand', repeat=1, status='pass', simulated=False, C1=150.0, **{'8K': 1100.0},
             prompt_identity={'C1': 'h'}, decode_prompts='decode-fixed-v1'),
    ]
    cards.write_summary(tmp_path, unmatched_rows, {'base': {}, 'cand': {}})
    text = (tmp_path / 'summary.md').read_text()
    assert '| c | C1 | 100 | 150 | unmatched |  | 0 |' in text and '| 1.5 |' not in text
    assert '| c | 8K | 1000 | 1100 | 1.1 | 10 | 1 |' in text


def test_symmetric_attempt_and_clean_window_subset_pairing(tmp_path):
    # Dirty-window retries pair only on matching attempt indices.
    retry_rows = [
        _retry_row('base', 1, [(0, 100.0)]),
        _retry_row('cand', 1, [(0, 99.0)]),
        _retry_row('base', 2, [(1, 104.0)]),
        _retry_row('cand', 2, [(0, 99.0)]),
        _retry_row('base', 3, [(1, 103.0)]),
        _retry_row('cand', 3, [(1, 102.0)]),
    ]
    c1 = next(p for p in cards.summary_math(retry_rows, ['base', 'cand'], ('sweep C1',))[1])
    assert c1['pairs'] == 2 and c1['asymmetric_retry_repeats'] == [2]
    assert c1['median_delta'] == pytest.approx(-1.0)

    base_w = _retry_row('base', 1, [(0, 100.0), (1, 130.0), (0, 102.0)])
    cand_w = _retry_row('cand', 1, [(0, 90.0), (0, 80.0), (0, 94.0)])
    a, b, win_info = cards.matched_attempt_pair(base_w, cand_w, 'sweep C1')
    assert (a, b) == (101.0, 92.0)
    assert [w['matched'] for w in win_info] == [True, False, True]

    # Asymmetric clean-window subsets intersect identical clean prompts and fail closed when disjoint.
    off = _k_window_row('off', 1, [(103.69, True, 0, 'p1', 'o1'), (108.03, True, 0, 'p2', 'o2'), (116.72, False, 0, 'p3', 'o3')])
    on = _k_window_row('on', 1, [(103.50, False, 0, 'p1', 'o1'), (107.84, False, 0, 'p2', 'o2'), (116.70, False, 0, 'p3', 'o3')])
    assert cards.matched_attempt_pair(off, on, 'sweep C8')[:2] == (pytest.approx(116.72), pytest.approx(116.70))
    cards.write_summary(tmp_path / 'subset', [off, on], {'off': {}, 'on': {}})
    c8 = next(p for p in json.loads((tmp_path / 'subset' / 'summary.json').read_text())['paired_deltas'] if p['metric'] == 'sweep C8')
    assert c8['pairs'] == 1 and c8['matched_ratio'] == pytest.approx(116.70 / 116.72)
    assert c8['clean_window_subsets']['1']['clean_intersection'] == [3]

    off_disjoint = _k_window_row('off', 1, [(100.0, False, 0, 'p1', 'o1'), (110.0, True, 0, 'p2', 'o2'), (120.0, True, 0, 'p3', 'o3')])
    on_disjoint = _k_window_row('on', 1, [(100.0, True, 0, 'p1', 'o1'), (110.0, False, 0, 'p2', 'o2'), (120.0, True, 0, 'p3', 'o3')])
    assert cards.matched_attempt_pair(off_disjoint, on_disjoint, 'sweep C8') == (None, None, [])
    c8_empty = next(p for p in cards.summary_math([off_disjoint, on_disjoint], ['off', 'on'], ('sweep C8',))[1])
    assert c8_empty['pairs'] == 0 and c8_empty['matched_ratio'] is None and c8_empty['empty_clean_window_repeats'] == [1]


def test_throttled_cells_excluded_from_medians_pairs_and_matched_ratio(tmp_path):
    capped = {
        'verdict': 'throttled',
        'throttle_s': 1.4,
        'fraction': 1.0,
        'reasons': ['sw_power_cap'],
        'sm_clock_mean_mhz': 1807.0,
        'power_limit_mean_w': 400.0,
    }

    def row(arm, repeat, c1, sweep, throttle=None):
        made = dict(card='c', arm=arm, repeat=repeat, status='pass', simulated=False, C1=c1, **{'sweep C1': sweep},
                    prompt_identity={'C1': 'h', 'sweep C1': 's'})
        if throttle:
            made['throttle'] = throttle
        return made

    rows = [
        row('a', 1, 200.0, 207.8),
        row('b', 1, 202.0, 204.6),
        row('a', 2, 240.0, 155.4, {'sweep C1': capped}),
        row('b', 2, 238.0, 198.0),
        row('a', 3, 220.0, 200.0),
        row('b', 3, 222.0, 202.0, {'C1': {'verdict': 'clean'}}),
    ]
    medians, paired = cards.summary_math(rows, ['a', 'b'], ('C1', 'sweep C1'))
    a = next(m for m in medians if m['arm'] == 'a')
    assert a['sweep C1'] == pytest.approx(203.9) and a['throttled'] == {'sweep C1': 1}
    sweep = next(p for p in paired if p['metric'] == 'sweep C1')
    assert sweep['pairs'] == 2 and sweep['throttle_excluded_repeats'] == [2]
    cards.write_summary(tmp_path / 'throttled', rows, {'a': {}, 'b': {}})
    text = (tmp_path / 'throttled' / 'summary.md').read_text()
    assert '| c | sweep C1 | 203.9 | 202 | 0.9971 |' in text and '| 2 (+1 throttle-excluded) |' in text

    # Failed/simulated rows carrying throttle records never affect Ratio; passing throttled cells do.
    r_rows = [
        dict(card='c', arm=arm, repeat=r, status='pass', simulated=False, C1=v, prompt_identity={'C1': 'h'})
        for arm, r, v in [('base', 1, 100.0), ('cand', 1, 90.0), ('base', 2, 200.0), ('cand', 2, 180.0)]
    ]
    r_rows.append(dict(card='c', arm='base', repeat=3, status='failed', simulated=False, C1=150.0,
                       prompt_identity={'C1': 'h'}, throttle={'C1': capped}))
    r_rows.append(dict(card='c', arm='cand', repeat=4, status='pass', simulated=True, C1=150.0,
                       prompt_identity={'C1': 'h'}, throttle={'C1': capped}))
    c1_clean = next(p for p in cards.summary_math(r_rows, ['base', 'cand'], ('C1',))[1])
    assert 'matched_ratio' not in c1_clean and 'throttle_excluded_repeats' not in c1_clean

    r_rows[2]['throttle'] = {'C1': capped}
    c1_cap = next(p for p in cards.summary_math(r_rows, ['base', 'cand'], ('C1',))[1])
    assert c1_cap['matched_ratio'] == pytest.approx(0.9) and c1_cap['pairs'] == 1
    r_rows[1]['throttle'] = {'C1': {'verdict': 'unknown'}}
    c1_none = next(p for p in cards.summary_math(r_rows, ['base', 'cand'], ('C1',))[1])
    assert c1_none['matched_ratio'] is None and c1_none['pairs'] == 0


@pytest.mark.parametrize('label', ['', ' (pre-PeerSwarm marker)'])
def test_inline_check_error_names_foreign_owner_from_traceback(label):
    import subprocess
    stderr = (
        'Traceback (most recent call last):\n'
        '  File "<string>", line 9, in <module>\n'
        f"    assert got==owner, 'foreign WIP owner{label} task='+str(got.get('task') if isinstance(got,dict) else got)\n"
        '           ^^^^^^^^^^\n'
        f'AssertionError: foreign WIP owner{label} task=other-task\n')
    error = subprocess.CalledProcessError(1, 'python3', stderr=stderr)
    message = str(cards.inline_check_error(error, 'raptor', 'owner', 'x'))
    assert 'owned by task other-task;' in message
