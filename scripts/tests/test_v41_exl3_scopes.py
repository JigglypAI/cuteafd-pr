"""CPU-only scope, release-scope, and placement-catalog tests for DeepSeek V4.1 EXL3 (#887)."""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path
import sys

import pytest

ROOT = Path(__file__).resolve().parents[2]


def _load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _make_v41_exl3_snapshot(root: Path, *, codebook: str = 'mul1') -> Path:
    root.mkdir(parents=True, exist_ok=True)
    (root / 'config.json').write_text(json.dumps({
        'model_type': 'deepseek_v41',
        'architectures': ['DeepSeekV41ForConditionalGeneration'],
        'quantization_config': {'quant_method': 'exl3', 'codebook': codebook},
    }))
    weight_map = {}
    for prefix in ('layers.0.ffn.experts.0.w1', 'mtp.0.ffn.experts.0.w1'):
        for suffix in ('trellis', 'suh', 'svh', codebook):
            weight_map[f'{prefix}.{suffix}'] = 'model-00001-of-00001.safetensors'
    (root / 'model.safetensors.index.json').write_text(json.dumps({'weight_map': weight_map}))
    return root


def test_wip_aot_scopes_mia_v41_exl3_min_max_and_official_unchanged(tmp_path, monkeypatch):
    wip = _load('v41_exl3_wip_scopes', ROOT / 'scripts/lib/wip_aot_scopes.py')
    assert 'Mia-AiLab/DeepSeek-V4.1-Flash-1214-EXL3-v3-2.9bpw' in wip.V41_RELEASES
    assert 'Mia-AiLab/DeepSeek-V4.1-Flash-1214-EXL3-2xRTX-PRO-6000' in wip.V41_RELEASES

    # Synthetic HF cache with Mia MIN (v3-2.9bpw) and MAX (2xRTX-PRO-6000) snapshots.
    hf_home = tmp_path / 'hf'
    for model, rev in (
        ('Mia-AiLab/DeepSeek-V4.1-Flash-1214-EXL3-v3-2.9bpw', 'deadcf390b3057d7d4b359ba26dc42fb9a071635'),
        ('Mia-AiLab/DeepSeek-V4.1-Flash-1214-EXL3-2xRTX-PRO-6000', '49a6c3634382ef9d707419d9491aefce83f7256e'),
    ):
        repo = hf_home / 'hub' / ('models--' + model.replace('/', '--'))
        (repo / 'refs').mkdir(parents=True)
        (repo / 'refs/main').write_text(rev + '\n')
        _make_v41_exl3_snapshot(repo / 'snapshots' / rev, codebook='mul1')
    monkeypatch.setenv('HF_HOME', str(hf_home))
    monkeypatch.setenv('HF_HUB_OFFLINE', '1')
    monkeypatch.delenv('CUTEAFD_NAMESPACE_ROOT', raising=False)

    # Mia MIN (1 RTX + 2 Sparks): coordinator gets v41 + v41_dspark, Spark gets v41 only at TP2.
    fam_min, scopes_min = wip.config_scopes({
        'MODEL_ID': 'Mia-AiLab/DeepSeek-V4.1-Flash-1214-EXL3-v3-2.9bpw',
        'RTX_GPUS': '1',
        'SPARK_COUNT': '2',
    })
    assert fam_min == 'deepseek_v41'
    assert scopes_min['CUTEAFD_WIP_V41_AOT'] == 'ON'
    assert scopes_min['CUTEAFD_WIP_COORDINATOR_EXPERT_FAMILIES'] == 'v41:exl3-k2p53-mul1;v41_dspark:exl3-k34-mul1'
    assert scopes_min['CUTEAFD_WIP_EXPERT_FAMILIES'] == 'v41:exl3-k2p53-mul1'
    assert scopes_min['CUTEAFD_WIP_GENERIC_SPARK_COUNTS'] == 'v41:exl3=2'
    assert scopes_min['CUTEAFD_WIP_SPARK_TP_ROLES'] == ''

    # Mia MAX (2 RTX + 0 Sparks): coordinator gets v41 + v41_dspark, Spark gets nothing.
    fam_max, scopes_max = wip.config_scopes({
        'MODEL_ID': 'Mia-AiLab/DeepSeek-V4.1-Flash-1214-EXL3-2xRTX-PRO-6000',
        'RTX_GPUS': '2',
        'SPARK_COUNT': '0',
    })
    assert fam_max == 'deepseek_v41'
    assert scopes_max['CUTEAFD_WIP_COORDINATOR_EXPERT_FAMILIES'] == 'v41:exl3-k2p53-mul1;v41_dspark:exl3-k34-mul1'
    assert scopes_max['CUTEAFD_WIP_EXPERT_FAMILIES'] == ''
    assert scopes_max['CUTEAFD_WIP_GENERIC_SPARK_COUNTS'] == ''

    # Local directory with neutral name still detects EXL3 from config.json.
    local_dir = _make_v41_exl3_snapshot(tmp_path / 'deepseek-v4.1-flash', codebook='mul1')
    _, scopes_local = wip.config_scopes({'MODEL_ID': str(local_dir), 'RTX_GPUS': '1', 'SPARK_COUNT': '2'})
    assert scopes_local['CUTEAFD_WIP_COORDINATOR_EXPERT_FAMILIES'] == 'v41:exl3-k2p53-mul1;v41_dspark:exl3-k34-mul1'

    # Non-MUL1 routed codebook fails closed; Spark counts outside 2..8 (matching spark-package-ranges.json) fail closed.
    mcg_dir = _make_v41_exl3_snapshot(tmp_path / 'v41-mcg', codebook='mcg')
    with pytest.raises(ValueError, match='ship MUL1 only'):
        wip.config_scopes({'MODEL_ID': str(mcg_dir), 'RTX_GPUS': '1', 'SPARK_COUNT': '0'})
    for bad_sparks in ('1', '9'):
        with pytest.raises(ValueError, match='need 2\\.\\.8 Sparks'):
            wip.config_scopes({
                'MODEL_ID': 'Mia-AiLab/DeepSeek-V4.1-Flash-1214-EXL3-v3-2.9bpw',
                'RTX_GPUS': '1',
                'SPARK_COUNT': bad_sparks,
            })

    # Official DeepSeek V4.1 stays on native MXFP4 with zero EXL3 scopes and zero Hub calls.
    fam_off, scopes_off = wip.config_scopes({
        'MODEL_ID': 'deepseek-ai/DeepSeek-V4.1-Flash-1214',
        'RTX_GPUS': '1',
        'SPARK_COUNT': '2',
    })
    assert fam_off == 'deepseek_v41'
    assert scopes_off['CUTEAFD_WIP_COORDINATOR_EXPERT_FAMILIES'] == ''
    assert scopes_off['CUTEAFD_WIP_EXPERT_FAMILIES'] == ''
    assert scopes_off['CUTEAFD_WIP_GENERIC_SPARK_COUNTS'] == ''
    assert scopes_off['CUTEAFD_WIP_SPARK_TP_ROLES'] == 'tp2'


def test_release_scope_derive_and_requirements_for_v41_exl3(tmp_path, monkeypatch):
    rel = _load('v41_exl3_release_scope', ROOT / 'scripts/build/release-scope.py')
    snap_min = _make_v41_exl3_snapshot(tmp_path / 'mia-min', codebook='mul1')
    snap_max = _make_v41_exl3_snapshot(tmp_path / 'mia-max', codebook='mul1')
    matrix = tmp_path / 'matrix.json'
    matrix.write_text(json.dumps({
        'entries': [
            {
                'name': 'mia-v41-min',
                'family': 'deepseek_v41',
                'config': 'cuteafd.config',
                'set': {'MODEL_ID': str(snap_min), 'RTX_GPUS': 1, 'SPARK_COUNT': 2},
            },
            {
                'name': 'mia-v41-max',
                'family': 'deepseek_v41',
                'config': 'cuteafd.config',
                'set': {'MODEL_ID': str(snap_max), 'RTX_GPUS': 2, 'SPARK_COUNT': 0},
            },
        ],
    }))

    derived, _ = rel.derive(ROOT, matrix, scope='all', environ={})
    experts = set(filter(None, derived['CUTEAFD_RELEASE_EXPERT_FAMILIES'].split(';')))
    counts = set(filter(None, derived['CUTEAFD_RELEASE_GENERIC_SPARK_COUNTS'].split(';')))
    assert {'v41:exl3-k2p53-mul1', 'v41_dspark:exl3-k34-mul1'} <= experts
    assert {f'v41:exl3={w}' for w in range(2, 9)} <= counts
    assert not any(item.startswith('v41_dspark') for item in counts)

    reqs = {r['name']: r for r in rel.requirements(ROOT, matrix, scope='mia-v41-min,mia-v41-max')}
    assert reqs['mia-v41-min']['programs'] == ['dense_trellis_k6']
    assert reqs['mia-v41-min']['experts'] == ['v41:exl3-k2p53-mul1', 'v41_dspark:exl3-k34-mul1']
    assert reqs['mia-v41-min']['spark_experts'] == ['v41:exl3-k2p53-mul1']
    assert reqs['mia-v41-min']['spark_layouts'] == {'v41:exl3-k2p53-mul1': ['tp2-rank0', 'tp2-rank1']}
    assert reqs['mia-v41-max']['programs'] == ['dense_trellis_k6']
    assert reqs['mia-v41-max']['spark_experts'] == []
    assert reqs['mia-v41-max']['spark_layouts'] == {}

    # check_inventory() seals the exact 28 V4.1 dense trellis programs — having only
    # another family's dense_trellis_k6 program in an `all` release fails closed.
    wip = _load('v41_exl3_wip_manifest', ROOT / 'scripts/lib/wip_aot_scopes.py')
    sys.path.insert(0, str(ROOT / 'python/tools/lib'))
    try:
        from types import ModuleType
        saved = sys.modules.get('_pinned_sparkinfer')
        sys.modules['_pinned_sparkinfer'] = ModuleType('_pinned_sparkinfer')
        dense = _load('v41_dense_for_manifest', ROOT / 'python/tools/aot/export_b12x_dense_trellis_k6_aot.py')
        policies = dense.row_policies(('v41',))
        program_entries = [
            {'name': f'dense_trellis_k6_{p[member]}', 'family': 'dense_trellis_k6'}
            for p in policies for member in ('native_program', 'native_input', 'output_program')
        ]
        manifest = {
            'programs': program_entries,
            'families': {'dense_trellis_k6': {'architectures': ['glm', 'v41'], 'row_policies': policies}},
        }
        assert wip.v41_exl3_dense_manifest_ok(manifest)
        # Missing v41 architecture or dropping even one V4.1 program fails closed.
        no_v41 = {'programs': program_entries, 'families': {'dense_trellis_k6': {'architectures': ['glm'], 'row_policies': policies}}}
        assert not wip.v41_exl3_dense_manifest_ok(no_v41)
        drop_one = {
            'programs': [p for p in program_entries if p['name'] != 'dense_trellis_k6_trellis_v41_mtp_main_proj_mul1_k3'],
            'families': manifest['families'],
        }
        assert not wip.v41_exl3_dense_manifest_ok(drop_one)
    finally:
        sys.path.pop(0)
        if saved is None:
            sys.modules.pop('_pinned_sparkinfer', None)
        else:
            sys.modules['_pinned_sparkinfer'] = saved


def test_checked_in_release_matrix_derives_v41_exl3_and_glmf_fitqp(tmp_path):
    """#868/#887: checked-in release-smoke-v7.json --scope all includes Mia V4.1 EXL3
    packages, Spark TP2..8 counts, all 28 dense-trellis programs, and FITQp GLMF configs."""
    rel = _load('v41_exl3_release_scope_checked_in', ROOT / 'scripts/build/release-scope.py')
    matrix = ROOT / 'scripts/bench/release-smoke-v7.json'
    payload = json.loads(matrix.read_text())
    export_only = {entry['name']: entry for entry in payload['export_only_entries']}
    assert export_only['glmf-fitq-k4-export-min']['config'] == 'examples/configs/glm53-flash-fitqp-k4-mc-min.config'
    assert export_only['glmf-fitq-k4-export-max']['config'] == 'examples/configs/glm53-flash-fitqp-k4-mc-max.config'

    derived, _ = rel.derive(ROOT, matrix, scope='all', environ={})
    experts = set(filter(None, derived['CUTEAFD_RELEASE_EXPERT_FAMILIES'].split(';')))
    counts = set(filter(None, derived['CUTEAFD_RELEASE_GENERIC_SPARK_COUNTS'].split(';')))
    assert {'v41:exl3-k2p53-mul1', 'v41_dspark:exl3-k34-mul1', 'glmf:exl3-k4q4k6-fitq'} <= experts
    assert {f'v41:exl3={w}' for w in range(2, 9)} <= counts
    assert {'glmf:fitq=2', 'glmf:fitq=4', 'glmf:fitq=8'} <= counts
    assert not any(item.startswith('v41_dspark') for item in counts)

    reqs = {r['name']: r for r in rel.requirements(ROOT, matrix, scope='all')}
    assert reqs['v41-flash-1214-exl3-export-min']['programs'] == ['dense_trellis_k6']
    assert reqs['v41-flash-1214-exl3-export-min']['experts'] == ['v41:exl3-k2p53-mul1', 'v41_dspark:exl3-k34-mul1']
    assert reqs['v41-flash-1214-exl3-export-min']['spark_experts'] == ['v41:exl3-k2p53-mul1']
    assert reqs['v41-flash-1214-exl3-export-min']['spark_layouts'] == {'v41:exl3-k2p53-mul1': ['tp2-rank0', 'tp2-rank1']}
    assert reqs['v41-flash-1214-exl3-export-max']['programs'] == ['dense_trellis_k6']
    assert reqs['v41-flash-1214-exl3-export-max']['experts'] == ['v41:exl3-k2p53-mul1', 'v41_dspark:exl3-k34-mul1']
    assert reqs['v41-flash-1214-exl3-export-max']['spark_experts'] == []
    assert reqs['v41-flash-1214-exl3-export-max']['spark_layouts'] == {}

    # Check that check_inventory() enforces v41_exl3_dense_manifest_ok on the derived V4.1 EXL3 entry.
    wip = _load('v41_exl3_wip_manifest_checked_in', ROOT / 'scripts/lib/wip_aot_scopes.py')
    sys.path.insert(0, str(ROOT / 'python/tools/lib'))
    try:
        from types import ModuleType
        import hashlib
        saved = sys.modules.get('_pinned_sparkinfer')
        sys.modules['_pinned_sparkinfer'] = ModuleType('_pinned_sparkinfer')
        dense = _load('v41_dense_for_checked_in', ROOT / 'python/tools/aot/export_b12x_dense_trellis_k6_aot.py')
        policies = dense.row_policies(('v41',))
        program_entries = [
            {'name': f'dense_trellis_k6_{p[member]}', 'family': 'dense_trellis_k6'}
            for p in policies for member in ('native_program', 'native_input', 'output_program')
        ]
        manifest = {
            'programs': program_entries,
            'families': {'dense_trellis_k6': {'architectures': ['glm', 'v41'], 'row_policies': policies}},
        }
        assert wip.v41_exl3_dense_manifest_ok(manifest)

        # Build a minimal coordinator inventory matching v41-flash-1214-exl3-export-max.
        inv = tmp_path / 'inv'
        share, lib = inv / 'share', inv / 'lib'
        (share / 'V41_EXPERT_WORKSPACES').mkdir(parents=True)
        for name in ('V41_EXPERT_AOT.json', 'V41_FP8_AOT.json', 'V41_EXPERT_WORKSPACES/mxfp4_rtx_backbone.json',
                     'V41_EXPERT_WORKSPACES/mxfp4_rtx_tp2.json'):
            (share / name).write_text(json.dumps({'variants': [1]}))
        (share / 'PROGRAMS.json').write_text(json.dumps(manifest))
        for pkg, layouts in (
            ('exl3/exl3-v41-k2p53-mul1', ('rtx-tp1', 'rtx-tp2')),
            ('exl3/exl3-v41_dspark-k34-mul1', ('rtx-tp1', 'rtx-tp2')),
        ):
            pkg_dir = lib / pkg
            pkg_dir.mkdir(parents=True)
            files = {}
            for layout in layouts:
                so = pkg_dir / layout / 'lib.so'
                so.parent.mkdir(parents=True, exist_ok=True)
                so.write_bytes(b'so')
                files[f'{layout}/lib.so'] = {'bytes': 2, 'sha256': hashlib.sha256(b'so').hexdigest()}
            (pkg_dir / 'manifest.json').write_text(json.dumps({
                'schema': 'cuteafd.exl3-package.v1',
                'role': 'coordinator',
                'variants': [{'directory': f'{layout}/m1'} for layout in layouts],
                'files': files,
            }))
        max_entry = reqs['v41-flash-1214-exl3-export-max']
        rel.check_inventory(inv, 'coordinator', [max_entry], symbols=set())
        (share / 'PROGRAMS.json').write_text(json.dumps({
            'programs': [p for p in program_entries if p['name'] != 'dense_trellis_k6_trellis_v41_mtp_main_proj_mul1_k3'],
            'families': manifest['families'],
        }))
        with pytest.raises(ValueError, match='V4.1 EXL3 dense trellis programs'):
            rel.check_inventory(inv, 'coordinator', [max_entry], symbols=set())
    finally:
        sys.path.pop(0)
        if saved is None:
            sys.modules.pop('_pinned_sparkinfer', None)
        else:
            sys.modules['_pinned_sparkinfer'] = saved


def test_placement_catalog_owns_v41_dspark_and_export_jobs_include_v41_exl3():
    sys.path.insert(0, str(ROOT / 'scripts/lib'))
    try:
        from placement_groups import catalog
        assert catalog.OWNERS['v41'] == 'v41'
        assert catalog.OWNERS['v41_dspark'] == 'v41'
        assert catalog.package_owner((
            'exl3/exl3-v41-k2p53-mul1', 'package_exl3_aot.py', ['--geometry', 'v41'],
        )) == 'v41'
        assert catalog.package_owner((
            'exl3/exl3-v41_dspark-k34-mul1', 'package_exl3_aot.py', ['--geometry', 'v41_dspark'],
        )) == 'v41'
    finally:
        sys.path.pop(0)

    publisher = _load('v41_placement_publisher', ROOT / 'scripts/build/export-placement-inputs.py')
    derived = {name: (exporter, args) for name, exporter, args in publisher.export_jobs()}
    prog_args = derived['programs'][1]
    assert 'v41' in prog_args[prog_args.index('--dense-trellis-families') + 1].split(',')
    expected_caps = publisher.compare.EXL3_CAPACITIES
    assert derived['exl3/exl3-v41-k2p53-mul1'] == (
        'package_exl3_aot.py',
        ['--geometry', 'v41', '--bits', '25,3', '--capacities', expected_caps, '--role', 'coordinator', '--codebook', 'mul1'],
    )
    assert derived['exl3/exl3-v41_dspark-k34-mul1'] == (
        'package_exl3_aot.py',
        ['--geometry', 'v41_dspark', '--bits', '3,4', '--capacities', expected_caps, '--role', 'coordinator', '--codebook', 'mul1'],
    )
    checked_in = {name: (exporter, args) for name, exporter, args in json.loads(
        (ROOT / 'scripts/build/placement-jobs.json').read_text())['all']}
    assert checked_in['exl3/exl3-v41-k2p53-mul1'] == derived['exl3/exl3-v41-k2p53-mul1']
    assert checked_in['exl3/exl3-v41_dspark-k34-mul1'] == derived['exl3/exl3-v41_dspark-k34-mul1']


def test_extract_v41_exl3_spark_census_validates_and_merges_idempotently(tmp_path):
    """#887: SM121/48 Spark census extractor validates verbatim v41_exl3.json manifests,
    enforces the m16 canonical tile & the MUL1 A16 contract of each width, and merges cleanly
    into a copy of spark_slot_census.json without mutating existing rows."""
    ext = _load('v41_exl3_census_extract', ROOT / 'scripts/build/extract-v41-exl3-spark-census.py')

    def write_profile(base: Path, profile: str, width: int, compact: bool, *, rev: str = 'a' * 40,
                      override_cap=None, override_fields=None):
        tile_n = 128 if compact or width % 256 != 0 else 256
        able = not compact and width in ext.WS_WIDTHS
        for cap, a8 in [*((c, False) for c in ext.CAPACITIES), *((c, True) for c in ext.A8_CAPACITIES if able)]:
            dest = base / profile / (f'm{cap}-a8' if a8 else f'm{cap}')
            dest.mkdir(parents=True, exist_ok=True)
            meta = {
                'schema': 'cuteafd.v41-exl3-aot.v1',
                'sparkinfer_revision': rev,
                'compute': [12, 1],
                'sms': 48,
                'hidden': 5120,
                'intermediate': width,
                'experts': 384,
                'top_k': 6,
                'capacity': cap,
                'output_dtype': 'bf16',
                'input_format': 'bf16',
                'bits': [25, 3],
                'codebook': 'mul1',
                'route_block': 64 if a8 or cap >= 1024 else 8,
                'warp_specialized': a8 or (able and cap >= ext.WS_MIN_ROWS),
                'direct': False,
                **({'activations': 'a8', 'a8_form': 'fc2_rows'} if a8 else {}),
                'tile': [64, tile_n, 64, tile_n],
                'buffers': {
                    'rotation_gate': {'bytes': cap * 6 * 5120 * 2, 'allocation': 'rotation_gate'},
                    'fc1_scratch': {'bytes': 4096, 'allocation': 'fc1_scratch'},
                    'fc2_scratch': {'bytes': 4096, 'allocation': 'fc2_scratch'},
                    'workspace': {'bytes': 776, 'allocation': 'workspace', 'zero_on_create': True},
                },
            }
            if compact:
                meta.update(descriptor_rows=7, native_info_version=3)
            if override_cap == cap and override_fields and not a8:
                meta.update(override_fields)
            (dest / 'v41_exl3.json').write_text(json.dumps(meta))

    ord_dir, cmp_dir = tmp_path / 'ordinary', tmp_path / 'compact'
    for profile, width in (
        ('tp2-width1152', 1152), ('tp3-width768', 768), ('tp4-width640', 640),
        ('tp4-width512', 512), ('tp5-width512', 512), ('tp6-width384', 384),
        ('tp7-width384', 384), ('tp8-width256', 256),
    ):
        write_profile(ord_dir, profile, width, False)
    for profile, width in (
        ('tp4-compact-width640', 640), ('tp5-compact-width512', 512),
        ('tp7-compact-width384', 384), ('tp8-compact-width384', 384),
    ):
        write_profile(cmp_dir, profile, width, True)

    rows = ext.collect_rows([ord_dir, cmp_dir])
    assert len(rows) == 9
    assert [(r['width'], r['compact']) for r in rows] == [
        (256, False), (384, False), (512, False), (640, False), (768, False), (1152, False),
        (384, True), (512, True), (640, True),
    ]
    for row in rows:
        assert (row['family'], row['format'], row['codebook'], row['hidden'], row['topk']) == (
            'deepseek_v41', 'exl3', 'mul1', 5120, 6)
        assert [m['capacity'] for m in row['manifests']] == list(ext.CAPACITIES)
        assert [m['capacity'] for m in row.get('a8_manifests', [])] == (
            list(ext.A8_CAPACITIES) if not row['compact'] and row['width'] in ext.WS_WIDTHS else [])
        assert row['source']['compute'] == [12, 1] and row['source']['sms'] == 48

    # Real spark_slot_census.json carries the 9 measured SM121/48 deepseek_v41:exl3 MUL1 rows
    # matching the pinned SparkInfer revision, and merging replaces only those rows idempotently.
    real_census = ROOT / 'rust/crates/cuteafd-loader/src/plan/layout/spark_slot_census.json'
    base_rows = json.loads(real_census.read_text())
    pinned_rev = json.loads((ROOT / 'third_party/sparkinfer.lock.json').read_text())['revision']
    real_v41 = [row for row in base_rows if ext._is_v41_exl3_row(row)]
    assert [(r['width'], r['compact']) for r in real_v41] == [
        (256, False), (384, False), (512, False), (640, False), (768, False), (1152, False),
        (384, True), (512, True), (640, True),
    ]
    for row in real_v41:
        assert row['sparkinfer_revision'] == pinned_rev
        assert [m['capacity'] for m in row['manifests']] == list(ext.CAPACITIES)
        m1 = next(m for m in row['manifests'] if m['capacity'] == 1)
        m16 = next(m for m in row['manifests'] if m['capacity'] == 16)
        assert m1['tile'] == m16['tile'] == ext._canonical_m1_tile(row['width'], row['compact'])

    non_v41 = [row for row in base_rows if not ext._is_v41_exl3_row(row)]
    copy_path = tmp_path / 'spark_slot_census.json'
    copy_path.write_bytes(real_census.read_bytes())
    assert ext.main(['--export-dir', str(ord_dir), '--export-dir', str(cmp_dir),
                     '--census', str(copy_path), '--write']) == 0
    first_bytes = copy_path.read_bytes()
    merged = json.loads(first_bytes)
    assert merged[:len(non_v41)] == non_v41
    assert len(merged) == len(non_v41) + 9
    # Second write replaces deepseek_v41:exl3 rows cleanly without duplicating them or reformatting.
    assert ext.main(['--export-dir', str(ord_dir), '--export-dir', str(cmp_dir),
                     '--census', str(copy_path), '--write']) == 0
    assert copy_path.read_bytes() == first_bytes

    # Fail-closed rejections: widened m16 tile, wrong compute, wrong sms, missing widths.
    for label, kwargs, pattern in (
        ('bad_m16', dict(override_cap=16, override_fields={'tile': [128, 128, 128, 128]}), 'canonical m1 tile'),
        ('bad_sm', dict(override_cap=1, override_fields={'compute': [12, 0]}), 'expected SM121'),
        ('bad_sms', dict(override_cap=1, override_fields={'sms': 188}), 'expected 48 SMs'),
        ('bad_ws', dict(override_cap=256, override_fields={'warp_specialized': True}), 'must be cooperative A16'),
        ('bad_coop', dict(override_cap=1024, override_fields={'warp_specialized': False}), 'must be warp-specialized A16'),
    ):
        bad_dir = tmp_path / label
        write_profile(bad_dir, 'tp2-width1152', 1152, False, **kwargs)
        with pytest.raises(ValueError, match=pattern):
            ext.collect_rows([bad_dir], require_all_widths=False)
    with pytest.raises(ValueError, match='incomplete V4.1 EXL3 width census'):
        ext.collect_rows([ord_dir], require_all_widths=True)


def test_v41_exl3_spark_census_takes_int8_prefill_siblings_whole(tmp_path):
    """#898: the widths with the warp-specialized kernel record every `m<capacity>-a8` sibling as `a8_manifests`, in
    the one form the engine runs; every other width has none."""
    ext = _load('v41_exl3_census_extract', ROOT / 'scripts/build/extract-v41-exl3-spark-census.py')

    def write(base: Path, profile: str, width: int, capacity: int, a8: bool, **fields):
        meta = {'sparkinfer_revision': 'a' * 40, 'compute': [12, 1], 'sms': 48, 'hidden': 5120, 'intermediate': width,
                'experts': 384, 'top_k': 6, 'capacity': capacity, 'output_dtype': 'bf16', 'bits': [25, 3],
                'codebook': 'mul1', 'direct': False, 'route_block': 64 if a8 or capacity >= 1024 else 8,
                'buffers': dict.fromkeys(('rotation_gate', 'fc1_scratch', 'fc2_scratch', 'workspace'), {}),
                'warp_specialized': a8 or (capacity >= ext.WS_MIN_ROWS and width in ext.WS_WIDTHS and '-compact-' not in profile),
                **({'activations': 'a8', 'a8_form': 'fc2_rows'} if a8 else {}),
                **({'descriptor_rows': 7, 'native_info_version': 3} if '-compact-' in profile else {}), **fields}
        dest = base / profile / (f'm{capacity}-a8' if a8 else f'm{capacity}')
        dest.mkdir(parents=True, exist_ok=True)
        (dest / 'v41_exl3.json').write_text(json.dumps(meta))

    def profile(base: Path, name: str, width: int, a8: bool):
        for capacity in ext.CAPACITIES:
            write(base, name, width, capacity, False)
        for capacity in ext.A8_CAPACITIES if a8 else ():
            write(base, name, width, capacity, True)

    good = tmp_path / 'good'
    profile(good, 'tp2-width1152', 1152, True)
    profile(good, 'tp8-width256', 256, False)
    narrow, wide = ext.collect_rows([good], require_all_widths=False)
    assert 'a8_manifests' not in narrow and narrow['width'] == 256
    assert [m['capacity'] for m in wide['a8_manifests']] == [256, 1024, 2048, 2752, 4096]
    assert all(m['activations'] == 'a8' for m in wide['a8_manifests'])
    assert [m['capacity'] for m in wide['manifests']] == list(ext.CAPACITIES)
    for label, capacity, fields, pattern in (
        ('fused', 256, {'a8_form': 'fused'}, "fc2_rows form, got 'a8' 'fused'"),
        ('unnamed', 256, {'a8_form': None}, 'fc2_rows form'),
        ('mislabeled', 1024, {'activations': 'a16'}, 'must be packed-route A8'),
        ('direct', 1024, {'direct': True}, 'must be packed-route A8'),
        ('cooperative', 1024, {'warp_specialized': False}, 'must be packed-route A8'),
    ):
        bad = tmp_path / label
        profile(bad, 'tp2-width1152', 1152, True)
        write(bad, 'tp2-width1152', 1152, capacity, True, **fields)
        with pytest.raises(ValueError, match=pattern):
            ext.collect_rows([bad], require_all_widths=False)
    # One sibling alone, or any on a width or storage without the kernel, is refused.
    for label, name, width in (('partial', 'tp2-width1152', 1152), ('narrow', 'tp8-width256', 256),
                               ('compact', 'tp7-compact-width384', 384)):
        bad = tmp_path / label
        profile(bad, name, width, False)
        write(bad, name, width, 256, True)
        with pytest.raises(ValueError, match='missing capacity manifest' if label == 'partial' else 'no int8 prefill'):
            ext.collect_rows([bad], require_all_widths=False)

