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

    # Non-MUL1 routed codebook fails closed.
    mcg_dir = _make_v41_exl3_snapshot(tmp_path / 'v41-mcg', codebook='mcg')
    with pytest.raises(ValueError, match='ship MUL1 only'):
        wip.config_scopes({'MODEL_ID': str(mcg_dir), 'RTX_GPUS': '1', 'SPARK_COUNT': '0'})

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


def test_placement_catalog_owns_v41_dspark_and_export_handles_2p53():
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
    export_src = (ROOT / 'scripts/build/export-placement-inputs.py').read_text()
    assert 'tiers = ["25", "3"] if bits == "2p53"' in export_src
