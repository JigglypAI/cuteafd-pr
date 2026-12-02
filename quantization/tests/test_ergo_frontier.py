"""The two-layer qualification leaves a closed, resumable production attempt."""
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ergo import run


def test_qualification_closes_at_first_routed_boundary_and_resumes(tmp_path):
    args = SimpleNamespace(root=tmp_path, qualify_first_two_layers=True, diagnosis=None)
    identity = dict(source_revision=run.recipe.SOURCE_REVISION)
    wave = run.Wavefront.__new__(run.Wavefront)
    wave.args, wave.key = args, run.digest(identity)
    wave.frontier = tmp_path / 'frontier.json'
    wave.cuda_budget = 1
    wave.allocator = lambda *args, **kw: None
    wave.event = lambda *args, **kw: None
    layers = []

    def finish_layer(index, previous):
        assert previous == f'boundary-{index:03d}'
        layers.append(index)
        wave.checkpoint('layers', index + 1, f'boundary-{index+1:03d}', [])

    wave.layer = finish_layer
    wave.disk_admission = lambda: None
    wave.embed = lambda: wave.checkpoint('layers', 0, 'boundary-000', [])
    with run.session(args, identity):
        wave.run()
    point = run.read(tmp_path / 'initial-layers-complete.json')
    assert layers == [0, 1]
    assert point['frontier'] == run.read(wave.frontier)
    assert point['frontier']['next_layer'] == 2
    assert run.read(tmp_path / 'attempt.json')['status'] == 'closed'
    assert not (tmp_path / 'encoding-complete.json').exists()

    class AtNextLayer(Exception):
        pass

    def stop_at_next_layer(index, previous):
        assert index == 2 and previous == 'boundary-002'
        raise AtNextLayer

    args.qualify_first_two_layers = False
    wave.layer = stop_at_next_layer
    with pytest.raises(AtNextLayer), run.session(args, identity):
        wave.run()
