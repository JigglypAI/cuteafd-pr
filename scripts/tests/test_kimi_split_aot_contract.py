"""Split Kimi AOT catalog is opt-in and independent of CUDA imports."""
import ast
from functools import partial
import importlib.util
from pathlib import Path
import sys
import types

ROOT = Path(__file__).resolve().parents[2]


def test_split_catalog_covers_whole_and_head_split(monkeypatch):
    path = ROOT / "python/tools/aot/export_b12x_kimi_split_aot.py"
    tree = ast.parse(path.read_text())
    for module, names in (
        ("_kda_contract", ("KDAGeometry",)),
        ("kimi_mla", ("compile_kimi_mla_stock_qkv_aot", "compile_kimi_mla_packed_rank_norm_aot",
                      "compile_kimi_mla_stock_query_aot")),
        ("glmf", ("compile_glmf_kda_aot", "compile_glmf_kda_commit_aot")),
        ("pointwise", ("compile_bf16_projection_aot",)),
        ("kimi_split", ("compile_kimi_kda_core_aot", "compile_kimi_mla_rank_norm_aot",
                        "compile_kimi_mla_query_aot", "compile_kimi_mla_gate_output_aot"))):
        fake = types.ModuleType("b12x.integration.cuteafd." + module)
        for name in names:
            setattr(fake, name, lambda *args, **kw: (args, kw))
        if module == "kimi_mla":
            fake.KimiMlaGeometry = lambda **kw: kw
        monkeypatch.setitem(sys.modules, fake.__name__, fake)
    namespace = {"partial": partial}
    exec(compile(ast.Module(body=[n for n in tree.body if isinstance(n, ast.FunctionDef)],
                           type_ignores=[]), str(path), "exec"), namespace)
    entries = namespace["programs"]()
    # 48 head/cap-specific rank-norm objects become eight shared writers;
    # all other KDA, projection and output objects remain.
    assert len(entries) == 44
    assert len({name for name, _, _ in entries}) == 44
    ranks = {name: (thunk, cap) for name, thunk, cap in entries if "rank_norm" in name}
    assert len(ranks) == 8
    for prefix, eps in (("", 1e-6), ("kimik31_", 1e-5)):
        for stride in (576, 640):
            for cache, suffix in (("bf16", ""), ("fp8", "_fp8")):
                thunk, cap = ranks[f"{prefix}mla_rank_norm_kv{stride}{suffix}_m4096"]
                args, kw = thunk()
                assert cap == 4096 and kw == {"max_rows": 4096, "kv_stride": stride}
                assert args[0] == {"kv_cache": cache, "norm_eps": eps}
    for heads in (48, 96):
        for rows in (64, 128, 4096):
            selected = {name: thunk for name, thunk, capacity in entries
                        if f"h{heads}_" in name and capacity == rows and not name.startswith("kimik31_")}
            expected_count = 5 if (heads == 96 and rows == 128) else (4 if heads == 96 else 3)
            assert len(selected) == expected_count
            if heads == 96:
                args, kw = selected[f"kda_fused_h96_m{rows}"]()
                assert args[0][1] == {"hidden": 7168, "kda_heads": 96}
                assert kw == {"max_rows": rows, "output_kind": "norm", "decode": rows in (64, 128)}
                if rows == 128:
                    c_args, c_kw = selected["kda_commit_h96_m128"]()
                    assert c_args[0][1] == {"hidden": 7168, "kda_heads": 96}
                    assert c_kw == {"replay_rows": 128}
            assert selected[f"kda_core_h{heads}_m{rows}"]()[1] == {
                "max_rows": rows, "decode": rows in (64, 128)}
    catalogue = {name: thunk for name, thunk, _ in entries}
    for name, thunk, capacity in entries:
        if not name.startswith("kimik31_"):
            continue
        args, kw = thunk()
        assert args[0]["norm_eps"] == 1e-5
        assert kw["max_rows"] == capacity
    args, kw = catalogue["kda_commit_h96"]()
    assert args[0][1] == {"hidden": 7168, "kda_heads": 96} and not kw
    assert catalogue["kda_output_h96"]() == ((), {"width": 12288, "outputs": 7168})

    # Stock targets previously emitted 2 families × 2 heads × 2 formats × 3
    # capacities = 24 fused producers. Shared projections (9) and four format
    # writers preserve those same route choices with only 13 objects.
    k3 = namespace["stock_producer_programs"](False, 64, 4096)
    k31 = namespace["stock_producer_programs"](True, 64, 4096)
    shared = namespace["stock_projection_programs"](64, 4096)
    assert len(k3) == 11 and len(k31) == 2 and len(shared) == 9
    assert len({name for name, *_ in k3}) == len(k3)
    assert len({name for name, *_ in k31}) == len(k31)
    for rows in (64, 128, 4096):
        by_name = {name: thunk for name, _, _, thunk in shared}
        assert by_name[f"mla_stock_qkv_m{rows}"]() == ((), {"max_rows": rows})
        for heads in (48, 96):
            assert by_name[f"mla_stock_query_h{heads}_m{rows}"]() == ((), {"heads": heads, "max_rows": rows})
    for entries_, eps in ((k3, 1e-6), (k31, 1e-5)):
        writers = {name: thunk for name, op, _, thunk in entries_ if op == "mla_packed_rank_norm"}
        assert len(writers) == 2
        for cache, suffix in (("bf16", ""), ("fp8", "_fp8")):
            args, kw = writers[f"mla_packed_rank_norm{suffix}_m4096"]()
            assert args[0] == {"kv_cache": cache, "norm_eps": eps}
            assert kw == {"max_rows": 4096}


def test_split_has_dedicated_sm_comparison_group():
    spec = importlib.util.spec_from_file_location("sm_exports", ROOT / "scripts/build/compare-sm-exports.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    assert next(j for j in module.jobs("all") if j[0] == "kimi-split") == (
        "kimi-split", "export_b12x_kimi_split_aot.py", [])
