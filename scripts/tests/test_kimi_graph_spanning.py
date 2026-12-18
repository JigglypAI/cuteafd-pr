"""Kimi graph banks retain the reviewed host-ordering classification."""
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
FAMILY = ROOT / "rust/crates/cuteafd-family-kimi-k3/src/families/kimi_k3"


LATENT_MOE = ROOT / "rust/crates/cuteafd-daemon-shared/src/shared/latent_moe.rs"


def test_kimi_site_flags_match_checked_in_classification():
    classification = (FAMILY / "graph_spanning.rs").read_text()
    classes = dict(re.findall(r'\("([^"]+)", Scope::(Declared|Spanning),', classification))
    assert classes == {"kimi_k3.step": "Declared", "kimi_k3.context": "Spanning"}
    graphs = (FAMILY / "graphs.rs").read_text().split("#[cfg(test)]\nmod tests", 1)[0]
    assert 'spans_devices: super::graph_spanning::spans(name, self.spans_devices) })' in graphs
    assert 'self.spans_devices = ranks > 1' not in graphs
    assert 'self.spans_devices = context;' in graphs
    for name, bank in (("kimi_k3.step", "bank"), ("kimi_k3.context", "context_bank")):
        assert f'self.{bank}.attach_device(library, device, reserve, self.site("{name}", ranks, rank)?)' in graphs
        assert f'super::graph_spanning::spans("{name}", self.spans_devices), &mut self.{bank}' in graphs
    assert 'if matches!(op, Op::Context { .. }) { &mut self.context_bank } else { &mut self.bank }' in graphs
    assert 'self.bank_mut(key.op).cache_commit(key, owner, ticket, nodes as u64, width, spanning)' in graphs
    device = (FAMILY / "device.rs").read_text()
    assert 'rank, reserve, self.context.is_some())' in device
    assert 'lane.visit_graphs(visit)?' in (FAMILY / "engine.rs").read_text()
    # An unclassified site counts as spanning (shared table, #2303).
    assert 'crate::shared::decode_graph::sites::spans(SITES, name, context)' in classification


def test_kimi_peer_publication_and_waits_stay_outside_local_steps():
    layers = (FAMILY / "layers.rs").read_text()
    heads = layers.split('fn heads(&mut self, layer:', 1)[1].split('fn context(', 1)[0]
    assert heads.index('for rank in 0..2 { self.attention_rank') < heads.index('self.publish(') < heads.index('self.meet(')
    begin = layers.split('fn begin_ffn(&mut self, layer:', 1)[1].split('fn finish_ffn(', 1)[0]
    assert begin.index('for local in binding.local.iter_mut() { local.ffn') < begin.index('binding.publish_ffn(')
    assert begin.index('binding.local[1].ffn(') < begin.index('binding.local[0].ffn(') < begin.index('binding.publish_ffn(')
    spark = (FAMILY / "spark.rs").read_text()
    begin = spark.split('pub fn begin(', 1)[1].split('pub fn has_link(', 1)[0]
    assert 'exchange.send(' in begin
    assert '.ffn(' not in begin
    assert 'exchange.land(' not in begin
    device = (FAMILY / "device.rs").read_text()
    context = device.split('fn context_step(', 1)[1].split('pub fn context_decode(', 1)[0]
    assert 'crate::shared::peer_split::attention::context_decode(' in context


def test_kimi_shared_ffn_launches_once_per_rank_after_spark_staging():
    layers = (FAMILY / "layers.rs").read_text()
    latent = LATENT_MOE.read_text()
    begin_latent = latent.split('pub fn begin_latent_routed<', 1)[1].split('pub fn abort_latent_routed<', 1)[0]
    assert 'coord.dispatch_spark(' in begin_latent
    assert '.ffn(' not in begin_latent
    local_adapter = layers.split('impl crate::shared::latent_moe::LatentCoordinator for LocalLatent', 1)[1].split('struct Tp2Latent', 1)[0]
    local_dispatch = local_adapter.split('fn dispatch_spark(', 1)[1].split('fn prepare_shared(', 1)[0]
    assert 'self.binding.routed.begin(' in local_dispatch
    tp2_adapter = layers.split('impl crate::shared::latent_moe::LatentCoordinator for Tp2Latent', 1)[1].split('fn transfer_plane(', 1)[0]
    tp2_dispatch = tp2_adapter.split('fn dispatch_spark(', 1)[1].split('fn prepare_shared(', 1)[0]
    assert 'self.binding.routed.begin(' in tp2_dispatch

    tp1 = layers.split('fn begin_local_ffn(', 1)[1].split('fn finish_local_ffn(', 1)[0]
    assert tp1.count('.ffn(') == 1
    assert tp1.index('crate::shared::latent_moe::begin_latent_routed(') < tp1.index('binding.local[0].ffn(')
    tp2 = layers.split('fn begin_ffn(&mut self, layer:', 1)[1].split('fn finish_ffn(', 1)[0]
    assert tp2.index('crate::shared::latent_moe::begin_latent_routed(') < tp2.index('if has_spark {')
    spark_branch = tp2.split('if has_spark {', 1)[1].split('} else {', 1)[0]
    assert spark_branch.count('.ffn(') == 2
    assert spark_branch.index('binding.local[1].ffn(') < spark_branch.index('binding.local[0].ffn(')
    assert tp2.index('binding.local[0].ffn(') < tp2.index('binding.publish_ffn(')
