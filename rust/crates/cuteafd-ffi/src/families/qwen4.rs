//! Sparse Qwen target programs store whole pages of integer records.
use anyhow::{ensure, Result};
use cuteafd_core::GqaRowIntKvLayout;
use serde_json::Value;

pub fn validate_record_entry(name: &str, entry: &Value) -> Result<()> {
    let (tag, rows, writer) = if let Some(tag) = name.strip_prefix("qwen4_attn_post_kv_") {
        (tag, 4096, true)
    } else if let Some((tag, capacity)) = name.strip_prefix("qwen4_sparse_gqa_kv_").and_then(|n| n.rsplit_once("_m")) {
        let rows = match capacity { "64" => 64, "128" => 128, "4096" => 4096, _ => return Ok(()) };
        (tag, rows, false)
    } else { return Ok(()); };
    let Some(format) = GqaRowIntKvLayout::ALL.into_iter().find(|f| f.program_tag() == tag) else { return Ok(()); };
    let bytes = format.record_bytes(2, 256, 256);
    let geometry = &entry["geometry"];
    ensure!(entry["family"] == "qwen4" && geometry["kv_format"] == format.label()
        && geometry["record_bytes"] == bytes && geometry["heads"] == 24 && geometry["kv_heads"] == 2
        && geometry["head_dim"] == 256 && geometry["max_rows"] == rows && entry["capacity_rows"] == rows,
        "{name}: integer sparse KV geometry or capacity differs");
    let page = format!("[pages,{}]", 64 * bytes);
    let operands: &[(&str, &str, &str, &str)] = if writer {
        ensure!(entry["op"] == "attn_post" && geometry["page_rows"] == 64, "{name}: native writer layout differs");
        &[("proj","bfloat16","[rows,13952]","in"), ("q_norm","bfloat16","[256]","in"),
          ("k_norm","bfloat16","[256]","in"), ("iq_norm","bfloat16","[128]","in"), ("ik_norm","bfloat16","[128]","in"),
          ("rope_positions","int32","[rows,3]","in"), ("block_rope_positions","int32","[rows,3]","in"),
          ("kv_slots","int64","[rows]","in"), ("pool_slots","int64","[rows]","in"), ("kv_cache","uint8",&page,"inout"),
          ("token_keys","bfloat16","[record_slots,128]","inout"), ("index_cache","bfloat16","[pool_slots,128]","inout"),
          ("query","bfloat16","[rows,24,256]","out"), ("gate","bfloat16","[rows,6144]","out"),
          ("index_q","bfloat16","[rows,4,128]","out")]
    } else {
        ensure!(entry["op"] == "sparse_gqa" && geometry["width"] == 2112
            && geometry["route"] == if rows == 4096 { "prefill" } else { "decode" }, "{name}: sparse reader route differs");
        &[("query","bfloat16","[rows,24,256]","in"), ("kv_cache","uint8",&page,"in"), ("positions","int64","[rows]","in"),
          ("page_table","int32","[rows|1,table_stride]","in"), ("indices","int32","[rows,2112]","in"),
          ("out","bfloat16","[rows,6144]","out"), ("scratch","uint8","[sparse_gqa_scratch_bytes]","scratch")]
    };
    let scalars: &[&str] = if writer { &["rows"] } else { &["rows", "table_width", "table_stride", "plan_rows"] };
    crate::programs::validate_integer_record_operands(name, entry, operands, scalars)
}
