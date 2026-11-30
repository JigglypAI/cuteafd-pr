//! Raw compiler contracts for integer global pages and local rings on both Inkling targets.
use anyhow::{ensure, Result};
use cuteafd_core::GqaRowIntKvLayout;
use serde_json::Value;

pub fn validate_entry(name: &str, entry: &Value) -> Result<()> {
    let (core, mini) = if let Some(op) = name.strip_prefix("inkling2_mini_") {
        (op, true)
    } else if let Some(op) = name.strip_prefix("inkling2_") {
        (op, false)
    } else {
        return Ok(());
    };
    let (core, parts) = core.strip_suffix("_tp2").map_or((core, 1), |op| (op, 2));
    let writer = core.starts_with("kv_pack_");
    let local = core.starts_with("local_attention_");
    let (tag, detail) = if let Some((tag, precision)) = core.strip_prefix("kv_pack_")
        .and_then(|s| s.strip_suffix("_v2")).and_then(|s| s.rsplit_once('_')) {
        (tag, precision)
    } else if let Some((route_tag, capacity)) = core.strip_prefix("global_attention_")
        .or_else(|| core.strip_prefix("local_attention_")).and_then(|s| s.split_once("_v2_m")) {
        let Some((_, tag)) = route_tag.split_once('_') else { return Ok(()); };
        (tag, capacity)
    } else {
        return Ok(());
    };
    let Some(format) = GqaRowIntKvLayout::ALL.into_iter().find(|f| f.program_tag() == tag) else { return Ok(()); };
    let kv_heads = 8 / parts;
    let heads = if mini { 24 } else { 48 } / parts;
    let record = format.record_bytes(kv_heads, 128, 128);
    let geometry = &entry["geometry"];
    ensure!(entry["family"] == if mini { "inkling2_mini" } else { "inkling2" }
        && geometry["cache_abi"] == 2 && geometry["kv_format"] == format.label()
        && geometry["record_bytes"] == record && geometry["scale_offset"] == 0,
        "{name}: integer cache family, format or byte layout differs");
    let query = format!("[rows,{heads},128]");
    let kv = format!("[rows,{kv_heads},128]");
    let cache = format!("[slots,{record}]");
    let page = format!("[pages*64,{record} bytes]");
    let step = format!("[rows,{record}]");
    let ring = format!("[rings*1088,{record}]");
    let relative = format!("[rows,{heads},1024]");
    let sinks = format!("[rows,{heads}]");
    let pointers: &[(&str, &str, &str, &str)] = if writer {
        let dtype = match detail { "f32" => "float32", "bf16" => "bfloat16", _ => anyhow::bail!("{name}: invalid pack precision") };
        ensure!(entry["op"] == "kv_pack" && entry["capacity_rows"] == 4096 && geometry["max_rows"] == 4096
            && geometry["heads"] == kv_heads && geometry["dim"] == 128 && geometry["input_dtype"] == format!("torch.{dtype}"),
            "{name}: pack geometry or precision differs");
        &[("k",dtype,&kv,"in"), ("v",dtype,&kv,"in"), ("slots","int64","[rows]","in"), ("cache","uint8",&cache,"inout")]
    } else {
        let capacity: usize = detail.parse()?;
        let prefill = core.contains("_attention_prefill_");
        ensure!(entry["op"] == "attention" && entry["capacity_rows"] == capacity && geometry["max_rows"] == capacity
            && geometry["kind"] == if local { "local" } else { "global" }
            && geometry["route"] == if prefill { "prefill" } else { "decode" }
            && geometry["heads"] == heads && geometry["kv_heads"] == kv_heads && geometry["head_dim"] == 128
            && geometry["page_rows"] == 64 && geometry["ring_rows"] == 1088,
            "{name}: attention geometry or capacity differs");
        if local {
            &[("q","bfloat16",&query,"in"), ("kv_step","uint8",&step,"in"), ("ring","uint8",&ring,"inout"),
              ("positions","int64","[rows]","in"), ("ring_slots","int64","[rows]","in"), ("seq_first","int32","[rows]","in"),
              ("tile_rows","int32","[tiles]","in"), ("rel","bfloat16",&relative,"in"), ("sinks","float32",&sinks,"in"),
              ("out","bfloat16",&query,"out"), ("scratch","uint8","[attention_scratch_bytes]","scratch")]
        } else {
            &[("q","bfloat16",&query,"in"), ("kv_cache","uint8",&page,"in"), ("positions","int64","[rows]","in"),
              ("page_table","int32","[tables,table_stride]","in"), ("table_indices","int32","[rows]","in"),
              ("seq_first","int32","[rows]","in"), ("tile_rows","int32","[tiles]","in"), ("rel","bfloat16",&relative,"in"),
              ("sinks","float32",&sinks,"in"), ("out","bfloat16",&query,"out"), ("scratch","uint8","[attention_scratch_bytes]","scratch")]
        }
    };
    let scalars: &[&str] = if writer { &["rows"] } else if local { &["rows","tiles"] } else { &["rows","table_stride","tiles"] };
    ensure!(entry["pointers"].as_array().is_some_and(|values| values.len() == pointers.len()
        && values.iter().zip(pointers).all(|(p, &(n, d, s, r))| p["name"] == n && p["dtype"] == d && p["shape"] == s && p["role"] == r)),
        "{name}: integer record pointer order, dtype, shape or role differs");
    ensure!(entry["scalars"].as_array().is_some_and(|values| values.len() == scalars.len()
        && values.iter().zip(scalars).all(|(s, &n)| s["name"] == n && s["type"] == "int32")),
        "{name}: integer record scalar ABI differs");
    Ok(())
}
