//! Pin #54 integer record ABI, shared by offline admission and native binding.
use anyhow::{ensure, Result};
use cuteafd_core::GqaRowIntKvLayout;
use serde_json::Value;

pub fn validate_record_entry(name: &str, entry: &Value) -> Result<()> {
    let (heads, op) = if let Some(op) = name.strip_prefix("qwen35_") {
        (16, op)
    } else if let Some(op) = name.strip_prefix("qwen38_") {
        (24, op)
    } else {
        return Ok(());
    };
    let writer = op.starts_with("attn_post_kv_");
    let tag = if let Some(tag) = op.strip_prefix("attn_post_kv_") {
        tag
    } else if let Some((tag, _)) = op.strip_prefix("full_gqa_kv_").and_then(|op| op.rsplit_once("_m")) {
        tag
    } else {
        return Ok(());
    };
    let Some(format) = GqaRowIntKvLayout::ALL.into_iter().find(|layout| layout.program_tag() == tag)
        else { return Ok(()); };
    let row = format.record_bytes(4, 256, 256);
    let cache = format!("[record_slots,{row}]");
    let query = format!("[rows,{heads},256]");
    let gate = format!("[rows,{}]", heads * 256);
    let projection = format!("[rows,{}]", 2 * (heads + 4) * 256);
    let operands: &[(&str, &str, &str, &str)] = if writer {
        &[("proj", "bfloat16", &projection, "in"), ("q_norm", "bfloat16", "[256]", "in"),
          ("k_norm", "bfloat16", "[256]", "in"), ("rope_positions", "int32", "[rows,3]", "in"),
          ("kv_slots", "int64", "[rows]", "in"), ("kv_cache", "uint8", &cache, "inout"),
          ("query", "bfloat16", &query, "out"), ("gate", "bfloat16", &gate, "out")]
    } else {
        &[("query", "bfloat16", &query, "in"), ("kv_cache", "uint8", &cache, "in"),
          ("positions", "int64", "[rows]", "in"), ("page_table", "int32", "[rows|1,table_stride]", "in"),
          ("out", "bfloat16", &query, "out"), ("scratch", "uint8", "[full_attention_scratch_bytes]", "scratch")]
    };
    let scalars: &[&str] = if writer { &["rows"] } else { &["rows", "table_stride", "splits"] };
    let pointers = entry["pointers"].as_array();
    ensure!(pointers.is_some_and(|values| values.len() == operands.len()
        && values.iter().zip(operands).all(|(p, &(name, dtype, shape, role))|
            p["name"] == name && p["dtype"] == dtype && p["shape"] == shape && p["role"] == role)),
        "{name}: dense integer KV pointer order, dtype, shape or role differs from its native record");
    ensure!(entry["scalars"].as_array().is_some_and(|values| values.len() == scalars.len()
        && values.iter().zip(scalars).all(|(s, &name)| s["name"] == name && s["type"] == "int32")),
        "{name}: dense integer KV scalar ABI differs");
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn exported_dense_qwen_integer_operands_require_the_selected_native_abi() -> Result<()> {
        let manifest: Value = serde_json::from_str(include_str!("../../tests/fixtures/qwen_dense_integer_abi.json"))?;
        for entry in manifest["programs"].as_array().unwrap() {
            let name = entry["name"].as_str().unwrap();
            validate_record_entry(name, entry)?;
            let cache = entry["pointers"].as_array().unwrap().iter().position(|p| p["name"] == "kv_cache").unwrap();
            for (field, wrong) in [("dtype", "bfloat16"), ("shape", "[record_slots,4096]"), ("role", "out")] {
                let mut mutant = entry.clone();
                mutant["pointers"][cache][field] = wrong.into();
                assert!(validate_record_entry(name, &mutant).is_err(), "{name} {field}");
            }
            let mut mutant = entry.clone();
            mutant["scalars"][0]["name"] = "splits".into();
            assert!(validate_record_entry(name, &mutant).is_err(), "{name} scalar name");
        }
        Ok(())
    }
}
