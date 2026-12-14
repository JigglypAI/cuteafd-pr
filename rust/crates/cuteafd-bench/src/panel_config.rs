//! Explicit per-panel configuration shared by the CLI, smoke and server.
use anyhow::{bail, Context, Result};
use serde_json::Value;
use std::collections::BTreeMap;

pub type PanelConfigs = BTreeMap<String, Value>;

pub fn parse(text: &str) -> Result<(String, Value)> {
    let (panel, body) = text.split_once('=').context("panel-config needs PANEL=JSON")?;
    let value: Value = serde_json::from_str(body).context("panel-config JSON")?;
    validate(&BTreeMap::from([(panel.to_string(), value.clone())]))?;
    Ok((panel.to_string(), value))
}

/// A separate in-server diagnostic, never a setting for the external sweep.
pub(crate) fn c64_receipts(value: &Value) -> bool {
    value == &serde_json::json!({"c64_receipts":true})
}

pub fn validate(configs: &PanelConfigs) -> Result<()> {
    for (panel, value) in configs {
        match panel.as_str() {
            "spec_lossless_set" => { crate::panels::lossless::Options::parse(value)?; }
            "decode_content" => { crate::panels::speed::DecodeOptions::parse(value)?; }
            "fidelity" => { crate::panels::fidelity::retained_arm(value)?; }
            "concurrency" if c64_receipts(value) => {},
            "concurrency" => { crate::sustained::Options::parse(value)?; }
            _ => bail!("panel {panel} does not accept panel-config"),
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    #[test]
    fn panel_config_validates_names_fields_and_sampling() {
        assert!(super::parse(r#"concurrency={"c64_receipts":true}"#).is_ok());
        assert!(super::parse(r#"concurrency={"c64_receipts":true,"sustained":true}"#).is_err());
        for text in ["decode_content={\"contents\":[\"code\"],\"temperature\":1.0,\"top_p\":0.95,\"seed\":42}",
            "decode_content={}", "concurrency={}", "concurrency={\"sustained\":true,\"multiplier\":4}", "spec_lossless_set={\"warm\":true}", "spec_lossless_set={}"] {
            assert!(super::parse(text).is_ok(), "{text}");
        }
        for text in ["concurrency={\"multiplier\":1}", "concurrency={\"multiplier\":65}", "concurrency={\"sustained\":1}", "concurrency={\"unknown\":true}", "spec_lossless_set={\"warm\":1}", "spec_lossless_set={\"unknown\":true}", "decode_content", "other={}", "decode_content=null", "decode_content={\"typo\":1}",
            "decode_content={\"temperature\":-1}", "decode_content={\"top_p\":0}",
            "decode_content={\"contents\":[]}", "decode_content={\"contents\":[\"bad\"]}",
            "decode_content={\"contents\":[\"code\",\"code\"]}"] {
            assert!(super::parse(text).is_err(), "{text}");
        }
    }
}
