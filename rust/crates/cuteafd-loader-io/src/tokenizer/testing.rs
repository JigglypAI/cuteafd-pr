//! Tokenizer test fixture helpers (available under `test` or `test-support`).
use serde_json::json;
use std::{fs, path::Path};

pub fn write_kimi_tokenizer(snapshot: &Path) {
    use base64::Engine;
    let ranks = (0..=255u8)
        .map(|byte| {
            format!(
                "{} {byte}\n",
                base64::engine::general_purpose::STANDARD.encode([byte])
            )
        })
        .collect::<String>();
    fs::write(snapshot.join("tiktoken.model"), ranks).unwrap();
    fs::write(
        snapshot.join("tokenization_kimi.py"),
        format!(
            "{}\nnum_reserved_special_tokens = 256\n",
            super::tiktoken::KIMI_PATTERN.join("\n")
        ),
    )
    .unwrap();
    fs::write(
        snapshot.join("tokenizer_config.json"),
        json!({"added_tokens_decoder": {
            "256": {"content": "<|open|>"}, "257": {"content": "<|end_of_msg|>"}
        }})
        .to_string(),
    )
    .unwrap();
}
