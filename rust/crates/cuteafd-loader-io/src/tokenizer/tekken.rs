//! Tekken v15 puts reserved IDs before ordinary byte ranks. Read the
//! checkpoint itself, including its split pattern and model settings.
use anyhow::{ensure, Context, Result};
use base64::Engine;
use serde::Deserialize;
use std::path::Path;

#[derive(Deserialize)]
struct Config {
    version: String,
    pattern: String,
    default_vocab_size: usize,
    default_num_special_tokens: usize,
}

#[derive(Deserialize)]
struct Rank {
    rank: usize,
    token_bytes: String,
}

#[derive(Deserialize)]
struct Special {
    rank: usize,
    token_str: String,
}

#[derive(Deserialize)]
struct Document {
    config: Config,
    vocab: Vec<Rank>,
    special_tokens: Vec<Special>,
    model_settings_builder: Settings,
}

#[derive(Clone, Debug, Deserialize)]
pub struct Settings {
    pub reasoning_effort: Effort,
    json_schema: Schema,
}

#[derive(Clone, Debug, Deserialize)]
pub struct Effort {
    r#type: String,
    accepts_none: bool,
    pub default: String,
    pub values: Vec<String>,
}

#[derive(Clone, Debug, Deserialize)]
struct Schema {
    r#type: String,
}

pub fn present(snapshot: &Path) -> bool {
    !snapshot.join("tokenizer.json").is_file() && snapshot.join("tekken.json").is_file()
}

fn read(snapshot: &Path) -> Result<Document> {
    let path = snapshot.join("tekken.json");
    let doc: Document =
        serde_json::from_slice(&std::fs::read(&path)?).with_context(|| format!("parse {}", path.display()))?;
    ensure!(
        doc.config.version == "v15",
        "unsupported Tekken version {}",
        doc.config.version
    );
    let settings = &doc.model_settings_builder;
    let effort = &settings.reasoning_effort;
    ensure!(
        effort.r#type == "enum"
            && effort.accepts_none
            && effort.values.contains(&effort.default)
            && settings.json_schema.r#type == "json_schema",
        "invalid Tekken v15 model_settings_builder"
    );
    Ok(doc)
}

pub(super) fn load(snapshot: &Path) -> Result<(tokenizers::Tokenizer, Settings)> {
    let Document {
        config,
        vocab,
        special_tokens,
        model_settings_builder,
    } = read(snapshot)?;
    let base = config.default_num_special_tokens;
    let size = config.default_vocab_size;
    ensure!(
        size <= u32::MAX as usize
            && size >= base
            && size - base >= 256
            && size - base <= vocab.len()
            && special_tokens.len() == base,
        "invalid Tekken vocabulary sizes"
    );
    let mut specials = Vec::with_capacity(base);
    for (id, token) in special_tokens.into_iter().enumerate() {
        ensure!(
            id == token.rank && !token.token_str.is_empty(),
            "invalid Tekken special token {id}"
        );
        specials.push((id, token.token_str));
    }
    for (id, expected) in [
        (1, "<s>"),
        (2, "</s>"),
        (3, "[INST]"),
        (4, "[/INST]"),
        (5, "[AVAILABLE_TOOLS]"),
        (6, "[/AVAILABLE_TOOLS]"),
        (7, "[TOOL_RESULTS]"),
        (8, "[/TOOL_RESULTS]"),
        (9, "[TOOL_CALLS]"),
        (10, "[IMG]"),
        (12, "[IMG_BREAK]"),
        (13, "[IMG_END]"),
        (17, "[SYSTEM_PROMPT]"),
        (18, "[/SYSTEM_PROMPT]"),
        (32, "[ARGS]"),
        (33, "[CALL_ID]"),
        (34, "[THINK]"),
        (35, "[/THINK]"),
        (36, "[MODEL_SETTINGS]"),
        (37, "[/MODEL_SETTINGS]"),
    ] {
        ensure!(
            specials.get(id).is_some_and(|(_, s)| s == expected),
            "Tekken v15 missing {expected} at {id}"
        );
    }
    let mut ranks = Vec::with_capacity(size - base);
    for (i, entry) in vocab.into_iter().take(size - base).enumerate() {
        let bytes = base64::engine::general_purpose::STANDARD
            .decode(entry.token_bytes)
            .with_context(|| format!("Tekken token bytes at rank {i}"))?;
        ensure!(
            i == entry.rank && !bytes.is_empty() && (i >= 256 || bytes == [i as u8]),
            "invalid Tekken byte rank {i}"
        );
        ranks.push(bytes);
    }
    let doc = super::tiktoken::build(&ranks, base, specials, &config.pattern);
    ensure!(
        doc["model"]["vocab"].as_object().is_some_and(|v| v.len() == size),
        "duplicate Tekken vocabulary entries"
    );
    let tokenizer = serde_json::from_value(doc).context("building Tekken v15 tokenizer")?;
    Ok((tokenizer, model_settings_builder))
}
