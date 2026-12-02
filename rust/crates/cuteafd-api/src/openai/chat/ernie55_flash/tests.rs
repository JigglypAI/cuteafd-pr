use super::*;
use serde_json::json;
use crate::openai::{ModelEncoding, ModelProfile, NativeLimits, build};

fn goldens() -> Value { serde_json::from_str(include_str!("fixtures/goldens.json")).unwrap() }

fn body(case: &Value) -> Value {
    let mut body = json!({"model":"ernie-test", "messages":case["messages"]});
    body.as_object_mut().unwrap().extend(case["options"].as_object().unwrap().clone());
    body
}

#[test]
fn official_ernie_render_and_source_segments() {
    for case in goldens()["cases"].as_array().unwrap() {
        let body = body(case);
        let segments = render_segments(&body, &thinking(&body).unwrap()).unwrap();
        assert_eq!(segments.text(), case["prompt"].as_str().unwrap(), "{}", case["name"]);
        // The pinned renderer's control/source distinction is part of the
        // protocol, not just its flattened string.
        // The official training renderer also keeps assistant-mask boundaries;
        // inference coalesces those when the origin trust bit is identical.
        let mut expected = Segments::default();
        for segment in case["segments"].as_array().unwrap() {
            expected.append(segment["text"].as_str().unwrap(), segment["control"].as_bool().unwrap());
        }
        assert_eq!(segments.0, expected.0, "{}", case["name"]);
    }
}

#[test]
fn official_ernie_generated_text_all_split_boundaries() {
    for case in goldens()["outputs"].as_array().unwrap() {
        let text = case["text"].as_str().unwrap();
        for split in (0..=text.len()).filter(|&i| text.is_char_boundary(i)) {
            let mut parser = ErnieOutputParser::new(case["thinking"].as_bool().unwrap(), vec![]);
            let chunks = parser.push(&text[..split]).into_iter()
                .chain(parser.push(&text[split..])).chain(parser.finish());
            let (mut reasoning, mut answer) = (String::new(), String::new());
            for chunk in chunks {
                match chunk {
                    OutputChunk::Reasoning { content } => reasoning.push_str(&content),
                    OutputChunk::Raw { content } => answer.push_str(&content),
                    _ => panic!("unexpected text parser output"),
                }
            }
            assert_eq!(reasoning, case["reasoning"].as_str().unwrap(), "{} at {split}", case["name"]);
            assert_eq!(answer, case["content"].as_str().unwrap(), "{} at {split}", case["name"]);
            assert_eq!(parser.stop().is_some(), case["complete"].as_bool().unwrap());
            assert!(parser.error().is_none(), "{} at {split}", case["name"]);
        }
    }
}

#[test]
fn ernie_refuses_unqualified_surfaces_and_stops_only_on_answer() {
    for unsupported in [
        json!({"tools":[{"type":"function","function":{"name":"a"}}]}),
        json!({"response_format":{"type":"json_object"}}),
        json!({"chat_template_kwargs":{"unsupported":true}}),
        json!({"messages":[{"role":"user","content":[{"type":"image_url","image_url":{"url":"x"}}]}]}),
        json!({"messages":[{"role":"tool","content":"data"}]}),
    ] {
        let mut body = json!({"messages":[{"role":"user","content":"A"}]});
        body.as_object_mut().unwrap().extend(unsupported.as_object().unwrap().clone());
        assert!(validate_text_request(&body).is_err());
    }
    let mut parser = ErnieOutputParser::new(true, vec!["STOP".into()]);
    assert_eq!(parser.push("STOP</ernie:think>answerST").len(), 2);
    assert!(parser.stop().is_none());
    assert!(parser.push("OPtail").is_empty());
    assert!(matches!(parser.stop(), Some(GlmStop::Sequence(s)) if s == "STOP"));
    let mut parser = ErnieOutputParser::new(false, vec![]);
    parser.push("<ernie:tool_call>");
    assert!(parser.error().is_some());
}

/// Actual official checkpoint token identity, including injected marker
/// spellings in caller text. No model weights, GPU, or runtime Python.
#[test]
#[ignore = "requires the installed pinned ERNIE tokenizer/chat snapshot"]
fn installed_ernie_official_token_ids_match_api_build() -> Result<()> {
    let snapshot = std::path::PathBuf::from(std::env::var("CUTEAFD_SNAPSHOT")?);
    let encoding = Arc::new(ErnieEncoding::from_snapshot(&snapshot)?);
    let profile = ModelProfile::new("ernie-test", ModelEncoding::Ernie55Flash(encoding.clone())).with_tokenizer(&snapshot)?;
    let cases = goldens();
    assert_eq!(json!(encoding.eos_token_ids()), cases["eos"]);
    for case in cases["cases"].as_array().unwrap() {
        let body = body(case);
        let built = build(&profile, NativeLimits::default(), &axum::http::HeaderMap::new(), body)
            .map_err(|e| anyhow::anyhow!("{}: {:?}", case["name"], e))?;
        assert_eq!(built.prompt(), case["prompt"].as_str().unwrap(), "{}", case["name"]);
        let ids = cuteafd_loader::encode_tokenizer_prompt(&snapshot, built.prompt(), &built.literal_spans)?;
        assert_eq!(json!(ids), case["ids"], "{}", case["name"]);
        assert_eq!(json!(built.stop_token_ids), cases["eos"]);
        assert!(built.constraint.is_none() && !built.has_media());
    }
    Ok(())
}
