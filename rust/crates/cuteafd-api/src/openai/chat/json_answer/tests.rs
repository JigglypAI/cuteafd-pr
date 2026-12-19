use super::*;
use crate::openai::chat::{deepseek, ergo, ernie55_flash, qwen4, step5};
use deepseek_recipe::stream::state_machine::{ParsingOptions, ReasoningStage};
use deepseek_recipe_core::tools::ToolDefinition;
use serde_json::json;

fn tools() -> Option<Vec<ToolDefinition>> {
    Some(vec![ToolDefinition { name: "refresh".into(), description: None,
        parameters: json!({"type":"object","properties":{},"additionalProperties":false}), strict: None }])
}

fn check<P: TextParser>(close: &'static str, call: &str, make: impl Fn(bool) -> P) {
    let quoted = json!({"a":"x\\","b":format!("台北 \" {call} {close}")}).to_string();
    let scalar = json!(call).to_string();
    let spaced = format!("\n\n{call}");
    for answer in [quoted.as_str(), &scalar, call, &spaced] {
        let wire = format!("plan{close}{answer}");
        for stream in [false, true] {
            for pieces in [vec![wire.as_str()], wire.char_indices().map(|(at, c)| &wire[at..at+c.len_utf8()]).collect()] {
                let mut parser = JsonAnswer::new(make(stream), true, Some(close), &[]);
                let mut chunks: Vec<_> = pieces.into_iter().flat_map(|s| parser.push(s)).collect();
                chunks.extend(parser.finish());
                assert_eq!(parser.error(), None, "{wire}");
                assert_eq!(parser.stop(), None, "{wire}");
                let (mut reasoning, mut raw, mut names) = (String::new(), String::new(), Vec::new());
                for chunk in chunks {
                    match chunk {
                        OutputChunk::Reasoning { content } => reasoning.push_str(&content),
                        OutputChunk::Raw { content } => raw.push_str(&content),
                        OutputChunk::ToolCall { tool_name, .. } => names.push(tool_name),
                        _ => assert_eq!(answer.trim_start(), call, "{wire}"),
                    }
                }
                assert_eq!(reasoning, "plan", "{wire}");
                if answer.trim_start() == call {
                    assert_eq!(names, ["refresh"], "{wire}");
                    assert_eq!(parser.tool_calls(), 1);
                } else {
                    assert_eq!(raw, answer, "{wire}");
                    assert!(names.is_empty());
                    assert_eq!(parser.tool_calls(), 0);
                }
            }
        }
    }
}

#[test]
fn quoted_examples_and_real_calls_in_text_dialects() {
    let xml = "<tool_call>\n<function=refresh>\n</function>\n</tool_call>";
    // LFM3 aliases the Qwen parser, Step-5 supplies its own turn markers.
    check("</think>", xml, |stream| qwen4::QwenOutputParser::with_stream_args(
        qwen4::QwenParserOptions { thinking: true, tools: tools(), ..Default::default() }, stream));
    check("</think>", xml, |stream| step5::Step5OutputParser::with_stream_args(
        step5::Step5ParserOptions { tools: tools(), ..Default::default() }, stream));
    check(ergo::THINK_CLOSE, r#"<ctrl3>{"name":"refresh","arguments":{}}<ctrl4>"#, |stream|
        ergo::ErgoOutputParser::with_stream_args(
            ergo::ErgoParserOptions { thinking: true, tools: tools(), ..Default::default() }, stream));
    check(ernie55_flash::THINK_END, "<ernie:tool_call>\n<invoke name=\"refresh\"></invoke>\n</ernie:tool_call>", |stream|
        ernie55_flash::ErnieOutputParser::with_stream_args(
            ernie55_flash::ErnieParserOptions { thinking: true, tools: tools(), ..Default::default() }, stream).unwrap());
    for parse_json_output in [false, true] {
        check("</think>", "<｜DSML｜ calls>\n<｜DSML｜ invoke name=\"refresh\">\n</｜DSML｜ invoke>\n</｜DSML｜ calls>", |stream|
            deepseek::parser::DeepseekOutputParser::with_stream_args(ParsingOptions {
                reasoning_initial_stage: Some(ReasoningStage::Start), parse_json_output, ..Default::default()
            }, stream));
    }
}

#[test]
fn qwen_without_tools_honors_client_stops_in_json_at_every_split() {
    let text = r#"{"a":"<tool_call>🛑stop</tool_call>"}"#;
    for cut in text.char_indices().map(|(at, _)| at).chain([text.len()]) {
        let mut parser = JsonAnswer::new(qwen4::QwenOutputParser::new(Default::default()),
            true, None, &["🛑stop".into()]);
        let mut chunks = parser.push(&text[..cut]);
        chunks.extend(parser.push(&text[cut..]));
        chunks.extend(parser.finish());
        let raw: String = chunks.into_iter().map(|chunk| match chunk {
            OutputChunk::Raw { content } => content, _ => panic!("unexpected control"),
        }).collect();
        assert_eq!(raw, r#"{"a":"<tool_call>"#);
        assert_eq!(parser.stop(), Some(&GlmStop::Sequence("🛑stop".into())));
    }
}

#[test]
fn qwen_still_stops_at_unquoted_turn_marker() {
    let answer = r#"{"a":"x\\","b":"\"<|im_end|>"}"#;
    let wire = format!("{answer}<|im_end|>ignored");
    for cut in wire.char_indices().map(|(at, _)| at).chain([wire.len()]) {
        let mut parser = JsonAnswer::new(qwen4::QwenOutputParser::new(Default::default()), true, None, &[]);
        let mut chunks = parser.push(&wire[..cut]);
        chunks.extend(parser.push(&wire[cut..]));
        chunks.extend(parser.finish());
        let raw: String = chunks.into_iter().map(|chunk| match chunk {
            OutputChunk::Raw { content } => content, _ => panic!("unexpected control"),
        }).collect();
        assert_eq!(raw, answer);
        assert_eq!(parser.stop(), Some(&GlmStop::Marker("<|im_end|>".into())));
    }
}
