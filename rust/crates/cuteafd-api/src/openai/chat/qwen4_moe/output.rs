//! Original token IDs delimit reasoning and tools. An ordinary BPE sequence
//! spelling a delimiter is model text, even if decoded fragments look identical.
//!
//! Tool-call streaming is **per-parameter** (not per-token) and is selected by
//! the chosen tool's [`ToolGrammarOutcome`]:
//!
//! - **Buffered requests (`stream_args = false`, all tools):** Hold the entire
//!   call until `TOOL_CLOSE`, canonicalize with `parse_call`, and publish one
//!   [`OutputChunk::ToolCall`]. Length-cut incomplete calls stay absent.
//! - **Streamed, constrained declared-parameter calls (`stream_args = true` and
//!   [`ToolGrammarOutcome::Constrained`]):** Wait until `\r?\n<function=NAME>\r?\n`
//!   closes, verify the name is readable, permitted, allowed by `parallel`, and
//!   constrained, then start the shared [`ArgStream`] sequence (`ToolCallBegin`,
//!   `ToolCall { tool_name, "" }`, `ToolArgumentsDelta("{")`). At each complete
//!   `\r?\n</parameter>`, canonicalize the value with `parameter_value` and emit
//!   its canonical JSON `"key":value` delta (prefixed with `,` after the first
//!   parameter) while retaining canonical assembled arguments. Emit `"}"` only
//!   at valid call close (`</function>\r?\n` followed by `TOOL_CLOSE`).
//! - **Streamed, unconstrained, or grammar-fallback (`any_text`, including
//!   strict fallback) calls:** Hold the entire call until `TOOL_CLOSE` without
//!   emitting any begin/name/delta event before selecting the grammar branch.
//!   Preserve last-value-wins duplicate keys and raw-string/JSON coercion via
//!   `parse_call`; [`CompletionValidator`](crate::openai::tools::CompletionValidator)
//!   validates the completed call atomically before any delta leaves the API.
use super::Qwen4MoeEncoding;
use crate::openai::chat::glm5::{GlmStop, processor::TextParser};
use crate::openai::chat::stream_args::{ArgStream, name_is_readable};
use crate::openai::tools::ToolGrammarOutcome;
use anyhow::{Context, Result, bail};
use deepseek_recipe::stream::OutputChunk;
use indexmap::IndexMap;
use regex::Regex;
use serde_json::value::RawValue;
use std::collections::BTreeMap;
use std::sync::LazyLock;

const THINK_CLOSE: u32 = 248069;
pub(crate) const TOOL_OPEN: u32 = 248058;
pub(crate) const TOOL_CLOSE: u32 = 248059;

const FUNCTION_PREFIX: &str = "<function=";
const FUNCTION_END: &str = "</function>";
const PARAMETER_PREFIX: &str = "<parameter=";
const PARAMETER_END: &str = "\n</parameter>";

#[derive(Clone, Copy, PartialEq, Eq)]
enum Phase {
    Reasoning,
    Content,
    Call,
    AfterCall,
}

#[derive(Debug, Default)]
enum CallState {
    /// Accumulating bytes until `\r?\n<function=NAME>\r?\n` selects per-parameter
    /// streaming (`Streaming`) or atomic buffering until `TOOL_CLOSE` (`Hold`).
    #[default]
    Prefix,
    /// Buffered call: parsed atomically by `parse_call` at `TOOL_CLOSE`.
    Hold,
    /// Eligible constrained declared-parameter call: streams canonical JSON
    /// `"key":value` deltas at each complete `</parameter>` and `}` at `TOOL_CLOSE`.
    Streaming(StreamingCall),
}

#[derive(Debug)]
enum StreamStage {
    BetweenParams { saw_newline: bool },
    InParamValue { key: String, value_start: usize },
    AfterFunctionClose,
}

#[derive(Debug)]
struct StreamingCall {
    name: String,
    cursor: usize,
    stage: StreamStage,
    /// Canonical assembled arguments in emission order (matches buffered `parse_call`).
    args: IndexMap<String, Box<RawValue>>,
}

enum Newline {
    Found(usize),
    Pending,
    NoMatch,
}

fn consume_newline(s: &str) -> Newline {
    if s.starts_with('\n') {
        Newline::Found(1)
    } else if s.starts_with("\r\n") {
        Newline::Found(2)
    } else if s.is_empty() || s == "\r" {
        Newline::Pending
    } else {
        Newline::NoMatch
    }
}

static CALL: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"(?s)\A\r?\n<function=(.*?)>\r?\n(.*?)</function>\r?\n\z").unwrap()
});
static PARAM: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"(?s)(?:^|\r?\n)<parameter=(.*?)>\r?\n(.*?)\r?\n</parameter>").unwrap()
});

// Use raw JSON numbers so Python's arbitrary-size integers stay exact on the
// OpenAI wire. Object deserialization also gives Python's last-key-wins rule.
fn json_argument(raw: &RawValue, depth: usize) -> Result<Box<RawValue>> {
    if depth > 128 {
        bail!("tool argument exceeds supported JSON nesting");
    }
    let text = raw.get();
    let normalized = match text.as_bytes()[0] {
        b'{' => {
            let mut values: IndexMap<String, Box<RawValue>> = serde_json::from_str(text)?;
            for value in values.values_mut() {
                *value = json_argument(value, depth + 1)?;
            }
            serde_json::to_string(&values)?
        }
        b'[' => {
            let mut values: Vec<Box<RawValue>> = serde_json::from_str(text)?;
            for value in &mut values {
                *value = json_argument(value, depth + 1)?;
            }
            serde_json::to_string(&values)?
        }
        b'-' | b'0'..=b'9' if text.contains(['.', 'e', 'E']) => {
            let number: f64 = text.parse()?;
            if !number.is_finite() {
                bail!("nonfinite tool argument");
            }
            serde_json::to_string(&number)?
        }
        _ => return Ok(raw.to_owned()),
    };
    Ok(RawValue::from_string(normalized)?)
}

fn parameter_value(text: &str) -> Result<Box<RawValue>> {
    if let Ok(raw) = serde_json::from_str::<&RawValue>(text) {
        return json_argument(raw, 0);
    }
    // json.loads permits NaN and Infinity, including inside containers. Only
    // reject those when the surrounding input would actually parse as JSON.
    static PYTHON_NUMBER: LazyLock<Regex> =
        LazyLock::new(|| Regex::new(r#""(?:\\.|[^"\\])*"|-?Infinity|NaN"#).unwrap());
    if text.contains("NaN") || text.contains("Infinity") {
        let replaced = PYTHON_NUMBER.replace_all(text, |c: &regex::Captures<'_>| {
            if c[0].starts_with('"') {
                c[0].to_string()
            } else {
                "null".to_owned()
            }
        });
        if replaced != text && serde_json::from_str::<&RawValue>(&replaced).is_ok() {
            bail!("nonfinite tool argument");
        }
    }
    Ok(RawValue::from_string(serde_json::to_string(text)?)?)
}

fn parse_call(body: &str) -> Result<OutputChunk> {
    let captures = CALL
        .captures(body)
        .context("invalid tool-call function/parameter markup")?;
    let mut args = IndexMap::new();
    for parameter in PARAM.captures_iter(&captures[2]) {
        args.insert(parameter[1].to_owned(), parameter_value(&parameter[2])?);
    }
    Ok(OutputChunk::ToolCall {
        tool_name: captures[1].to_owned(),
        arguments: serde_json::to_string(&args)?,
    })
}

pub struct OutputParser {
    phase: Phase,
    decoder: cuteafd_loader::StreamingTokenDecoder,
    call: String,
    call_state: CallState,
    calls: usize,
    permitted_calls: Option<Vec<String>>,
    parallel: bool,
    stream_args: ArgStream,
    outcomes: BTreeMap<String, ToolGrammarOutcome>,
    stops: Vec<String>,
    visible: String,
    stopped: Option<GlmStop>,
    error: Option<String>,
}

impl OutputParser {
    pub fn new(encoding: &Qwen4MoeEncoding, thinking: bool, stops: Vec<String>) -> Self {
        Self {
            phase: if thinking {
                Phase::Reasoning
            } else {
                Phase::Content
            },
            decoder: encoding.tokenizer.stream_decoder(false),
            call: String::new(),
            call_state: CallState::Prefix,
            calls: 0,
            permitted_calls: None,
            parallel: true,
            stream_args: ArgStream::new(false),
            outcomes: BTreeMap::new(),
            stops: stops.into_iter().filter(|s| !s.is_empty()).collect(),
            visible: String::new(),
            stopped: None,
            error: None,
        }
    }

    pub fn with_tools(mut self, names: Vec<String>, parallel: bool) -> Self {
        self.permitted_calls = Some(names);
        self.parallel = parallel;
        self
    }

    /// Enable per-parameter streaming on streamed requests, keyed by the
    /// per-tool [`ToolGrammarOutcome`] decided during constraint construction.
    /// Only tools classified [`ToolGrammarOutcome::Constrained`] stream
    /// incrementally at each `</parameter>`; unconstrained, fallback
    /// (`any_text`), undeclared, and buffered calls are held until `TOOL_CLOSE`.
    pub(in crate::openai) fn with_stream_args(
        mut self,
        stream_args: bool,
        outcomes: BTreeMap<String, ToolGrammarOutcome>,
    ) -> Self {
        self.stream_args = ArgStream::new(stream_args);
        self.outcomes = outcomes;
        self
    }

    fn content(&mut self, text: &str, flush: bool, output: &mut Vec<OutputChunk>) {
        self.visible.push_str(text);
        let end = if let Some((idx, stop)) = self
            .stops
            .iter()
            .filter_map(|s| self.visible.find(s).map(|i| (i, s)))
            .min_by_key(|(i, _)| *i)
        {
            self.stopped = Some(GlmStop::Sequence(stop.clone()));
            idx
        } else if flush {
            self.visible.len()
        } else {
            let keep = self
                .stops
                .iter()
                .flat_map(|s| s.char_indices().skip(1).map(|(n, _)| &s[..n]))
                .filter(|prefix| self.visible.ends_with(prefix))
                .map(str::len)
                .max()
                .unwrap_or(0);
            self.visible.len() - keep
        };
        if end > 0 {
            output.push(OutputChunk::Raw {
                content: self.visible.drain(..end).collect(),
            });
        }
        if self.stopped.is_some() {
            self.visible.clear();
        }
    }

    fn step_prefix(&mut self, output: &mut Vec<OutputChunk>) -> Result<bool> {
        if !self.stream_args.enabled() || (!self.parallel && self.calls > 0) {
            self.call_state = CallState::Hold;
            return Ok(false);
        }
        let s = self.call.as_str();
        let after_nl = match consume_newline(s) {
            Newline::Found(n) => &s[n..],
            Newline::Pending => return Ok(false),
            Newline::NoMatch => {
                self.call_state = CallState::Hold;
                return Ok(false);
            }
        };
        let prefix_offset = s.len() - after_nl.len();
        let Some(after_open) = after_nl.strip_prefix(FUNCTION_PREFIX) else {
            if FUNCTION_PREFIX.starts_with(after_nl) {
                return Ok(false);
            }
            self.call_state = CallState::Hold;
            return Ok(false);
        };
        let Some(gt) = after_open.find('>') else {
            if after_open.contains(['<', '\r', '\n']) {
                self.call_state = CallState::Hold;
            }
            return Ok(false);
        };
        let name = &after_open[..gt];
        let after_gt = &after_open[gt + 1..];
        let header_end = match consume_newline(after_gt) {
            Newline::Found(n) => prefix_offset + FUNCTION_PREFIX.len() + gt + 1 + n,
            Newline::Pending => return Ok(false),
            Newline::NoMatch => {
                self.call_state = CallState::Hold;
                return Ok(false);
            }
        };
        let name = name.to_owned();
        let permitted = self
            .permitted_calls
            .as_ref()
            .is_none_or(|names| names.iter().any(|allowed| allowed == &name));
        let constrained = self.outcomes.get(&name) == Some(&ToolGrammarOutcome::Constrained);
        if !name_is_readable(&name, None) || name.contains('\r') || !permitted || !constrained {
            self.call_state = CallState::Hold;
            return Ok(false);
        }
        self.stream_args.begin(output);
        self.stream_args.call(&name, output);
        self.stream_args.delta("{", output);
        self.call_state = CallState::Streaming(StreamingCall {
            name,
            cursor: header_end,
            stage: StreamStage::BetweenParams { saw_newline: true },
            args: IndexMap::new(),
        });
        Ok(true)
    }

    fn step_streaming(&mut self, output: &mut Vec<OutputChunk>) -> Result<bool> {
        let CallState::Streaming(streaming) = &mut self.call_state else {
            return Ok(false);
        };
        let rest = &self.call[streaming.cursor..];
        match &mut streaming.stage {
            StreamStage::BetweenParams { saw_newline } => {
                if rest.is_empty() || rest == "\r" {
                    return Ok(false);
                }
                if let Newline::Found(n) = consume_newline(rest) {
                    streaming.cursor += n;
                    *saw_newline = true;
                    return Ok(true);
                }
                if let Some(after_end) = rest.strip_prefix(FUNCTION_END) {
                    return match consume_newline(after_end) {
                        Newline::Found(n) => {
                            streaming.cursor += FUNCTION_END.len() + n;
                            streaming.stage = StreamStage::AfterFunctionClose;
                            Ok(true)
                        }
                        Newline::Pending => Ok(false),
                        Newline::NoMatch => bail!("invalid tool-call function/parameter markup"),
                    };
                }
                if *saw_newline {
                    if let Some(after_param) = rest.strip_prefix(PARAMETER_PREFIX) {
                        let Some(gt) = after_param.find('>') else {
                            if after_param.contains(['\r', '\n']) {
                                bail!("invalid tool-call function/parameter markup");
                            }
                            return Ok(false);
                        };
                        let key = &after_param[..gt];
                        if key.contains(['\r', '\n']) {
                            bail!("invalid tool-call function/parameter markup");
                        }
                        let after_gt = &after_param[gt + 1..];
                        return match consume_newline(after_gt) {
                            Newline::Found(n) => {
                                let key = key.to_owned();
                                streaming.cursor += PARAMETER_PREFIX.len() + gt + 1 + n;
                                let value_start = streaming.cursor;
                                streaming.stage = StreamStage::InParamValue { key, value_start };
                                Ok(true)
                            }
                            Newline::Pending => Ok(false),
                            Newline::NoMatch => {
                                bail!("invalid tool-call function/parameter markup")
                            }
                        };
                    }
                }
                if FUNCTION_END.starts_with(rest)
                    || (*saw_newline && PARAMETER_PREFIX.starts_with(rest))
                {
                    return Ok(false);
                }
                bail!("invalid tool-call function/parameter markup");
            }
            StreamStage::InParamValue { key, value_start } => {
                let slice = &self.call[*value_start..];
                let Some(pos) = slice.find(PARAMETER_END) else {
                    return Ok(false);
                };
                let val_end = if pos > 0 && slice.as_bytes()[pos - 1] == b'\r' {
                    pos - 1
                } else {
                    pos
                };
                let raw_value = &slice[..val_end];
                let canonical = parameter_value(raw_value)?;
                if streaming.args.contains_key(key) {
                    bail!(
                        "duplicate parameter `{key}` in constrained Qwen4 tool call `{}`",
                        streaming.name
                    );
                }
                let key_json = serde_json::to_string(key)?;
                let piece = if streaming.args.is_empty() {
                    format!("{key_json}:{}", canonical.get())
                } else {
                    format!(",{key_json}:{}", canonical.get())
                };
                self.stream_args.delta(&piece, output);
                let key = std::mem::take(key);
                streaming.args.insert(key, canonical);
                streaming.cursor = *value_start + pos + PARAMETER_END.len();
                streaming.stage = StreamStage::BetweenParams { saw_newline: false };
                Ok(true)
            }
            StreamStage::AfterFunctionClose => {
                if !rest.is_empty() {
                    bail!("invalid tool-call function/parameter markup");
                }
                Ok(false)
            }
        }
    }

    fn advance_call(&mut self, output: &mut Vec<OutputChunk>) -> Result<()> {
        loop {
            let progressed = match self.call_state {
                CallState::Prefix => self.step_prefix(output)?,
                CallState::Hold => false,
                CallState::Streaming(_) => self.step_streaming(output)?,
            };
            if !progressed {
                return Ok(());
            }
        }
    }

    fn part(&mut self, text: &str, flush: bool, output: &mut Vec<OutputChunk>) -> Result<()> {
        match self.phase {
            Phase::Content => self.content(text, flush, output),
            Phase::Reasoning if !text.is_empty() => output.push(OutputChunk::Reasoning {
                content: text.to_owned(),
            }),
            Phase::Call => {
                if !text.is_empty() {
                    self.call.push_str(text);
                    self.advance_call(output)?;
                }
            }
            _ => {}
        }
        Ok(())
    }

    fn flush(&mut self, output: &mut Vec<OutputChunk>) -> Result<()> {
        let tail = self.decoder.finish()?.unwrap_or_default();
        self.part(&tail, true, output)
    }

    fn end(&mut self, output: &mut Vec<OutputChunk>) -> Result<()> {
        if self.phase == Phase::Call {
            bail!("incomplete assistant block: missing </tool_call> control ID");
        }
        self.flush(output)?;
        match self.phase {
            Phase::Reasoning => bail!("incomplete assistant block: missing </think> control ID"),
            Phase::Call => unreachable!(),
            _ => Ok(()),
        }
    }

    fn consume(&mut self, id: u32) -> Result<Vec<OutputChunk>> {
        let mut out = Vec::new();
        if self.stopped.is_some() || self.error.is_some() {
            return Ok(out);
        }
        match (self.phase, id) {
            (_, 248046 | 248044) => {
                self.end(&mut out)?;
                if self.stopped.is_none() {
                    self.stopped = Some(GlmStop::Marker("EOS".into()));
                }
            }
            (Phase::Reasoning, THINK_CLOSE) => {
                self.flush(&mut out)?;
                self.phase = Phase::Content;
            }
            (Phase::Content | Phase::AfterCall, TOOL_OPEN) => {
                self.flush(&mut out)?;
                if self.stopped.is_some() {
                    return Ok(out);
                }
                self.call.clear();
                self.call_state = CallState::Prefix;
                self.phase = Phase::Call;
            }
            (Phase::Call, TOOL_CLOSE) => {
                self.flush(&mut out)?;
                match std::mem::take(&mut self.call_state) {
                    CallState::Streaming(streaming) => {
                        if !matches!(streaming.stage, StreamStage::AfterFunctionClose)
                            || streaming.cursor != self.call.len()
                        {
                            bail!("invalid tool-call function/parameter markup");
                        }
                        debug_assert_eq!(
                            serde_json::to_string(&streaming.args).ok(),
                            parse_call(&self.call).ok().and_then(|chunk| match chunk {
                                OutputChunk::ToolCall {
                                    tool_name,
                                    arguments,
                                } if tool_name == streaming.name => Some(arguments),
                                _ => None,
                            })
                        );
                        self.stream_args.delta("}", &mut out);
                    }
                    CallState::Prefix | CallState::Hold => {
                        let call = parse_call(&self.call)?;
                        if let OutputChunk::ToolCall { tool_name, .. } = &call {
                            if self
                                .permitted_calls
                                .as_ref()
                                .is_some_and(|names| !names.contains(tool_name))
                            {
                                bail!("undeclared Qwen4 tool: {tool_name}");
                            }
                            if !self.parallel && self.calls > 0 {
                                bail!("parallel_tool_calls=false");
                            }
                        }
                        out.push(call);
                    }
                }
                self.call.clear();
                self.calls += 1;
                self.phase = Phase::AfterCall;
            }
            // The official parser searches only for another real opening ID after a call.
            (Phase::AfterCall, _) => {}
            _ => {
                if let Some(piece) = self.decoder.step(id)? {
                    self.part(&piece, false, &mut out)?;
                }
            }
        }
        Ok(out)
    }
}

impl TextParser for OutputParser {
    fn push(&mut self, _: &str) -> Vec<OutputChunk> {
        self.error = Some("Qwen4 MoE parser requires original generated token IDs".into());
        Vec::new()
    }
    fn push_token(&mut self, id: u32) -> Option<Vec<OutputChunk>> {
        Some(self.consume(id).unwrap_or_else(|error| {
            self.error = Some(error.to_string());
            Vec::new()
        }))
    }
    fn finish_length(&mut self) -> Vec<OutputChunk> {
        // A generation budget may expire at any token. Flush visible bytes and
        // reasoning, and discard the remaining unclosed portion of any open call.
        let mut output = Vec::new();
        if self.error.is_some() {
            return output;
        }
        if self.phase == Phase::Call {
            if matches!(self.call_state, CallState::Streaming(_)) {
                self.calls += 1;
            }
            self.call.clear();
            self.call_state = CallState::Prefix;
            let _ = self.decoder.finish();
            return output;
        }
        if let Err(error) = self.flush(&mut output) {
            self.error = Some(error.to_string());
        }
        output
    }

    fn finish(&mut self) -> Vec<OutputChunk> {
        let mut out = Vec::new();
        if self.stopped.is_none() && self.error.is_none() {
            if let Err(error) = self.end(&mut out) {
                self.error = Some(error.to_string());
            }
        }
        out
    }
    fn stop(&self) -> Option<&GlmStop> {
        self.stopped.as_ref()
    }
    fn tool_calls(&self) -> usize {
        self.calls
    }
    fn error(&self) -> Option<String> {
        self.error.clone()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn python_json_arguments() {
        assert_eq!(
            parameter_value("NaN in prose").unwrap().get(),
            r#""NaN in prose""#
        );
        assert_eq!(parameter_value(r#"["NaN"]"#).unwrap().get(), r#"["NaN"]"#);
        assert!(parameter_value(r#"{"n":-Infinity}"#).is_err());
        assert!(parameter_value("1e999").is_err());
        let ordered = r#"{"b":1,"a":2,"b":3}"#;
        assert_eq!(parameter_value(ordered).unwrap().get(), r#"{"b":3,"a":2}"#);
        let nested = format!("{}1{}", "[".repeat(130), "]".repeat(130));
        assert!(parameter_value(&nested).unwrap_err().to_string().contains("nesting"));
        let input = r#"{"n":0,"n":[18446744073709551615123]}"#;
        assert_eq!(
            parameter_value(input).unwrap().get(),
            r#"{"n":[18446744073709551615123]}"#
        );
    }

    fn bytes(s: &str) -> Vec<u32> {
        s.bytes().map(u32::from).collect()
    }

    fn call_ids(body: &str, closed: bool) -> Vec<u32> {
        let mut ids = vec![TOOL_OPEN];
        ids.extend(bytes(body));
        if closed {
            ids.push(TOOL_CLOSE);
        }
        ids
    }

    fn assembled_calls(chunks: &[OutputChunk]) -> Vec<(String, String)> {
        let mut calls: Vec<(String, String)> = Vec::new();
        for chunk in chunks {
            match chunk {
                OutputChunk::ToolCallBegin => {}
                OutputChunk::ToolCall {
                    tool_name,
                    arguments,
                } => calls.push((tool_name.clone(), arguments.clone())),
                OutputChunk::ToolArgumentsDelta { content } => {
                    calls
                        .last_mut()
                        .expect("delta follows ToolCall")
                        .1
                        .push_str(content);
                }
                _ => {}
            }
        }
        calls
    }

    fn run_parser(
        enc: &Qwen4MoeEncoding,
        ids: &[u32],
        tools: Vec<&str>,
        parallel: bool,
        stream_args: bool,
        outcomes: BTreeMap<String, ToolGrammarOutcome>,
        length_finish: bool,
    ) -> (Vec<OutputChunk>, usize, Option<String>) {
        let mut parser = OutputParser::new(enc, false, vec![])
            .with_tools(tools.into_iter().map(str::to_owned).collect(), parallel)
            .with_stream_args(stream_args, outcomes);
        let mut chunks = Vec::new();
        for &id in ids {
            chunks.extend(parser.push_token(id).unwrap());
            if parser.error().is_some() || parser.stop().is_some() {
                break;
            }
        }
        if parser.error().is_none() {
            if length_finish {
                chunks.extend(parser.finish_length());
            } else {
                chunks.extend(parser.finish());
            }
        }
        (chunks, parser.tool_calls(), parser.error())
    }

    #[test]
    fn per_parameter_streaming_emits_at_parameter_close_and_matches_buffered_byte_for_byte() {
        let enc = super::super::fixtures::encoding();
        let outcomes = BTreeMap::from([
            ("weather".to_owned(), ToolGrammarOutcome::Constrained),
            ("ping".to_owned(), ToolGrammarOutcome::Constrained),
        ]);

        // 1. Multi-parameter call: verify exact per-parameter emission cadence (not per-token)
        //    and exact byte parity with buffered mode across escaped text, Unicode, literal
        //    `</parameter>` inside a JSON string, large arbitrary-precision integers, floats,
        //    nested duplicate keys, and CRLF line endings.
        for nl in ["\n", "\r\n"] {
            let header = format!("{nl}<function=weather>{nl}");
            let p1 = format!(
                "<parameter=city>{nl}\"台北\\n</parameter>\\t\\\"ok\\\"\"{nl}</parameter>"
            );
            let p2 = format!("{nl}<parameter=big>{nl}9007199254740993123456789{nl}</parameter>");
            let p3 = format!(
                "{nl}<parameter=meta>{nl}{{\"b\":1,\"a\":[1.00,true,null],\"b\":2}}{nl}</parameter>"
            );
            let close_fn = format!("{nl}</function>{nl}");
            let full_body = format!("{header}{p1}{p2}{p3}{close_fn}");
            let ids = call_ids(&full_body, true);

            let (buffered, b_calls, b_err) = run_parser(
                &enc,
                &ids,
                vec!["weather", "ping"],
                true,
                false,
                outcomes.clone(),
                false,
            );
            assert_eq!(b_err, None);
            assert_eq!(b_calls, 1);

            let mut parser = OutputParser::new(&enc, false, vec![])
                .with_tools(vec!["weather".into(), "ping".into()], true)
                .with_stream_args(true, outcomes.clone());
            let mut streamed = Vec::new();

            // TOOL_OPEN emits nothing.
            assert!(parser.push_token(TOOL_OPEN).unwrap().is_empty());

            // Header bytes emit nothing until the closing newline of `<function=weather>\r?\n`.
            let header_ids = bytes(&header);
            for &id in &header_ids[..header_ids.len() - 1] {
                assert!(parser.push_token(id).unwrap().is_empty());
            }
            let open_chunks = parser.push_token(*header_ids.last().unwrap()).unwrap();
            assert_eq!(
                open_chunks,
                vec![
                    OutputChunk::ToolCallBegin,
                    OutputChunk::ToolCall {
                        tool_name: "weather".into(),
                        arguments: String::new(),
                    },
                    OutputChunk::ToolArgumentsDelta {
                        content: "{".into(),
                    },
                ]
            );
            streamed.extend(open_chunks);

            // Parameter 1 emits NOTHING mid-value; emits canonical JSON only on `>` of `</parameter>`.
            let p1_ids = bytes(&p1);
            for &id in &p1_ids[..p1_ids.len() - 1] {
                assert!(
                    parser.push_token(id).unwrap().is_empty(),
                    "mid-parameter token must not emit per-token delta"
                );
            }
            let p1_chunks = parser.push_token(*p1_ids.last().unwrap()).unwrap();
            assert_eq!(
                p1_chunks,
                vec![OutputChunk::ToolArgumentsDelta {
                    content: r#""city":"台北\n</parameter>\t\"ok\"""#.into(),
                }]
            );
            streamed.extend(p1_chunks);

            // Parameter 2 emits `,` separator + exact large integer digits at `</parameter>`.
            let p2_ids = bytes(&p2);
            for &id in &p2_ids[..p2_ids.len() - 1] {
                assert!(parser.push_token(id).unwrap().is_empty());
            }
            let p2_chunks = parser.push_token(*p2_ids.last().unwrap()).unwrap();
            assert_eq!(
                p2_chunks,
                vec![OutputChunk::ToolArgumentsDelta {
                    content: r#","big":9007199254740993123456789"#.into(),
                }]
            );
            streamed.extend(p2_chunks);

            // Parameter 3 normalizes nested duplicate keys and float formatting.
            let p3_ids = bytes(&p3);
            for &id in &p3_ids[..p3_ids.len() - 1] {
                assert!(parser.push_token(id).unwrap().is_empty());
            }
            let p3_chunks = parser.push_token(*p3_ids.last().unwrap()).unwrap();
            assert_eq!(
                p3_chunks,
                vec![OutputChunk::ToolArgumentsDelta {
                    content: r#","meta":{"b":2,"a":[1.0,true,null]}"#.into(),
                }]
            );
            streamed.extend(p3_chunks);

            // `</function>\r?\n` holds `}` until `TOOL_CLOSE` verifies the native close ID.
            for id in bytes(&close_fn) {
                assert!(parser.push_token(id).unwrap().is_empty());
            }
            let close_chunks = parser.push_token(TOOL_CLOSE).unwrap();
            assert_eq!(
                close_chunks,
                vec![OutputChunk::ToolArgumentsDelta {
                    content: "}".into(),
                }]
            );
            streamed.extend(close_chunks);
            streamed.extend(parser.finish());
            assert_eq!(parser.error(), None);
            assert_eq!(parser.tool_calls(), 1);
            assert_eq!(
                assembled_calls(&streamed),
                assembled_calls(&buffered),
                "streamed and buffered arguments must be byte-identical (nl={nl:?})"
            );
        }

        // 2. Zero-parameter constrained call (`{}`).
        let zero_ids = call_ids("\n<function=ping>\n</function>\n", true);
        let (buffered, _, b_err) = run_parser(
            &enc,
            &zero_ids,
            vec!["ping"],
            true,
            false,
            outcomes.clone(),
            false,
        );
        let (streamed, s_calls, s_err) =
            run_parser(&enc, &zero_ids, vec!["ping"], true, true, outcomes, false);
        assert_eq!(b_err, None);
        assert_eq!(s_err, None);
        assert_eq!(s_calls, 1);
        assert_eq!(assembled_calls(&streamed), vec![("ping".into(), "{}".into())]);
        assert_eq!(assembled_calls(&streamed), assembled_calls(&buffered));
    }

    #[test]
    fn unconstrained_fallback_undeclared_and_non_parallel_calls_hold_atomically() {
        let enc = super::super::fixtures::encoding();
        let body = concat!(
            "\n<function=fb>\n",
            "<parameter=x>\nfirst\n</parameter>\n",
            "<parameter=x>\nsecond\n</parameter>\n",
            "</function>\n"
        );
        let ids = call_ids(body, true);

        // Both Unconstrained and Fallback hold until TOOL_CLOSE and preserve last-value-wins + raw string.
        for outcome in [ToolGrammarOutcome::Unconstrained, ToolGrammarOutcome::Fallback] {
            let outcomes = BTreeMap::from([("fb".to_owned(), outcome)]);
            let mut parser = OutputParser::new(&enc, false, vec![])
                .with_tools(vec!["fb".into()], true)
                .with_stream_args(true, outcomes);
            for &id in &ids[..ids.len() - 1] {
                assert!(
                    parser.push_token(id).unwrap().is_empty(),
                    "{outcome:?} must not emit begin/name/delta before TOOL_CLOSE"
                );
            }
            let out = parser.push_token(TOOL_CLOSE).unwrap();
            assert_eq!(
                out,
                vec![OutputChunk::ToolCall {
                    tool_name: "fb".into(),
                    arguments: r#"{"x":"second"}"#.into(),
                }]
            );
            assert_eq!(parser.error(), None);
            assert_eq!(parser.tool_calls(), 1);
        }

        // Undeclared or unreadable names emit zero chunks before rejecting at TOOL_CLOSE.
        let constrained = BTreeMap::from([("weather".to_owned(), ToolGrammarOutcome::Constrained)]);
        for (bad_body, expected_err) in [
            (
                "\n<function=other>\n<parameter=x>\n1\n</parameter>\n</function>\n",
                "undeclared Qwen4 tool",
            ),
            (
                "\n<function=>\n<parameter=x>\n1\n</parameter>\n</function>\n",
                "undeclared Qwen4 tool",
            ),
            (
                "\n<function=wea<ther>\n<parameter=x>\n1\n</parameter>\n</function>\n",
                "undeclared Qwen4 tool",
            ),
            (
                "\n<function=wea\nther>\n<parameter=x>\n1\n</parameter>\n</function>\n",
                "undeclared Qwen4 tool",
            ),
            ("garbage without function tag", "invalid tool-call"),
        ] {
            let ids = call_ids(bad_body, true);
            let (chunks, calls, err) = run_parser(
                &enc,
                &ids,
                vec!["weather"],
                true,
                true,
                constrained.clone(),
                false,
            );
            assert!(
                chunks.is_empty(),
                "rejected call `{bad_body:?}` leaked chunks: {chunks:?}"
            );
            assert_eq!(calls, 0);
            assert!(
                err.as_deref().is_some_and(|e| e.contains(expected_err)),
                "unexpected error for `{bad_body:?}`: {err:?}"
            );
        }

        // Disallowed second call under parallel=false emits zero chunks for Call 1 before failing.
        let mut two = call_ids("\n<function=weather>\n<parameter=city>\n\"Taipei\"\n</parameter>\n</function>\n", true);
        two.extend(call_ids("\n<function=weather>\n<parameter=city>\n\"Oslo\"\n</parameter>\n</function>\n", true));
        let (chunks, calls, err) =
            run_parser(&enc, &two, vec!["weather"], false, true, constrained, false);
        assert_eq!(calls, 1);
        assert_eq!(
            assembled_calls(&chunks),
            vec![("weather".into(), r#"{"city":"Taipei"}"#.into())],
            "disallowed Call 1 must leak zero deltas"
        );
        assert!(err.unwrap().contains("parallel_tool_calls=false"));
    }

    #[test]
    fn constrained_streaming_rejects_malformed_control_sequences_duplicates_and_nonfinite_numbers() {
        let enc = super::super::fixtures::encoding();
        let outcomes = BTreeMap::from([("weather".to_owned(), ToolGrammarOutcome::Constrained)]);
        let nested = format!("{}1{}", "[".repeat(130), "]".repeat(130));
        let cases = vec![
            (
                "duplicate-key",
                call_ids(
                    "\n<function=weather>\n<parameter=x>\n1\n</parameter>\n<parameter=x>\n2\n</parameter>\n</function>\n",
                    true,
                ),
                "duplicate parameter",
            ),
            (
                "missing-function-close",
                call_ids("\n<function=weather>\n<parameter=x>\n1\n</parameter>\n", true),
                "invalid tool-call",
            ),
            (
                "missing-parameter-close",
                call_ids("\n<function=weather>\n<parameter=x>\n1", true),
                "invalid tool-call",
            ),
            (
                "missing-newline-between-params",
                call_ids(
                    "\n<function=weather>\n<parameter=a>\n1\n</parameter><parameter=b>\n2\n</parameter>\n</function>\n",
                    true,
                ),
                "invalid tool-call",
            ),
            (
                "stray-text-between-params",
                call_ids(
                    "\n<function=weather>\n<parameter=a>\n1\n</parameter>\nSTRAY\n</function>\n",
                    true,
                ),
                "invalid tool-call",
            ),
            (
                "trailing-bytes-after-function-close",
                call_ids("\n<function=weather>\n</function>\nextra", true),
                "invalid tool-call",
            ),
            (
                "nonfinite-overflow",
                call_ids("\n<function=weather>\n<parameter=x>\n1e999\n</parameter>\n</function>\n", true),
                "nonfinite",
            ),
            (
                "nonfinite-nan",
                call_ids("\n<function=weather>\n<parameter=x>\nNaN\n</parameter>\n</function>\n", true),
                "nonfinite",
            ),
            (
                "nonfinite-nested-inf",
                call_ids(
                    "\n<function=weather>\n<parameter=x>\n{\"n\":-Infinity}\n</parameter>\n</function>\n",
                    true,
                ),
                "nonfinite",
            ),
            (
                "excessive-nesting",
                call_ids(
                    &format!("\n<function=weather>\n<parameter=x>\n{nested}\n</parameter>\n</function>\n"),
                    true,
                ),
                "nesting",
            ),
            (
                "eos-before-tool-close",
                {
                    let mut ids = call_ids(
                        "\n<function=weather>\n<parameter=x>\n1\n</parameter>\n</function>\n",
                        false,
                    );
                    ids.push(248046);
                    ids
                },
                "missing </tool_call> control ID",
            ),
        ];

        for (label, ids, expected_err) in cases {
            let (chunks, _, err) = run_parser(
                &enc,
                &ids,
                vec!["weather"],
                true,
                true,
                outcomes.clone(),
                false,
            );
            assert!(
                err.as_deref().is_some_and(|e| e.contains(expected_err)),
                "{label}: expected `{expected_err}`, got {err:?}"
            );
            // None of these malformed/invalid calls may emit the closing brace `}`.
            for (_, args) in assembled_calls(&chunks) {
                assert!(
                    serde_json::from_str::<serde_json::Value>(&args).is_err(),
                    "{label}: malformed streamed call emitted complete JSON `{args}`"
                );
            }
        }
    }

    #[test]
    fn finish_length_handles_truncation_at_every_stage_for_constrained_and_held_calls() {
        let enc = super::super::fixtures::encoding();
        let outcomes = BTreeMap::from([
            ("weather".to_owned(), ToolGrammarOutcome::Constrained),
            ("fb".to_owned(), ToolGrammarOutcome::Fallback),
        ]);

        // Cut before `<function=weather>\n` closes -> 0 chunks, 0 calls.
        let cut_header = call_ids("\n<function=wea", false);
        let (chunks, calls, err) = run_parser(
            &enc,
            &cut_header,
            vec!["weather"],
            true,
            true,
            outcomes.clone(),
            true,
        );
        assert_eq!(err, None);
        assert!(chunks.is_empty());
        assert_eq!(calls, 0);

        // Cut between parameters -> first parameter streamed without `}`, no error.
        let cut_between = call_ids("\n<function=weather>\n<parameter=city>\n\"Taipei\"\n</parameter>\n", false);
        let (chunks, calls, err) = run_parser(
            &enc,
            &cut_between,
            vec!["weather"],
            true,
            true,
            outcomes.clone(),
            true,
        );
        assert_eq!(err, None);
        assert_eq!(calls, 1);
        assert_eq!(
            assembled_calls(&chunks),
            vec![("weather".into(), r#"{"city":"Taipei""#.into())]
        );

        // Cut inside param 2 value (including mid-UTF-8 byte of '台') -> only param 1 streamed, no error.
        let mut cut_value = call_ids(
            "\n<function=weather>\n<parameter=city>\n\"Taipei\"\n</parameter>\n<parameter=note>\n\"",
            false,
        );
        cut_value.push(u32::from("台".as_bytes()[0]));
        let (chunks, calls, err) = run_parser(
            &enc,
            &cut_value,
            vec!["weather"],
            true,
            true,
            outcomes.clone(),
            true,
        );
        assert_eq!(err, None);
        assert_eq!(calls, 1);
        assert_eq!(
            assembled_calls(&chunks),
            vec![("weather".into(), r#"{"city":"Taipei""#.into())]
        );

        // Cut after `</function>\n` before `TOOL_CLOSE` -> no `}`, no error.
        let cut_before_close = call_ids(
            "\n<function=weather>\n<parameter=city>\n\"Taipei\"\n</parameter>\n</function>\n",
            false,
        );
        let (chunks, calls, err) = run_parser(
            &enc,
            &cut_before_close,
            vec!["weather"],
            true,
            true,
            outcomes.clone(),
            true,
        );
        assert_eq!(err, None);
        assert_eq!(calls, 1);
        assert_eq!(
            assembled_calls(&chunks),
            vec![("weather".into(), r#"{"city":"Taipei""#.into())]
        );

        // Fallback and buffered calls truncated before TOOL_CLOSE emit zero chunks.
        for (stream_args, name) in [(true, "fb"), (false, "weather")] {
            let cut_held = call_ids(
                &format!("\n<function={name}>\n<parameter=x>\n\"ok\"\n</parameter>\n</function>\n"),
                false,
            );
            let (chunks, calls, err) = run_parser(
                &enc,
                &cut_held,
                vec!["weather", "fb"],
                true,
                stream_args,
                outcomes.clone(),
                true,
            );
            assert_eq!(err, None);
            assert!(chunks.is_empty());
            assert_eq!(calls, 0);
        }
    }
}
