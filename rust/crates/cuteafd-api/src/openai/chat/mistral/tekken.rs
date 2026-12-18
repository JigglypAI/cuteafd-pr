//! Native Tekken v15. Only the renderer inserts control tokens. Each
//! ordinary field is encoded in one piece, including any literal markers.
use super::MistralPromptOptions;
use crate::openai::chat::glm5::{prompt::thinking_switch, template::python_json};
use crate::openai::constraints::compile_schema;
use cuteafd_loader_io::{tokenizer::tekken::Settings, LiteralSpans};
use serde_json::{json, Value};
use std::collections::HashMap;

#[derive(Default, Debug)]
pub struct Rendered {
    pub text: String,
    pub literals: LiteralSpans,
}

impl Rendered {
    fn literal(&mut self, text: &str) {
        if text.is_empty() {
            return;
        }
        let start = self.text.len();
        self.text.push_str(text);
        // Adjacent text chunks are one BPE field. Control markers always
        // create a gap between independent fields.
        if let Some(last) = self.literals.last_mut().filter(|r| r.end == start) {
            last.end = self.text.len();
        } else {
            self.literals.push(start..self.text.len());
        }
    }

    fn wrapped(&mut self, open: &'static str, text: &str, close: &'static str) {
        self.text.push_str(open);
        self.literal(text);
        self.text.push_str(close);
    }

    fn assistant_text(&mut self, before: usize, text: &str) {
        // Separate text runs across messages, never within a chunked message
        // or at a thinking/tool boundary.
        if !text.is_empty() && self.text.len() == before && self.literals.last().is_some_and(|r| r.end == before) {
            self.literal("\n\n");
        }
        self.literal(text);
    }

    fn assistant(&mut self, message: &Value) -> Result<(), String> {
        let before = self.text.len();
        let reasoning = message["reasoning"].as_str();
        let content = message["reasoning_content"].as_str();
        if reasoning.is_some() && content.is_some() && reasoning != content {
            return Err("reasoning_content and reasoning must agree".into());
        }
        let flat = content.or(reasoning).filter(|s| !s.is_empty());
        if let Some(text) = flat {
            self.wrapped("[THINK]", text, "[/THINK]");
        }
        match &message["content"] {
            Value::Null => {}
            Value::String(text) => self.assistant_text(before, text),
            Value::Array(chunks) => {
                for chunk in chunks {
                    match chunk["type"].as_str() {
                        Some("thinking") if flat.is_some() => return Err("duplicate assistant reasoning".into()),
                        Some("thinking") => self.wrapped("[THINK]", field(chunk, "thinking")?, "[/THINK]"),
                        Some("text") => self.assistant_text(before, field(chunk, "text")?),
                        _ => return Err("unsupported assistant content".into()),
                    }
                }
            }
            _ => return Err("invalid assistant content".into()),
        }
        if before == self.text.len() && message["tool_calls"].as_array().is_none_or(Vec::is_empty) {
            return Err("empty assistant message".into());
        }
        Ok(())
    }

    fn calls(&mut self, calls: &[&Value], results: &[Value]) -> Result<(), String> {
        // v13+ pairs replies by ID and emits them in request order. The
        // reserved [CALL_ID] token is never emitted in either direction.
        let mut by_id = HashMap::new();
        for result in results {
            if result["role"] != "tool" || by_id.insert(field(result, "tool_call_id")?, result).is_some() {
                return Err("expected distinct tool replies".into());
            }
        }
        let mut ordered = Vec::with_capacity(calls.len());
        for call in calls {
            let id = field(call, "id")?;
            if id.is_empty() || id == "null" {
                return Err("invalid tool call ID".into());
            }
            ordered.push(by_id.remove(id).ok_or("duplicate or unmatched tool call ID")?);
            let function = &call["function"];
            self.text.push_str("[TOOL_CALLS]");
            self.literal(field(function, "name")?);
            self.text.push_str("[ARGS]");
            let args = &function["arguments"];
            let parsed = match args.as_str() {
                Some("") => json!({}),
                Some(text) => serde_json::from_str(text).unwrap_or_else(|_| args.clone()),
                None => args.clone(),
            };
            self.literal(&python_json(&parsed, false));
        }
        self.text.push_str("</s>");
        for result in ordered {
            self.wrapped("[TOOL_RESULTS]", &content(result)?, "[/TOOL_RESULTS]");
        }
        Ok(())
    }
}

fn field<'a>(obj: &'a Value, key: &str) -> Result<&'a str, String> {
    obj[key].as_str().ok_or_else(|| format!("{key} must be a string"))
}

fn content(message: &Value) -> Result<String, String> {
    match &message["content"] {
        Value::String(s) => Ok(s.clone()),
        Value::Array(chunks) => chunks
            .iter()
            .map(|chunk| {
                if chunk["type"] != "text" {
                    return Err("expected text content".into());
                }
                field(chunk, "text")
            })
            .collect(),
        _ => Err("expected message content".into()),
    }
}

fn any_json() -> Value {
    json!({"anyOf":[{"type":"object"},{"type":"array"}]})
}

/// The vendor keeps a non-strict schema as prompt guidance. Both the
/// grammar and completion validator enforce only the object/array shape.
pub fn grammar_override(format: Option<&Value>) -> Result<Option<Value>, String> {
    let Some(format) = format else { return Ok(None) };
    match field(format, "type")? {
        "json_object" => {}
        "json_schema" if format["json_schema"]["strict"] != true => {
            compile_schema(&format["json_schema"]["schema"]).map_err(|e| e.to_string())?;
        }
        _ => return Ok(None),
    }
    Ok(Some(
        json!({"type":"json_schema","json_schema":{"schema":any_json(),"strict":false}}),
    ))
}

fn available_tools(body: &Value, options: &MistralPromptOptions) -> Result<Vec<Value>, String> {
    let mut tools = vec![];
    if options.tool_names.is_empty() {
        return Ok(tools);
    }
    for tool in body["tools"].as_array().ok_or("tools must be an array")? {
        let f = &tool["function"];
        let name = field(f, "name")?;
        if options.tool_names.iter().any(|s| s == name) {
            let parameters = match &f["parameters"] {
                Value::Null => json!({}),
                value @ Value::Object(_) => value.clone(),
                _ => return Err("tool parameters must be an object".into()),
            };
            tools.push(json!({"type":"function","function":{"name":name,
                "description":f["description"].as_str().unwrap_or_default(),"parameters":parameters}}));
        }
    }
    Ok(tools)
}

pub fn effort(body: &Value, settings: &Settings) -> Result<String, String> {
    let allowed = &settings.reasoning_effort;
    // The checkpoint accepts JSON null as default, not the string "none".
    let effort = match &body["reasoning_effort"] {
        Value::Null => &allowed.default,
        Value::String(s) if allowed.values.contains(s) => s,
        _ => {
            return Err(format!(
                "Tekken reasoning_effort must be one of {}",
                allowed.values.join(", ")
            ))
        }
    };
    if thinking_switch(body)? == Some(false) || body["chat_template_kwargs"]["thinking"] == false {
        return Err("Tekken v15 does not support disabling thinking".into());
    }
    Ok(effort.clone())
}

// The shared protocol adapter has no developer role or thinking chunks.
// Only normalize its validation copy. The renderer uses the original request.
pub fn prepare_adapter(body: &mut Value) -> Result<(), String> {
    if let Some(object) = body.as_object_mut() {
        object.remove("reasoning_effort");
        object.remove("thinking");
        // The recipe requires "JSON" in the user's message. Tekken supplies
        // that instruction through [MODEL_SETTINGS] and the native grammar.
        if object
            .get("response_format")
            .is_some_and(|f| f["type"] == "json_object")
        {
            object.remove("response_format");
        }
    }
    let messages = body
        .get_mut("messages")
        .and_then(Value::as_array_mut)
        .ok_or("messages must be an array")?;
    for group in messages.chunk_by_mut(|a, b| a["role"] == "assistant" && b["role"] == "assistant") {
        if group[0]["role"] == "developer" {
            group[0]["role"] = json!("system");
        }
        if group[0]["role"] != "assistant" {
            continue;
        }
        // The adapter expects results immediately after each call batch.
        // Tekken groups adjacent assistant messages into one batch.
        let mut calls = vec![];
        for message in group.iter_mut() {
            if let Some(chunks) = message["content"].as_array_mut() {
                chunks.retain(|c| c["type"] != "thinking");
            }
            if message["content"].is_null() {
                message["content"] = json!("");
            }
            if let Some(value) = message.get_mut("tool_calls") {
                match value.take() {
                    Value::Null => {}
                    Value::Array(list) => calls.extend(list),
                    _ => return Err("tool_calls must be an array".into()),
                }
            }
        }
        if !calls.is_empty() {
            group.last_mut().unwrap()["tool_calls"] = Value::Array(calls);
        }
    }
    Ok(())
}

pub fn render(body: &Value, options: &MistralPromptOptions, settings: &Settings) -> Result<Rendered, String> {
    let effort = effort(body, settings)?;
    // Sort only setting keys. Nested JSON preserves the user's property order.
    let mut model = json!({});
    if let Some(format) = &options.response_format {
        match field(format, "type")? {
            "text" | "regex" => {}
            "json_object" => model["json_schema"] = any_json(),
            "json_schema" => {
                let schema = &format["json_schema"]["schema"];
                if !schema.is_object() {
                    return Err("response_format.json_schema.schema must be an object".into());
                }
                model["json_schema"] = schema.clone();
            }
            _ => return Err("unsupported response format".into()),
        }
    }
    model["reasoning_effort"] = Value::String(effort);
    let tools = Value::Array(available_tools(body, options)?);
    let mut out = Rendered {
        text: "<s>".into(),
        ..Default::default()
    };
    let mut first = true;
    let mut messages = body["messages"]
        .as_array()
        .ok_or("messages must be an array")?
        .as_slice();
    if messages.is_empty() || messages.last().is_some_and(|m| m["role"] == "assistant") {
        return Err("expected a nonempty conversation ending with user, system or tool".into());
    }
    while let Some((message, rest)) = messages.split_first() {
        messages = rest;
        match field(message, "role")? {
            "system" | "developer" => out.wrapped("[SYSTEM_PROMPT]", &content(message)?, "[/SYSTEM_PROMPT]"),
            "user" => {
                if first {
                    if tools.as_array().is_some_and(|t| !t.is_empty()) {
                        out.wrapped("[AVAILABLE_TOOLS]", &python_json(&tools, false), "[/AVAILABLE_TOOLS]");
                    }
                    out.wrapped("[MODEL_SETTINGS]", &python_json(&model, false), "[/MODEL_SETTINGS]");
                    first = false;
                }
                let mut text = content(message)?;
                while let Some((next, remaining)) = messages.split_first().filter(|(m, _)| m["role"] == "user") {
                    let more = content(next)?;
                    if !text.is_empty() && !more.is_empty() {
                        text.push_str("\n\n");
                    }
                    text.push_str(&more);
                    messages = remaining;
                }
                out.wrapped("[INST]", &text, "[/INST]");
            }
            "assistant" => {
                let mut calls = vec![];
                let mut current = message;
                loop {
                    out.assistant(current)?;
                    match &current["tool_calls"] {
                        Value::Null => {}
                        Value::Array(list) => calls.extend(list),
                        _ => return Err("tool_calls must be an array".into()),
                    }
                    let Some((next, rest)) = messages.split_first().filter(|(m, _)| m["role"] == "assistant") else {
                        break;
                    };
                    current = next;
                    messages = rest;
                }
                // Serving mode requires all replies, even at the end of history.
                let (results, remaining) = messages.split_at_checked(calls.len()).ok_or("missing tool replies")?;
                out.calls(&calls, results)?;
                if remaining
                    .first()
                    .is_some_and(|m| matches!(m["role"].as_str(), Some("system" | "developer")))
                {
                    return Err("unexpected system message after assistant or tool".into());
                }
                messages = remaining;
            }
            _ => return Err("unexpected message role or unmatched tool reply".into()),
        }
    }
    Ok(out)
}
