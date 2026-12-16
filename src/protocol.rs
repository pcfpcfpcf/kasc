//! Wire adapters for Seam 1: lift an Anthropic `/v1/messages` or OpenAI `/v1/chat/completions`
//! body into one `Conversation`, render a reflex answer back as that protocol's JSON or SSE, and
//! read the reply text out of an upstream response for the trace log.

use std::collections::BTreeMap;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

use serde::Serialize;
use serde_json::{json, Value};

#[derive(Debug, Clone, Copy, PartialEq, Serialize)]
#[serde(rename_all = "lowercase")]
pub enum Protocol {
    Anthropic,
    OpenAi,
}

/// What kascd needs from a chat request, whichever protocol it came in.
#[derive(Debug, PartialEq)]
pub struct Conversation {
    pub model: String,
    pub stream: bool,
    pub system: String,
    pub response_format: Option<Value>,
    /// Text of the last message if it is a user message made only of text; `None` otherwise.
    pub user_text: Option<String>,
    pub messages: Value,
}

pub struct Rendered {
    /// The response id inside the body; kascd also sends it as `X-Kasc-Id`.
    pub id: String,
    pub content_type: &'static str,
    pub body: String,
}

const JSON_CONTENT_TYPE: &str = "application/json";
const SSE_CONTENT_TYPE: &str = "text/event-stream";
/// Anthropic's structured-output format: `output_config.format`, or `output_format` from clients
/// written for the beta.
const ANTHROPIC_FORMAT_FIELDS: [&str; 2] = ["/output_config/format", "/output_format"];
const OPENAI_FORMAT_FIELDS: [&str; 1] = ["/response_format"];
const OPENAI_SYSTEM_ROLES: [&str; 2] = ["system", "developer"];

pub fn parse(protocol: Protocol, body: &[u8]) -> Result<Conversation, String> {
    let request: Value = serde_json::from_slice(body).map_err(|e| format!("body is not JSON: {e}"))?;
    let messages = request.get("messages").and_then(Value::as_array).ok_or("body has no messages array")?;
    let last_user_text = messages.last().filter(|m| m["role"] == "user").and_then(|m| text_of(&m["content"]));
    let (system, format_fields) = match protocol {
        Protocol::Anthropic => (text_of(&request["system"]).unwrap_or_default(), &ANTHROPIC_FORMAT_FIELDS[..]),
        Protocol::OpenAi => {
            let system_texts: Vec<String> = messages
                .iter()
                .filter(|m| m["role"].as_str().is_some_and(|role| OPENAI_SYSTEM_ROLES.contains(&role)))
                .filter_map(|m| text_of(&m["content"]))
                .collect();
            (system_texts.join("\n"), &OPENAI_FORMAT_FIELDS[..])
        }
    };
    Ok(Conversation {
        model: request["model"].as_str().unwrap_or_default().to_string(),
        stream: request["stream"].as_bool().unwrap_or(false),
        system,
        response_format: format_fields.iter().find_map(|f| request.pointer(f).filter(|v| !v.is_null())).cloned(),
        user_text: last_user_text,
        messages: Value::Array(messages.clone()),
    })
}

/// A plain string, or an array of `{"type": "text", "text": ...}` blocks joined by newlines.
/// Any other block (image, tool result, ...) makes the content non-text.
fn text_of(content: &Value) -> Option<String> {
    match content {
        Value::String(text) => Some(text.clone()),
        Value::Array(blocks) => blocks.iter().map(text_block).collect::<Option<Vec<_>>>().map(|texts| texts.join("\n")),
        _ => None,
    }
}

/// The assistant's reply text in an upstream response body: an Anthropic message's text blocks
/// or OpenAI's first choice, read from JSON or reassembled from SSE deltas. `None` when the body
/// carries no reply text (an error, a tool call only).
pub fn reply_text(protocol: Protocol, body: &str, event_stream: bool) -> Option<String> {
    if !event_stream {
        let response: Value = serde_json::from_str(body).ok()?;
        return match protocol {
            Protocol::Anthropic => {
                let texts: Vec<&str> = response["content"].as_array()?.iter().filter_map(text_block).collect();
                (!texts.is_empty()).then(|| texts.join("\n"))
            }
            Protocol::OpenAi => response["choices"][0]["message"]["content"].as_str().map(str::to_string),
        };
    }
    let events = body
        .lines()
        .filter_map(|line| line.strip_prefix("data:"))
        .filter_map(|data| serde_json::from_str::<Value>(data.trim_start()).ok());
    match protocol {
        Protocol::Anthropic => {
            let mut blocks: BTreeMap<u64, String> = BTreeMap::new();
            for event in events {
                let Some(index) = event["index"].as_u64() else { continue };
                let text = match event["type"].as_str() {
                    Some("content_block_start") => text_block(&event["content_block"]),
                    Some("content_block_delta") if event["delta"]["type"] == "text_delta" => {
                        event["delta"]["text"].as_str()
                    }
                    _ => None,
                };
                if let Some(text) = text {
                    blocks.entry(index).or_default().push_str(text);
                }
            }
            (!blocks.is_empty()).then(|| blocks.into_values().collect::<Vec<_>>().join("\n"))
        }
        Protocol::OpenAi => {
            let mut reply: Option<String> = None;
            for event in events {
                let first_choice = event["choices"].as_array().and_then(|c| c.iter().find(|c| c["index"] == 0));
                if let Some(text) = first_choice.and_then(|c| c["delta"]["content"].as_str()) {
                    reply.get_or_insert_default().push_str(text);
                }
            }
            reply
        }
    }
}

fn text_block(block: &Value) -> Option<&str> {
    (block["type"] == "text").then(|| block["text"].as_str()).flatten()
}

pub fn render(protocol: Protocol, model: &str, answer: &str, stream: bool) -> Rendered {
    let id = response_id();
    match (protocol, stream) {
        (Protocol::Anthropic, false) => {
            json_body(id.clone(), anthropic_message(&id, model, json!([{"type": "text", "text": answer}]), "end_turn"))
        }
        (Protocol::Anthropic, true) => sse_body(id.clone(), anthropic_events(&id, model, answer)),
        (Protocol::OpenAi, false) => json_body(id.clone(), openai_completion(&id, model, answer)),
        (Protocol::OpenAi, true) => sse_body(id.clone(), openai_chunks(&id, model, answer)),
    }
}

fn json_body(id: String, value: Value) -> Rendered {
    Rendered { id, content_type: JSON_CONTENT_TYPE, body: value.to_string() }
}

fn sse_body(id: String, events: Vec<(Option<&'static str>, String)>) -> Rendered {
    let body = events
        .into_iter()
        .map(|(event, data)| match event {
            Some(name) => format!("event: {name}\ndata: {data}\n\n"),
            None => format!("data: {data}\n\n"),
        })
        .collect();
    Rendered { id, content_type: SSE_CONTENT_TYPE, body }
}

/// No upstream tokens were spent on a reflex answer, so usage reports zero.
fn anthropic_message(id: &str, model: &str, content: Value, stop_reason: impl Serialize) -> Value {
    json!({
        "id": id, "type": "message", "role": "assistant", "content": content, "model": model,
        "stop_reason": stop_reason, "stop_sequence": null,
        "usage": {"input_tokens": 0, "output_tokens": 0},
    })
}

fn anthropic_events(id: &str, model: &str, answer: &str) -> Vec<(Option<&'static str>, String)> {
    let event = |name: &'static str, data: Value| (Some(name), data.to_string());
    vec![
        event(
            "message_start",
            json!({"type": "message_start", "message": anthropic_message(id, model, json!([]), Value::Null)}),
        ),
        event(
            "content_block_start",
            json!({"type": "content_block_start", "index": 0, "content_block": {"type": "text", "text": ""}}),
        ),
        event(
            "content_block_delta",
            json!({"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": answer}}),
        ),
        event("content_block_stop", json!({"type": "content_block_stop", "index": 0})),
        event(
            "message_delta",
            json!({"type": "message_delta", "delta": {"stop_reason": "end_turn", "stop_sequence": null}, "usage": {"output_tokens": 0}}),
        ),
        event("message_stop", json!({"type": "message_stop"})),
    ]
}

fn openai_completion(id: &str, model: &str, answer: &str) -> Value {
    json!({
        "id": id, "object": "chat.completion", "created": unix_seconds(), "model": model,
        "choices": [{"index": 0, "message": {"role": "assistant", "content": answer}, "finish_reason": "stop"}],
        "usage": {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0},
    })
}

fn openai_chunks(id: &str, model: &str, answer: &str) -> Vec<(Option<&'static str>, String)> {
    let created = unix_seconds();
    let chunk = |delta: Value, finish_reason: Value| {
        let choice = json!({"index": 0, "delta": delta, "finish_reason": finish_reason});
        let data = json!({"id": id, "object": "chat.completion.chunk", "created": created, "model": model, "choices": [choice]});
        (None, data.to_string())
    };
    vec![
        chunk(json!({"role": "assistant", "content": ""}), Value::Null),
        chunk(json!({"content": answer}), Value::Null),
        chunk(json!({}), json!("stop")),
        (None, "[DONE]".to_string()),
    ]
}

fn unix_seconds() -> u64 {
    SystemTime::now().duration_since(UNIX_EPOCH).map(|d| d.as_secs()).unwrap_or_default()
}

/// Unique within the process and sortable by time: `kasc_<unix nanos hex><sequence hex>`.
fn response_id() -> String {
    static SEQUENCE: AtomicU64 = AtomicU64::new(0);
    let nanos = SystemTime::now().duration_since(UNIX_EPOCH).map(|d| d.as_nanos()).unwrap_or_default();
    format!("kasc_{nanos:x}{:04x}", SEQUENCE.fetch_add(1, Ordering::Relaxed) & 0xffff)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn anthropic_system_and_content_blocks_are_flattened() {
        let body = json!({
            "model": "claude-x", "stream": true,
            "system": [{"type": "text", "text": "Be terse."}, {"type": "text", "text": "Classify."}],
            "messages": [{"role": "user", "content": [{"type": "text", "text": "site down"}]}],
        });
        let conversation = parse(Protocol::Anthropic, body.to_string().as_bytes()).unwrap();
        assert_eq!(conversation.system, "Be terse.\nClassify.");
        assert_eq!(conversation.user_text.as_deref(), Some("site down"));
        assert!(conversation.stream);

        let string_form = json!({"system": "Classify.", "messages": [{"role": "user", "content": "site down"}]});
        let conversation = parse(Protocol::Anthropic, string_form.to_string().as_bytes()).unwrap();
        assert_eq!((conversation.system.as_str(), conversation.user_text.as_deref()), ("Classify.", Some("site down")));
    }

    #[test]
    fn anthropic_structured_outputs_are_read_from_output_config() {
        let schema = json!({"type": "json_schema", "schema": {"type": "object"}});
        let current = json!({"output_config": {"effort": "low", "format": schema}, "messages": [{"role": "user", "content": "x"}]});
        assert_eq!(
            parse(Protocol::Anthropic, current.to_string().as_bytes()).unwrap().response_format,
            Some(schema.clone())
        );
        let beta = json!({"output_format": schema, "messages": [{"role": "user", "content": "x"}]});
        assert_eq!(parse(Protocol::Anthropic, beta.to_string().as_bytes()).unwrap().response_format, Some(schema));
        let effort_only = json!({"output_config": {"effort": "low"}, "messages": [{"role": "user", "content": "x"}]});
        assert_eq!(parse(Protocol::Anthropic, effort_only.to_string().as_bytes()).unwrap().response_format, None);
    }

    #[test]
    fn tool_results_and_assistant_turns_are_not_user_text() {
        let tool = json!({"messages": [{"role": "user", "content": [{"type": "tool_result", "tool_use_id": "t", "content": "ok"}]}]});
        assert_eq!(parse(Protocol::Anthropic, tool.to_string().as_bytes()).unwrap().user_text, None);
        let assistant_last =
            json!({"messages": [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "yo"}]});
        assert_eq!(parse(Protocol::OpenAi, assistant_last.to_string().as_bytes()).unwrap().user_text, None);
    }

    #[test]
    fn openai_system_messages_and_response_format_are_read() {
        let body = json!({
            "model": "gpt-x", "response_format": {"type": "json_object"},
            "messages": [{"role": "system", "content": "Classify."}, {"role": "user", "content": [{"type": "text", "text": "site down"}]}],
        });
        let conversation = parse(Protocol::OpenAi, body.to_string().as_bytes()).unwrap();
        assert_eq!(conversation.system, "Classify.");
        assert_eq!(conversation.response_format, Some(json!({"type": "json_object"})));
        assert_eq!(conversation.user_text.as_deref(), Some("site down"));
    }

    #[test]
    fn anthropic_stream_is_the_documented_event_sequence() {
        let rendered = render(Protocol::Anthropic, "m", "P1_URGENT", true);
        assert_eq!(rendered.content_type, SSE_CONTENT_TYPE);
        let names: Vec<&str> = rendered.body.lines().filter_map(|l| l.strip_prefix("event: ")).collect();
        assert_eq!(
            names,
            [
                "message_start",
                "content_block_start",
                "content_block_delta",
                "content_block_stop",
                "message_delta",
                "message_stop"
            ]
        );
        assert!(rendered.body.contains(r#""delta":{"text":"P1_URGENT","type":"text_delta"}"#));
    }

    #[test]
    fn reply_text_is_read_from_json_bodies() {
        let anthropic = json!({"content": [{"type": "text", "text": "billing"}, {"type": "tool_use", "id": "t"}]});
        assert_eq!(reply_text(Protocol::Anthropic, &anthropic.to_string(), false).as_deref(), Some("billing"));
        let openai = json!({"choices": [{"index": 0, "message": {"role": "assistant", "content": "lights"}}]});
        assert_eq!(reply_text(Protocol::OpenAi, &openai.to_string(), false).as_deref(), Some("lights"));
        let error = json!({"type": "error", "error": {"type": "overloaded_error", "message": "busy"}});
        assert_eq!(reply_text(Protocol::Anthropic, &error.to_string(), false), None);
        let tool_only = json!({"content": [{"type": "tool_use", "id": "t", "name": "x", "input": {}}]});
        assert_eq!(reply_text(Protocol::Anthropic, &tool_only.to_string(), false), None);
    }

    /// Upstream SSE as the APIs send it: CRLF, several deltas, interleaved non-text events.
    #[test]
    fn reply_text_is_reassembled_from_sse_deltas() {
        let anthropic = [
            r#"event: message_start"#,
            r#"data: {"type":"message_start","message":{"content":[]}}"#,
            r#"data: {"type":"content_block_start","index":0,"content_block":{"type":"text","text":""}}"#,
            r#"event: ping"#,
            r#"data: {"type":"ping"}"#,
            r#"data: {"type":"content_block_delta","index":0,"delta":{"type":"text_delta","text":"def quick"}}"#,
            r#"data: {"type":"content_block_delta","index":0,"delta":{"type":"text_delta","text":"sort(xs)"}}"#,
            r#"data: {"type":"content_block_start","index":1,"content_block":{"type":"tool_use","id":"t"}}"#,
            r#"data: {"type":"content_block_delta","index":1,"delta":{"type":"input_json_delta","partial_json":"{}"}}"#,
            r#"data: {"type":"message_stop"}"#,
        ]
        .join("\r\n\r\n");
        assert_eq!(reply_text(Protocol::Anthropic, &anthropic, true).as_deref(), Some("def quicksort(xs)"));

        let openai = [
            r#"data: {"choices":[{"index":0,"delta":{"role":"assistant","content":""}}]}"#,
            r#"data: {"choices":[{"index":0,"delta":{"content":"thermo"}}]}"#,
            r#"data: {"choices":[{"index":0,"delta":{"content":"stat"}}]}"#,
            r#"data: {"choices":[{"index":0,"delta":{},"finish_reason":"stop"}]}"#,
            "data: [DONE]",
        ]
        .join("\n\n");
        assert_eq!(reply_text(Protocol::OpenAi, &openai, true).as_deref(), Some("thermostat"));
        let tool_call = r#"data: {"choices":[{"index":0,"delta":{"tool_calls":[{"index":0}]}}]}"#;
        assert_eq!(reply_text(Protocol::OpenAi, tool_call, true), None);
    }

    #[test]
    fn openai_stream_ends_with_done() {
        let rendered = render(Protocol::OpenAi, "m", "P0_PAGE", true);
        let data: Vec<&str> = rendered.body.lines().filter_map(|l| l.strip_prefix("data: ")).collect();
        assert_eq!(data.len(), 4);
        assert_eq!(data[3], "[DONE]");
        let content: Value = serde_json::from_str(data[1]).unwrap();
        assert_eq!(content["choices"][0]["delta"]["content"], "P0_PAGE");
    }
}
