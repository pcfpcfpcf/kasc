//! Wire adapters for Seam 1: lift an Anthropic `/v1/messages` or OpenAI `/v1/chat/completions`
//! body into one `Conversation`, and render a reflex answer back as that protocol's JSON or SSE.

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
    pub content_type: &'static str,
    pub body: String,
}

const JSON_CONTENT_TYPE: &str = "application/json";
const SSE_CONTENT_TYPE: &str = "text/event-stream";
const ANTHROPIC_FORMAT_FIELD: &str = "output_format";
const OPENAI_FORMAT_FIELD: &str = "response_format";
const OPENAI_SYSTEM_ROLES: [&str; 2] = ["system", "developer"];

pub fn parse(protocol: Protocol, body: &[u8]) -> Result<Conversation, String> {
    let request: Value = serde_json::from_slice(body).map_err(|e| format!("body is not JSON: {e}"))?;
    let messages = request.get("messages").and_then(Value::as_array).ok_or("body has no messages array")?;
    let last_user_text = messages.last().filter(|m| m["role"] == "user").and_then(|m| text_of(&m["content"]));
    let (system, format_field) = match protocol {
        Protocol::Anthropic => (text_of(&request["system"]).unwrap_or_default(), ANTHROPIC_FORMAT_FIELD),
        Protocol::OpenAi => {
            let system_texts: Vec<String> = messages
                .iter()
                .filter(|m| m["role"].as_str().is_some_and(|role| OPENAI_SYSTEM_ROLES.contains(&role)))
                .filter_map(|m| text_of(&m["content"]))
                .collect();
            (system_texts.join("\n"), OPENAI_FORMAT_FIELD)
        }
    };
    Ok(Conversation {
        model: request["model"].as_str().unwrap_or_default().to_string(),
        stream: request["stream"].as_bool().unwrap_or(false),
        system,
        response_format: request.get(format_field).filter(|v| !v.is_null()).cloned(),
        user_text: last_user_text,
        messages: Value::Array(messages.clone()),
    })
}

/// A plain string, or an array of `{"type": "text", "text": ...}` blocks joined by newlines.
/// Any other block (image, tool result, ...) makes the content non-text.
fn text_of(content: &Value) -> Option<String> {
    match content {
        Value::String(text) => Some(text.clone()),
        Value::Array(blocks) => blocks
            .iter()
            .map(|block| (block["type"] == "text").then(|| block["text"].as_str()).flatten())
            .collect::<Option<Vec<_>>>()
            .map(|texts| texts.join("\n")),
        _ => None,
    }
}

pub fn render(protocol: Protocol, model: &str, answer: &str, stream: bool) -> Rendered {
    let id = response_id();
    match (protocol, stream) {
        (Protocol::Anthropic, false) => {
            json_body(anthropic_message(&id, model, json!([{"type": "text", "text": answer}]), "end_turn"))
        }
        (Protocol::Anthropic, true) => sse_body(anthropic_events(&id, model, answer)),
        (Protocol::OpenAi, false) => json_body(openai_completion(&id, model, answer)),
        (Protocol::OpenAi, true) => sse_body(openai_chunks(&id, model, answer)),
    }
}

fn json_body(value: Value) -> Rendered {
    Rendered { content_type: JSON_CONTENT_TYPE, body: value.to_string() }
}

fn sse_body(events: Vec<(Option<&'static str>, String)>) -> Rendered {
    let body = events
        .into_iter()
        .map(|(event, data)| match event {
            Some(name) => format!("event: {name}\ndata: {data}\n\n"),
            None => format!("data: {data}\n\n"),
        })
        .collect();
    Rendered { content_type: SSE_CONTENT_TYPE, body }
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
    fn openai_stream_ends_with_done() {
        let rendered = render(Protocol::OpenAi, "m", "P0_PAGE", true);
        let data: Vec<&str> = rendered.body.lines().filter_map(|l| l.strip_prefix("data: ")).collect();
        assert_eq!(data.len(), 4);
        assert_eq!(data[3], "[DONE]");
        let content: Value = serde_json::from_str(data[1]).unwrap();
        assert_eq!(content["choices"][0]["delta"]["content"], "P0_PAGE");
    }
}
