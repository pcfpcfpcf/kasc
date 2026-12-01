//! Builds a module's input vector `x = [embedding, schema fields...]` from a request, following
//! `kasc.abi.input_schema`. Field values come from the user message when it is a JSON object,
//! else from the `X-Kasc-Meta` header object. A missing or ill-typed field means the module does
//! not apply to this request.

use serde_json::{Map, Value};

use crate::kasc::{Encoding, InputSchema};

/// The parts of a request a schema can read.
pub struct RequestInput<'a> {
    pub user_text: &'a str,
    pub meta: Option<&'a Map<String, Value>>,
}

/// Text to embed plus the encoded schema columns that follow the embedding.
#[derive(Debug, PartialEq)]
pub struct ModuleInput {
    pub text: String,
    pub fields: Vec<f32>,
}

/// Why a request does not fit a module's schema; reported in `X-Kasc-Reason`.
pub type Unfit = String;

pub fn extract(schema: &InputSchema, request: &RequestInput) -> Result<ModuleInput, Unfit> {
    let message = serde_json::from_str::<Value>(request.user_text).ok();
    let message = message.as_ref().and_then(Value::as_object);
    let text = match (message, &schema.text_field) {
        (Some(object), Some(key)) => object
            .get(key)
            .and_then(Value::as_str)
            .ok_or_else(|| format!("user message is JSON but has no string field \"{key}\""))?
            .to_string(),
        _ => request.user_text.to_string(),
    };
    let mut fields = Vec::new();
    for spec in &schema.fields {
        let value = message
            .and_then(|m| m.get(&spec.name))
            .or_else(|| request.meta.and_then(|m| m.get(&spec.name)))
            .ok_or_else(|| format!("missing field \"{}\" (user message JSON or X-Kasc-Meta)", spec.name))?;
        encode(&spec.name, &spec.encoding, value, &mut fields)?;
    }
    Ok(ModuleInput { text, fields })
}

fn encode(name: &str, encoding: &Encoding, value: &Value, out: &mut Vec<f32>) -> Result<(), Unfit> {
    match encoding {
        Encoding::OneHot { values } => {
            let chosen = value.as_str().and_then(|v| values.iter().position(|allowed| allowed == v));
            let index = chosen.ok_or_else(|| format!("field \"{name}\": expected one of {}", values.join(", ")))?;
            out.extend((0..values.len()).map(|i| if i == index { 1.0 } else { 0.0 }));
        }
        Encoding::Number => {
            let number = value.as_f64().ok_or_else(|| format!("field \"{name}\": expected a number"))?;
            out.push(number as f32);
        }
    }
    Ok(())
}

pub fn assemble(embedding: &[f32], input: &ModuleInput) -> Vec<f32> {
    let mut x = Vec::with_capacity(embedding.len() + input.fields.len());
    x.extend_from_slice(embedding);
    x.extend_from_slice(&input.fields);
    x
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn schema() -> InputSchema {
        serde_json::from_value(json!({
            "text_field": "ticket",
            "fields": [
                {"name": "plan", "encoding": "one_hot", "values": ["FREE", "PRO", "ENTERPRISE"]},
                {"name": "count", "encoding": "number"},
            ],
        }))
        .unwrap()
    }

    #[test]
    fn json_user_message_supplies_text_and_fields() {
        let user_text = r#"{"ticket": "site is down", "plan": "PRO", "count": 3}"#;
        let input = extract(&schema(), &RequestInput { user_text, meta: None }).unwrap();
        assert_eq!(input, ModuleInput { text: "site is down".into(), fields: vec![0.0, 1.0, 0.0, 3.0] });
    }

    #[test]
    fn plain_text_message_takes_fields_from_meta_header() {
        let meta = json!({"plan": "ENTERPRISE", "count": 0});
        let request = RequestInput { user_text: "site is down", meta: meta.as_object() };
        let input = extract(&schema(), &request).unwrap();
        assert_eq!(input, ModuleInput { text: "site is down".into(), fields: vec![0.0, 0.0, 1.0, 0.0] });
    }

    #[test]
    fn missing_or_ill_typed_fields_are_unfit() {
        let missing = extract(&schema(), &RequestInput { user_text: "site is down", meta: None });
        assert_eq!(missing.unwrap_err(), "missing field \"plan\" (user message JSON or X-Kasc-Meta)");
        let meta = json!({"plan": "GOLD", "count": 1});
        let wrong = extract(&schema(), &RequestInput { user_text: "x", meta: meta.as_object() });
        assert_eq!(wrong.unwrap_err(), "field \"plan\": expected one of FREE, PRO, ENTERPRISE");
        let no_text = extract(&schema(), &RequestInput { user_text: r#"{"plan": "PRO", "count": 1}"#, meta: None });
        assert!(no_text.unwrap_err().contains("no string field \"ticket\""));
    }
}
