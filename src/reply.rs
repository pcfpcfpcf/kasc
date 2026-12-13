//! The answer an upstream reply gives, so a module can be compared with it (docs/V2_PROPOSAL.md
//! 8.2). Shadow, critical misses and canaries compare through a module's `Reading`. The compile
//! worker certifies under the same rule (scripts/kasc_reply.py), and both test suites read
//! tests/fixtures/replies.json.
//!
//! - `text` (the default): the answer is the reply, trimmed.
//! - `label`: the answer is one of the module's answers: the trimmed reply, or its last non-empty
//!   line, trimmed, when that is one of them. Any other reply gives no answer.

use serde::{Deserialize, Serialize};

use crate::kasc::Abi;

/// `kasc.abi.reply_format`; absent means `text`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum ReplyFormat {
    #[default]
    Text,
    Label,
}

/// How one module's answers are compared with upstream replies.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Reading {
    format: ReplyFormat,
    labels: Vec<String>,
}

impl Reading {
    pub fn new(format: ReplyFormat, labels: impl IntoIterator<Item = String>) -> Reading {
        Reading { format, labels: labels.into_iter().map(|l| l.trim().to_string()).collect() }
    }

    /// The module's reading: its format, and its answers (decision columns other than ABSTAIN).
    pub fn of(abi: &Abi) -> Reading {
        let answers = abi.output_columns.iter().take(abi.decision_columns).enumerate();
        Reading::new(abi.reply_format, answers.filter(|&(i, _)| i != abi.abstain_index).map(|(_, l)| l.clone()))
    }

    /// The answer `reply` gives, or `None`.
    pub fn answer<'a>(&self, reply: &'a str) -> Option<&'a str> {
        let text = reply.trim();
        if self.format == ReplyFormat::Text || self.is_label(text) {
            return Some(text);
        }
        text.lines().map(str::trim).rfind(|line| !line.is_empty()).filter(|line| self.is_label(line))
    }

    /// Whether the module's `answer` is the answer `reply` gives.
    pub fn agrees(&self, answer: &str, reply: &str) -> bool {
        self.answer(reply) == Some(answer.trim())
    }

    fn is_label(&self, text: &str) -> bool {
        self.labels.iter().any(|label| label == text)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::Value;

    const FIXTURE: &str = include_str!("../tests/fixtures/replies.json");

    #[test]
    fn every_fixture_case_reads_as_python_reads_it() {
        let fixture: Value = serde_json::from_str(FIXTURE).unwrap();
        let labels: Vec<String> =
            fixture["labels"].as_array().unwrap().iter().map(|l| l.as_str().unwrap().to_string()).collect();
        for (format, key) in [(ReplyFormat::Text, "text"), (ReplyFormat::Label, "label")] {
            let reading = Reading::new(format, labels.clone());
            for case in fixture["cases"].as_array().unwrap() {
                let reply = case["reply"].as_str().unwrap();
                assert_eq!(reading.answer(reply), case[key].as_str(), "{key} reading of {reply:?}");
            }
        }
    }

    #[test]
    fn a_label_route_agrees_with_a_wrapped_reply_and_a_text_route_does_not() {
        let labels = ["P0".to_string(), "P1".to_string()];
        let label = Reading::new(ReplyFormat::Label, labels.clone());
        assert!(label.agrees("P0", "Full outage → P0.\n\nP0"));
        assert!(!label.agrees("P1", "Full outage → P0.\n\nP0"));
        assert!(!label.agrees("P0", ""), "an empty reply (a refusal) agrees with nothing");
        let text = Reading::new(ReplyFormat::Text, labels);
        assert!(text.agrees("P0", "  P0\n"));
        assert!(!text.agrees("P0", "Full outage → P0.\n\nP0"));
    }
}
