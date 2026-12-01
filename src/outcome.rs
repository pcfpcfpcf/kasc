//! `X-Kasc-Outcome`: clients tell kascd whether a local answer worked.
//!
//! Every HIT carries `X-Kasc-Id`. A later request with `X-Kasc-Outcome: fail; id=<that id>`
//! (or `pass`) is credited to the module and input fingerprint that produced the answer. The
//! ledger remembers the newest `LEDGER_CAPACITY` ids; each id counts once.

use std::collections::{HashMap, VecDeque};
use std::sync::Mutex;

pub const LEDGER_CAPACITY: usize = 65_536;
pub const OUTCOME_HEADER: &str = "x-kasc-outcome";
pub const ID_HEADER: &str = "x-kasc-id";

/// Who answered a HIT, and on what input.
#[derive(Debug, Clone, PartialEq)]
pub struct Answered {
    pub module: String,
    pub fingerprint: String,
}

pub struct Ledger {
    capacity: usize,
    inner: Mutex<(HashMap<String, Answered>, VecDeque<String>)>,
}

impl Ledger {
    pub fn new(capacity: usize) -> Ledger {
        Ledger { capacity, inner: Mutex::new((HashMap::new(), VecDeque::new())) }
    }

    pub fn remember(&self, id: &str, answered: Answered) {
        let mut inner = self.inner.lock().unwrap_or_else(|p| p.into_inner());
        let (ids, order) = &mut *inner;
        if order.len() == self.capacity {
            if let Some(oldest) = order.pop_front() {
                ids.remove(&oldest);
            }
        }
        order.push_back(id.to_string());
        ids.insert(id.to_string(), answered);
    }

    /// The answer `id` names, once; `None` for an unknown, evicted or already reported id.
    pub fn take(&self, id: &str) -> Option<Answered> {
        self.inner.lock().unwrap_or_else(|p| p.into_inner()).0.remove(id)
    }
}

/// `fail; id=kasc_...` or `pass; id=kasc_...` -> (passed, id).
pub fn parse(value: &str) -> Result<(bool, String), String> {
    let mut parts = value.split(';').map(str::trim);
    let passed = match parts.next().map(str::to_ascii_lowercase).as_deref() {
        Some("pass") => true,
        Some("fail") => false,
        _ => return Err(format!("{OUTCOME_HEADER} must start with pass or fail, got {value:?}")),
    };
    let id = parts
        .find_map(|part| part.strip_prefix("id="))
        .map(|id| id.trim_matches('"').to_string())
        .filter(|id| !id.is_empty())
        .ok_or_else(|| format!("{OUTCOME_HEADER} needs id=<{ID_HEADER} of the answer>, got {value:?}"))?;
    Ok((passed, id))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn answered(module: &str) -> Answered {
        Answered { module: module.into(), fingerprint: "f".into() }
    }

    #[test]
    fn the_header_names_a_verdict_and_an_id() {
        assert_eq!(parse("fail; id=kasc_1").unwrap(), (false, "kasc_1".into()));
        assert_eq!(parse("PASS;id=\"kasc_2\"").unwrap(), (true, "kasc_2".into()));
        assert!(parse("maybe; id=kasc_1").is_err());
        assert!(parse("fail").is_err());
        assert!(parse("fail; id=").is_err());
    }

    #[test]
    fn each_id_counts_once_and_the_oldest_are_forgotten() {
        let ledger = Ledger::new(2);
        ledger.remember("a", answered("m1"));
        ledger.remember("b", answered("m2"));
        assert_eq!(ledger.take("a"), Some(answered("m1")));
        assert_eq!(ledger.take("a"), None, "an id is credited once");
        ledger.remember("c", answered("m3"));
        ledger.remember("d", answered("m4"));
        assert_eq!(ledger.take("b"), None, "evicted: capacity 2");
        assert_eq!(ledger.take("d"), Some(answered("m4")));
        assert!(ledger.inner.lock().unwrap().1.len() <= 2);
    }
}
