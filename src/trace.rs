//! Trace Observer: every request that went upstream (MISS or ABSTAIN) is appended to a JSONL
//! file as future compile material. Recording never blocks a request: records go through a
//! bounded channel to one writer task, and a full channel drops the record and counts it.

use std::path::{Path, PathBuf};
use std::pin::Pin;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;
use std::task::{Context, Poll};
use std::time::{SystemTime, UNIX_EPOCH};

use axum::body::Bytes;
use futures_util::Stream;
use serde::Serialize;
use serde_json::Value;
use tokio::io::AsyncWriteExt;
use tokio::sync::mpsc;

use crate::protocol::Protocol;

pub const CHANNEL_CAPACITY: usize = 1024;
/// Upstream bytes kept per trace; the client still receives the whole response.
pub const RESPONSE_CAPTURE_BYTES: usize = 256 * 1024;

#[derive(Debug, Serialize)]
pub struct TraceRecord {
    pub timestamp: String,
    pub protocol: Protocol,
    pub status: &'static str,
    pub reason: String,
    pub route_key: String,
    pub request_messages: Value,
    pub upstream_status: u16,
    /// Response bytes as UTF-8 (raw SSE when streamed); `null` if the body was not UTF-8 (e.g. gzip).
    pub upstream_response: Option<String>,
    pub upstream_response_truncated: bool,
}

pub struct TraceObserver {
    sender: mpsc::Sender<TraceRecord>,
    dropped: AtomicU64,
    path: PathBuf,
}

impl TraceObserver {
    /// Opens `path` for appending (failing now, not on the first trace) and starts the writer.
    pub async fn start(path: &Path, capacity: usize) -> std::io::Result<Arc<TraceObserver>> {
        let file = tokio::fs::OpenOptions::new().create(true).append(true).open(path).await?;
        let (sender, receiver) = mpsc::channel(capacity);
        tokio::spawn(write_records(file, receiver, path.to_path_buf()));
        Ok(Arc::new(TraceObserver { sender, dropped: AtomicU64::new(0), path: path.to_path_buf() }))
    }

    pub fn record(&self, record: TraceRecord) {
        if self.sender.try_send(record).is_err() {
            self.dropped.fetch_add(1, Ordering::Relaxed);
        }
    }

    pub fn dropped(&self) -> u64 {
        self.dropped.load(Ordering::Relaxed)
    }

    pub fn path(&self) -> &Path {
        &self.path
    }
}

async fn write_records(mut file: tokio::fs::File, mut receiver: mpsc::Receiver<TraceRecord>, path: PathBuf) {
    while let Some(record) = receiver.recv().await {
        let mut line = serde_json::to_vec(&record).expect("trace records are plain JSON");
        line.push(b'\n');
        if let Err(error) = async {
            file.write_all(&line).await?;
            file.flush().await
        }
        .await
        {
            eprintln!("kascd: trace write to {} failed, record lost: {error}", path.display());
        }
    }
}

/// Passes an upstream body through unchanged while keeping a capped copy; when the body ends
/// or the client goes away, the copy is attached to the trace and recorded.
pub struct CapturedBody<S> {
    inner: Pin<Box<S>>,
    captured: Vec<u8>,
    truncated: bool,
    pending: Option<(Arc<TraceObserver>, TraceRecord)>,
}

impl<S> CapturedBody<S> {
    pub fn new(inner: S, observer: Arc<TraceObserver>, record: TraceRecord) -> CapturedBody<S> {
        CapturedBody {
            inner: Box::pin(inner),
            captured: Vec::new(),
            truncated: false,
            pending: Some((observer, record)),
        }
    }
}

impl<S, E> Stream for CapturedBody<S>
where
    S: Stream<Item = Result<Bytes, E>>,
{
    type Item = Result<Bytes, E>;

    fn poll_next(mut self: Pin<&mut Self>, context: &mut Context<'_>) -> Poll<Option<Self::Item>> {
        let polled = self.inner.as_mut().poll_next(context);
        if let Poll::Ready(Some(Ok(chunk))) = &polled {
            let room = RESPONSE_CAPTURE_BYTES - self.captured.len();
            self.truncated |= chunk.len() > room;
            let kept = chunk.len().min(room);
            self.captured.extend_from_slice(&chunk[..kept]);
        }
        polled
    }
}

impl<S> Drop for CapturedBody<S> {
    fn drop(&mut self) {
        if let Some((observer, mut record)) = self.pending.take() {
            record.upstream_response = String::from_utf8(std::mem::take(&mut self.captured)).ok();
            record.upstream_response_truncated = self.truncated;
            observer.record(record);
        }
    }
}

/// RFC 3339 UTC with milliseconds, from the system clock.
pub fn now_rfc3339() -> String {
    let millis = SystemTime::now().duration_since(UNIX_EPOCH).map(|d| d.as_millis() as i64).unwrap_or_default();
    let (days, ms_of_day) = (millis.div_euclid(86_400_000), millis.rem_euclid(86_400_000));
    let (year, month, day) = civil_from_days(days);
    let (hours, minutes, seconds, ms) =
        (ms_of_day / 3_600_000, ms_of_day / 60_000 % 60, ms_of_day / 1000 % 60, ms_of_day % 1000);
    format!("{year:04}-{month:02}-{day:02}T{hours:02}:{minutes:02}:{seconds:02}.{ms:03}Z")
}

/// Days since 1970-01-01 to (year, month, day); Howard Hinnant's `civil_from_days`.
fn civil_from_days(days: i64) -> (i64, i64, i64) {
    let z = days + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z - era * 146_097;
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let day = doy - (153 * mp + 2) / 5 + 1;
    let month = if mp < 10 { mp + 3 } else { mp - 9 };
    (yoe + era * 400 + i64::from(month <= 2), month, day)
}

#[cfg(test)]
mod tests {
    use super::*;
    use futures_util::StreamExt;

    fn record() -> TraceRecord {
        TraceRecord {
            timestamp: now_rfc3339(),
            protocol: Protocol::Anthropic,
            status: "MISS",
            reason: String::new(),
            route_key: "sha256:x".into(),
            request_messages: Value::Null,
            upstream_status: 200,
            upstream_response: None,
            upstream_response_truncated: false,
        }
    }

    #[test]
    fn civil_dates_are_correct() {
        assert_eq!(civil_from_days(0), (1970, 1, 1));
        assert_eq!(civil_from_days(20_788), (2026, 12, 1));
        assert_eq!(civil_from_days(11_016), (2000, 2, 29));
    }

    #[tokio::test]
    async fn full_channel_drops_and_counts_instead_of_blocking() {
        let (sender, _receiver) = mpsc::channel(1);
        let observer = TraceObserver { sender, dropped: AtomicU64::new(0), path: PathBuf::new() };
        observer.record(record());
        observer.record(record());
        observer.record(record());
        assert_eq!(observer.dropped(), 2);
    }

    #[tokio::test]
    async fn captured_body_passes_bytes_through_and_records_on_end() {
        let (sender, mut receiver) = mpsc::channel(4);
        let observer = Arc::new(TraceObserver { sender, dropped: AtomicU64::new(0), path: PathBuf::new() });
        let chunks = vec![Ok::<_, std::io::Error>(Bytes::from("event: a\n")), Ok(Bytes::from("data: {}\n\n"))];
        let mut body = CapturedBody::new(futures_util::stream::iter(chunks), observer, record());
        let mut passed = Vec::new();
        while let Some(chunk) = body.next().await {
            passed.extend_from_slice(&chunk.unwrap());
        }
        drop(body);
        assert_eq!(passed, b"event: a\ndata: {}\n\n");
        let traced = receiver.recv().await.unwrap();
        assert_eq!(traced.upstream_response.as_deref(), Some("event: a\ndata: {}\n\n"));
        assert!(!traced.upstream_response_truncated);
    }
}
