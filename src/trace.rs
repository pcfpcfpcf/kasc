//! Trace Observer: every request that went upstream (MISS or ABSTAIN) is appended to a JSONL
//! file as future compile material. Recording never blocks a request: the proxy only copies
//! response bytes as they stream past, and one writer task decodes them (gzip, deflate), reads
//! the reply text out of the JSON or SSE body and appends the line. A full channel drops the
//! record and counts it.

use std::io::Read;
use std::path::{Path, PathBuf};
use std::pin::Pin;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::task::{Context, Poll};
use std::time::{SystemTime, UNIX_EPOCH};

use axum::body::Bytes;
use futures_util::Stream;
use serde::Serialize;
use serde_json::Value;
use tokio::io::AsyncWriteExt;
use tokio::sync::{mpsc, oneshot};

use crate::protocol::{self, Protocol};
use crate::router::ShadowAnswer;
use crate::template::Arguments;

pub const CHANNEL_CAPACITY: usize = 1024;
/// Upstream bytes kept per trace, as received (compressed or not); the client still gets them all.
pub const RESPONSE_CAPTURE_BYTES: usize = 256 * 1024;
/// Cap on the decoded body, so a small compressed capture cannot expand without bound.
pub const DECODED_BODY_BYTES: usize = 1024 * 1024;
/// `Content-Encoding` values the writer can decode. The proxy asks the upstream for no others
/// on traced requests.
pub const DECODABLE_ENCODINGS: [&str; 4] = ["gzip", "x-gzip", "deflate", "identity"];

/// One line of the trace log.
#[derive(Debug, Serialize)]
pub struct TraceRecord {
    pub timestamp: String,
    pub protocol: Protocol,
    pub status: &'static str,
    pub reason: String,
    /// The route the request took: a template route's key when its system prompt matched a
    /// mounted template, else its prompt route.
    pub route_key: String,
    /// The request's prompt route, whichever route it took.
    pub prompt_key: String,
    /// The request's response format as canonical JSON; `null` when it has none.
    pub response_format: Option<String>,
    /// The system prompt's arguments on a template route; `null` otherwise.
    pub arguments: Option<Arguments>,
    /// System prompt as the router read it (before normalisation).
    pub system: String,
    /// The last message when it is plain user text: what a module would have embedded.
    pub user_text: Option<String>,
    pub request_messages: Value,
    pub upstream_status: u16,
    /// The assistant's reply text, reassembled from JSON or SSE; `null` if the body had none.
    pub upstream_response: Option<String>,
    /// The decoded response body (raw SSE when streamed); `null` if it could not be decoded as UTF-8.
    pub upstream_body: Option<String>,
    pub upstream_response_truncated: bool,
    /// The request's probability of being in a uniform sample of its route's traffic (see
    /// `proxy::sample_probability`), or `null` when it is not in it.
    pub sample: Option<f64>,
    /// What shadow modules answered; compared with `upstream_response` by the reply hook.
    #[serde(skip)]
    pub shadow: Vec<ShadowAnswer>,
}

/// How to read a captured upstream body: its `Content-Encoding` and whether it is SSE.
#[derive(Debug, Clone)]
pub struct BodyFormat {
    pub content_encoding: Option<String>,
    pub event_stream: bool,
}

struct CapturedResponse {
    format: BodyFormat,
    bytes: Vec<u8>,
    truncated: bool,
}

struct PendingTrace {
    record: TraceRecord,
    response: Option<CapturedResponse>,
}

pub type ReplyHook = Box<dyn Fn(&TraceRecord) + Send + Sync>;

pub struct TraceObserver {
    sender: mpsc::Sender<PendingTrace>,
    dropped: AtomicU64,
    path: PathBuf,
    /// Tells the writer to stop accepting records and drain the queue; `close` waits for it.
    shutdown: Mutex<Option<(oneshot::Sender<()>, tokio::task::JoinHandle<()>)>>,
}

impl TraceObserver {
    /// Opens `path` for appending (failing now, not on the first trace) and starts the writer.
    /// `on_reply` sees every record once its reply text is known, before it is written.
    pub async fn start(path: &Path, capacity: usize, on_reply: ReplyHook) -> std::io::Result<Arc<TraceObserver>> {
        let file = tokio::fs::OpenOptions::new().create(true).append(true).open(path).await?;
        let (sender, receiver) = mpsc::channel(capacity);
        let (stop, stopped) = oneshot::channel();
        let writer = tokio::spawn(write_records(file, receiver, stopped, path.to_path_buf(), on_reply));
        Ok(Arc::new(TraceObserver {
            sender,
            dropped: AtomicU64::new(0),
            path: path.to_path_buf(),
            shutdown: Mutex::new(Some((stop, writer))),
        }))
    }

    /// Stops taking records, writes every queued one to disk and returns once it is flushed.
    /// Records offered afterwards are counted as dropped.
    pub async fn close(&self) {
        let Some((stop, writer)) = self.shutdown.lock().unwrap_or_else(|p| p.into_inner()).take() else { return };
        let _ = stop.send(());
        if let Err(error) = writer.await {
            eprintln!("kascd: trace writer failed while draining: {error}");
        }
    }

    /// Records a request that got no upstream body (e.g. the upstream was unreachable).
    pub fn record(&self, record: TraceRecord) {
        self.enqueue(PendingTrace { record, response: None });
    }

    fn enqueue(&self, pending: PendingTrace) {
        if self.sender.try_send(pending).is_err() {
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

async fn write_records(
    mut file: tokio::fs::File,
    mut receiver: mpsc::Receiver<PendingTrace>,
    mut stop: oneshot::Receiver<()>,
    path: PathBuf,
    on_reply: ReplyHook,
) {
    let mut draining = false;
    loop {
        let pending = match draining {
            true => receiver.recv().await,
            false => tokio::select! {
                pending = receiver.recv() => pending,
                _ = &mut stop => {
                    // After close(), recv() yields what is already queued, then None.
                    receiver.close();
                    draining = true;
                    continue;
                }
            },
        };
        let Some(pending) = pending else { break };
        let record = complete(pending);
        on_reply(&record);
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

/// Decodes the captured body and fills `upstream_body` and `upstream_response`.
fn complete(pending: PendingTrace) -> TraceRecord {
    let PendingTrace { mut record, response } = pending;
    let Some(response) = response else { return record };
    let decoded = decode(response.format.content_encoding.as_deref(), &response.bytes);
    let body = decoded.as_ref().ok().and_then(|(bytes, complete)| utf8_prefix(bytes, !complete));
    record.upstream_response_truncated = response.truncated || matches!(decoded, Ok((_, false)));
    record.upstream_response =
        body.as_deref().and_then(|text| protocol::reply_text(record.protocol, text, response.format.event_stream));
    record.upstream_body = body;
    record
}

/// Body bytes after undoing `Content-Encoding`, and whether the whole input decoded. A capture
/// cut at `RESPONSE_CAPTURE_BYTES` still yields what decoded before the cut.
fn decode(encoding: Option<&str>, bytes: &[u8]) -> Result<(Vec<u8>, bool), String> {
    let encoding = encoding.map(|e| e.trim().to_ascii_lowercase());
    let reader: Box<dyn Read + '_> = match encoding.as_deref() {
        None | Some("identity") => Box::new(bytes),
        Some("gzip" | "x-gzip") => Box::new(flate2::read::MultiGzDecoder::new(bytes)),
        Some("deflate") => Box::new(flate2::read::ZlibDecoder::new(bytes)),
        Some(other) => return Err(format!("cannot decode Content-Encoding {other}")),
    };
    let mut decoded = Vec::new();
    let finished = reader.take(DECODED_BODY_BYTES as u64 + 1).read_to_end(&mut decoded).is_ok();
    let within_cap = decoded.len() <= DECODED_BODY_BYTES;
    decoded.truncate(DECODED_BODY_BYTES);
    Ok((decoded, finished && within_cap))
}

/// The bytes as UTF-8; when they were cut short, a character split by the cut is dropped.
fn utf8_prefix(bytes: &[u8], cut_short: bool) -> Option<String> {
    match std::str::from_utf8(bytes) {
        Ok(text) => Some(text.to_string()),
        Err(error) if cut_short && error.error_len().is_none() => {
            Some(String::from_utf8_lossy(&bytes[..error.valid_up_to()]).into_owned())
        }
        Err(_) => None,
    }
}

/// Passes an upstream body through unchanged while keeping a capped copy; when the body ends
/// or the client goes away, the copy goes to the trace writer.
pub struct CapturedBody<S> {
    inner: Pin<Box<S>>,
    captured: Vec<u8>,
    truncated: bool,
    pending: Option<(Arc<TraceObserver>, TraceRecord, BodyFormat)>,
}

impl<S> CapturedBody<S> {
    pub fn new(inner: S, observer: Arc<TraceObserver>, record: TraceRecord, format: BodyFormat) -> CapturedBody<S> {
        CapturedBody {
            inner: Box::pin(inner),
            captured: Vec::new(),
            truncated: false,
            pending: Some((observer, record, format)),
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
        if let Some((observer, record, format)) = self.pending.take() {
            let bytes = std::mem::take(&mut self.captured);
            let response = CapturedResponse { format, bytes, truncated: self.truncated };
            observer.enqueue(PendingTrace { record, response: Some(response) });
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
    use flate2::write::GzEncoder;
    use futures_util::StreamExt;
    use serde_json::json;
    use std::io::Write;

    fn record(protocol: Protocol) -> TraceRecord {
        TraceRecord {
            timestamp: now_rfc3339(),
            protocol,
            status: "MISS",
            reason: String::new(),
            route_key: "sha256:x".into(),
            prompt_key: "sha256:x".into(),
            response_format: None,
            arguments: None,
            system: String::new(),
            user_text: None,
            request_messages: Value::Null,
            upstream_status: 200,
            upstream_response: None,
            upstream_body: None,
            upstream_response_truncated: false,
            sample: Some(1.0),
            shadow: Vec::new(),
        }
    }

    fn observer(capacity: usize) -> (Arc<TraceObserver>, mpsc::Receiver<PendingTrace>) {
        let (sender, receiver) = mpsc::channel(capacity);
        let observer =
            TraceObserver { sender, dropped: AtomicU64::new(0), path: PathBuf::new(), shutdown: Mutex::new(None) };
        (Arc::new(observer), receiver)
    }

    fn gzip(bytes: &[u8]) -> Vec<u8> {
        let mut encoder = GzEncoder::new(Vec::new(), flate2::Compression::default());
        encoder.write_all(bytes).unwrap();
        encoder.finish().unwrap()
    }

    /// Streams `chunks` through `CapturedBody` as the proxy does and returns the finished line.
    async fn traced(protocol: Protocol, chunks: Vec<Vec<u8>>, format: BodyFormat) -> (Vec<u8>, TraceRecord) {
        let (observer, mut receiver) = observer(4);
        let stream = futures_util::stream::iter(chunks.into_iter().map(|c| Ok::<_, std::io::Error>(Bytes::from(c))));
        let mut body = CapturedBody::new(stream, observer, record(protocol), format);
        let mut passed = Vec::new();
        while let Some(chunk) = body.next().await {
            passed.extend_from_slice(&chunk.unwrap());
        }
        drop(body);
        (passed, complete(receiver.recv().await.unwrap()))
    }

    fn json_format(content_encoding: Option<&str>) -> BodyFormat {
        BodyFormat { content_encoding: content_encoding.map(str::to_string), event_stream: false }
    }

    #[test]
    fn civil_dates_are_correct() {
        assert_eq!(civil_from_days(0), (1970, 1, 1));
        assert_eq!(civil_from_days(20_788), (2026, 12, 1));
        assert_eq!(civil_from_days(11_016), (2000, 2, 29));
    }

    #[tokio::test]
    async fn full_channel_drops_and_counts_instead_of_blocking() {
        let (observer, _receiver) = observer(1);
        observer.record(record(Protocol::Anthropic));
        observer.record(record(Protocol::Anthropic));
        observer.record(record(Protocol::Anthropic));
        assert_eq!(observer.dropped(), 2);
    }

    #[tokio::test]
    async fn close_writes_every_queued_record_then_refuses_more() {
        let path = crate::kasc::tests::scratch_dir("trace-close").join("traces.jsonl");
        let observer = TraceObserver::start(&path, 16, Box::new(|_| {})).await.unwrap();
        for _ in 0..10 {
            observer.record(record(Protocol::Anthropic));
        }
        observer.close().await;
        assert_eq!(std::fs::read_to_string(&path).unwrap().lines().count(), 10);
        observer.record(record(Protocol::Anthropic));
        assert_eq!(observer.dropped(), 1, "a record after close is counted, not written");
        observer.close().await; // a second close is a no-op
    }

    #[tokio::test]
    async fn plain_and_gzip_json_bodies_yield_the_reply_text() {
        let message = json!({"type": "message", "content": [{"type": "text", "text": "billing"}]}).to_string();
        let (passed, plain) = traced(Protocol::Anthropic, vec![message.clone().into_bytes()], json_format(None)).await;
        assert_eq!(passed, message.as_bytes());
        assert_eq!(plain.upstream_response.as_deref(), Some("billing"));
        assert_eq!(plain.upstream_body.as_deref(), Some(message.as_str()));

        let compressed = gzip(message.as_bytes());
        let (half, rest) = compressed.split_at(compressed.len() / 2);
        let (passed, gzipped) =
            traced(Protocol::Anthropic, vec![half.to_vec(), rest.to_vec()], json_format(Some("gzip"))).await;
        assert_eq!(passed, compressed, "the client receives the compressed bytes untouched");
        assert_eq!(gzipped.upstream_response.as_deref(), Some("billing"));
        assert_eq!(gzipped.upstream_body.as_deref(), Some(message.as_str()));
        assert!(!gzipped.upstream_response_truncated);

        let completion = json!({"choices": [{"index": 0, "message": {"content": "lights"}}]}).to_string();
        let (_, openai) = traced(Protocol::OpenAi, vec![gzip(completion.as_bytes())], json_format(Some("gzip"))).await;
        assert_eq!(openai.upstream_response.as_deref(), Some("lights"));
    }

    #[tokio::test]
    async fn streamed_sse_is_reassembled_for_both_protocols() {
        let sse = BodyFormat { content_encoding: None, event_stream: true };
        let anthropic = vec![
            b"event: content_block_start\ndata: {\"type\":\"content_block_start\",\"index\":0,\"content_block\":{\"type\":\"text\",\"text\":\"\"}}\n\n".to_vec(),
            b"event: content_block_delta\ndata: {\"type\":\"content_block_delta\",\"index\":0,\"delta\":{\"type\":\"text_delta\",\"text\":\"Unopened items \"}}\n\nevent: content_block_del".to_vec(),
            b"ta\ndata: {\"type\":\"content_block_delta\",\"index\":0,\"delta\":{\"type\":\"text_delta\",\"text\":\"ship free\"}}\n\nevent: message_stop\ndata: {\"type\":\"message_stop\"}\n\n".to_vec(),
        ];
        let (_, line) = traced(Protocol::Anthropic, anthropic, sse.clone()).await;
        assert_eq!(line.upstream_response.as_deref(), Some("Unopened items ship free"));
        assert!(line.upstream_body.unwrap().ends_with("data: {\"type\":\"message_stop\"}\n\n"));

        let openai = [
            b"data: {\"choices\":[{\"index\":0,\"delta\":{\"role\":\"assistant\",\"content\":\"\"}}]}\n\n".to_vec(),
            b"data: {\"choices\":[{\"index\":0,\"delta\":{\"content\":\"music\"}}]}\n\ndata: [DONE]\n\n".to_vec(),
        ];
        let gzipped = BodyFormat { content_encoding: Some("gzip".into()), event_stream: true };
        let (_, line) = traced(Protocol::OpenAi, vec![gzip(&openai.concat())], gzipped).await;
        assert_eq!(line.upstream_response.as_deref(), Some("music"));
    }

    #[test]
    fn cut_captures_keep_what_decoded_and_say_so() {
        let body = "é".repeat(64);
        let compressed = gzip(body.as_bytes());
        let (decoded, complete) = decode(Some("gzip"), &compressed[..compressed.len() - 12]).unwrap();
        assert!(!complete);
        assert!(body.as_bytes().starts_with(&decoded));
        let split_char = &body.as_bytes()[..3];
        assert_eq!(utf8_prefix(split_char, true).as_deref(), Some("é"));
        assert_eq!(utf8_prefix(split_char, false), None);
        assert_eq!(utf8_prefix(&[0xff, 0x00], true), None, "binary is not text even when cut");
        assert!(decode(Some("br"), b"x").is_err());
    }
}
