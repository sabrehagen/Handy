//! Loopback OpenAI-compatible HTTP server (`GET /`, `GET /health`,
//! `GET /v1/models`, `POST /v1/audio/transcriptions`,
//! `POST /v1/audio/translations`).

use crate::audio_toolkit::decode_audio_bytes;
use crate::engine_gate::{
    EngineGate, EngineLease, GateBusy, DEFAULT_MAX_WAIT, DEFAULT_RETRY_AFTER_SECS,
};
use crate::local_api::http::{
    infer_audio_extension, parse_multipart, read_http_request, HttpReadError, HttpRequest,
    HttpResponse, MAX_BODY_BYTES,
};
use crate::local_api::priority::classify_request_priority;
use crate::managers::transcription::{
    ExternalTranscriptionError, ExternalTranscriptionRequest, ExternalTranscriptionResult,
};
use log::{debug, info, warn};
use serde::Serialize;
use std::net::{SocketAddr, TcpListener, TcpStream};
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, RwLock};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

const MAX_CONCURRENT_CONNECTIONS: usize = 16;
const SOCKET_READ_TIMEOUT: Duration = Duration::from_secs(30);
const SOCKET_WRITE_TIMEOUT: Duration = Duration::from_secs(30);

/// One model exposed by `GET /v1/models`.
#[derive(Debug, Clone, Serialize)]
pub struct ApiModelEntry {
    pub id: String,
    pub object: &'static str,
    pub created: u64,
    pub owned_by: &'static str,
    pub ready: bool,
    pub loaded: bool,
}

/// Snapshot returned by [`ApiBackend::models`].
#[derive(Debug, Clone, Default)]
pub struct ApiModelsSnapshot {
    pub models: Vec<ApiModelEntry>,
}

/// Snapshot returned by [`ApiBackend::health`].
#[derive(Debug, Clone, Default)]
pub struct ApiHealthSnapshot {
    pub model: Option<String>,
    pub model_loaded: bool,
}

/// Transport-independent backend contract used by the HTTP server.
pub trait ApiBackend: Send + Sync + 'static {
    fn models(&self) -> ApiModelsSnapshot;
    fn health(&self) -> ApiHealthSnapshot;
    fn transcribe(
        &self,
        audio: Vec<f32>,
        req: ExternalTranscriptionRequest,
        yield_between_chunks: &mut dyn FnMut() -> Result<(), GateBusy>,
    ) -> Result<ExternalTranscriptionResult, ExternalTranscriptionError>;
}

/// Configuration for starting a [`RunningServer`].
#[derive(Debug, Clone)]
pub struct LocalApiConfig {
    pub port: u16,
    pub low_priority_user_agents: Vec<String>,
    pub max_wait: Duration,
    pub max_body_bytes: usize,
}

impl LocalApiConfig {
    pub fn new(port: u16, low_priority_user_agents: Vec<String>) -> Self {
        Self {
            port,
            low_priority_user_agents,
            max_wait: DEFAULT_MAX_WAIT,
            max_body_bytes: MAX_BODY_BYTES,
        }
    }
}

struct ServerContext {
    backend: Arc<dyn ApiBackend>,
    gate: Arc<EngineGate>,
    stop: Arc<AtomicBool>,
    low_priority_user_agents: Arc<RwLock<Vec<String>>>,
    active_connections: Arc<AtomicUsize>,
    max_wait: Duration,
    max_body_bytes: usize,
}

/// A live loopback HTTP server bound to `127.0.0.1:<port>`.
pub struct RunningServer {
    bound_addr: SocketAddr,
    stop: Arc<AtomicBool>,
    gate: Arc<EngineGate>,
    low_priority_user_agents: Arc<RwLock<Vec<String>>>,
    accept_handle: Option<JoinHandle<()>>,
}

impl RunningServer {
    /// Binds `127.0.0.1:<config.port>` and starts serving OpenAI-compatible
    /// endpoints on a background thread.
    pub fn start(
        config: LocalApiConfig,
        gate: Arc<EngineGate>,
        backend: Arc<dyn ApiBackend>,
    ) -> Result<Self, String> {
        let addr = SocketAddr::from(([127, 0, 0, 1], config.port));
        let listener = TcpListener::bind(addr)
            .map_err(|e| format!("Failed to bind local API on {}: {}", addr, e))?;
        let bound_addr = listener
            .local_addr()
            .map_err(|e| format!("Failed to inspect bound address: {}", e))?;

        let stop = Arc::new(AtomicBool::new(false));
        let low_priority_user_agents = Arc::new(RwLock::new(config.low_priority_user_agents));
        let ctx = Arc::new(ServerContext {
            backend,
            gate: Arc::clone(&gate),
            stop: Arc::clone(&stop),
            low_priority_user_agents: Arc::clone(&low_priority_user_agents),
            active_connections: Arc::new(AtomicUsize::new(0)),
            max_wait: config.max_wait,
            max_body_bytes: config.max_body_bytes,
        });

        let accept_ctx = Arc::clone(&ctx);
        let accept_handle = thread::Builder::new()
            .name("handy-local-api".into())
            .spawn(move || accept_loop(listener, accept_ctx))
            .map_err(|e| format!("Failed to start local API listener thread: {}", e))?;

        info!(
            "Local OpenAI-compatible API listening on http://{}",
            bound_addr
        );
        Ok(Self {
            bound_addr,
            stop,
            gate,
            low_priority_user_agents,
            accept_handle: Some(accept_handle),
        })
    }

    pub fn bound_addr(&self) -> SocketAddr {
        self.bound_addr
    }

    pub fn port(&self) -> u16 {
        self.bound_addr.port()
    }

    /// Updates the low-priority `User-Agent` list live without restarting the
    /// listener socket.
    pub fn update_low_priority_user_agents(&self, patterns: Vec<String>) {
        if let Ok(mut guard) = self.low_priority_user_agents.write() {
            *guard = patterns;
        }
    }

    /// Stops accepting new connections, wakes any queued requests, and joins
    /// the accept thread.
    pub fn stop(mut self) {
        self.stop_in_place();
    }

    fn stop_in_place(&mut self) {
        if !self.stop.swap(true, Ordering::AcqRel) {
            self.gate.wake_all();
            let _ = TcpStream::connect_timeout(&self.bound_addr, Duration::from_millis(200));
        }
        if let Some(handle) = self.accept_handle.take() {
            let _ = handle.join();
        }
    }
}

impl Drop for RunningServer {
    fn drop(&mut self) {
        self.stop_in_place();
    }
}

fn accept_loop(listener: TcpListener, ctx: Arc<ServerContext>) {
    for incoming in listener.incoming() {
        if ctx.stop.load(Ordering::Acquire) {
            break;
        }
        let mut stream = match incoming {
            Ok(stream) => stream,
            Err(e) => {
                if ctx.stop.load(Ordering::Acquire) {
                    break;
                }
                warn!("Local API accept error: {}", e);
                thread::sleep(Duration::from_millis(25));
                continue;
            }
        };

        if ctx.stop.load(Ordering::Acquire) {
            break;
        }

        let Some(conn_guard) = try_enter_connection(&ctx.active_connections) else {
            let _ = stream.set_write_timeout(Some(Duration::from_secs(2)));
            let resp = HttpResponse::openai_error(
                503,
                "Service Unavailable",
                "Too many concurrent local API connections; please retry shortly.",
                "server_error",
                None,
                "too_many_connections",
            )
            .with_header("Retry-After", DEFAULT_RETRY_AFTER_SECS.to_string());
            let _ = resp.write_to(&mut stream);
            continue;
        };

        let req_ctx = Arc::clone(&ctx);
        let spawn_result = thread::Builder::new()
            .name("handy-local-api-conn".into())
            .spawn(move || {
                let _guard = conn_guard;
                handle_connection(stream, &req_ctx);
            });
        if let Err(e) = spawn_result {
            warn!("Failed to spawn local API connection handler: {}", e);
        }
    }
    info!("Local OpenAI-compatible API listener stopped");
}

struct ConnectionGuard {
    counter: Arc<AtomicUsize>,
}

impl Drop for ConnectionGuard {
    fn drop(&mut self) {
        self.counter.fetch_sub(1, Ordering::AcqRel);
    }
}

fn try_enter_connection(counter: &Arc<AtomicUsize>) -> Option<ConnectionGuard> {
    let mut current = counter.load(Ordering::Acquire);
    loop {
        if current >= MAX_CONCURRENT_CONNECTIONS {
            return None;
        }
        match counter.compare_exchange_weak(
            current,
            current + 1,
            Ordering::AcqRel,
            Ordering::Acquire,
        ) {
            Ok(_) => {
                return Some(ConnectionGuard {
                    counter: Arc::clone(counter),
                });
            }
            Err(observed) => current = observed,
        }
    }
}

fn handle_connection(mut stream: TcpStream, ctx: &ServerContext) {
    let _ = stream.set_read_timeout(Some(SOCKET_READ_TIMEOUT));
    let _ = stream.set_write_timeout(Some(SOCKET_WRITE_TIMEOUT));

    let response = match read_http_request(&mut stream, ctx.max_body_bytes) {
        Ok(request) => route_request(&request, ctx),
        Err(HttpReadError::EmptyConnection) => return,
        Err(HttpReadError::ForbiddenHost(host)) => HttpResponse::openai_error(
            403,
            "Forbidden",
            format!("Rejected non-loopback Host header '{}'.", host),
            "invalid_request_error",
            None,
            "forbidden_host",
        ),
        Err(HttpReadError::PayloadTooLarge(limit)) => HttpResponse::openai_error(
            413,
            "Payload Too Large",
            format!("Request body exceeds maximum size of {} bytes.", limit),
            "invalid_request_error",
            Some("file"),
            "payload_too_large",
        ),
        Err(HttpReadError::BadRequest(msg)) => HttpResponse::openai_error(
            400,
            "Bad Request",
            msg,
            "invalid_request_error",
            None,
            "bad_request",
        ),
        Err(HttpReadError::Io(msg)) => {
            debug!("Local API socket read error: {}", msg);
            return;
        }
    };

    if let Err(e) = response.write_to(&mut stream) {
        debug!("Local API response write failed: {}", e);
    }
}

fn route_request(req: &HttpRequest, ctx: &ServerContext) -> HttpResponse {
    let path = req.path.trim_end_matches('/');
    let normalized_path = if path.is_empty() { "/" } else { path };

    match (req.method.as_str(), normalized_path) {
        ("GET", "/") => handle_root(),
        ("GET", "/health") => handle_health(ctx),
        ("GET", "/v1/models") => handle_models(ctx),
        ("POST", "/v1/audio/transcriptions") => handle_transcribe(req, false, ctx),
        ("POST", "/v1/audio/translations") => handle_transcribe(req, true, ctx),
        (
            _,
            "/" | "/health" | "/v1/models" | "/v1/audio/transcriptions" | "/v1/audio/translations",
        ) => HttpResponse::openai_error(
            405,
            "Method Not Allowed",
            format!(
                "HTTP method '{}' is not allowed for '{}'.",
                req.method, normalized_path
            ),
            "invalid_request_error",
            None,
            "method_not_allowed",
        ),
        _ => HttpResponse::openai_error(
            404,
            "Not Found",
            format!("Unknown endpoint '{}'.", req.path),
            "invalid_request_error",
            None,
            "not_found",
        ),
    }
}

fn handle_root() -> HttpResponse {
    #[derive(Serialize)]
    struct RootPayload {
        service: &'static str,
        status: &'static str,
        endpoints: [&'static str; 4],
    }

    HttpResponse::json(
        200,
        "OK",
        &RootPayload {
            service: "handy",
            status: "ok",
            endpoints: [
                "/health",
                "/v1/models",
                "/v1/audio/transcriptions",
                "/v1/audio/translations",
            ],
        },
    )
}

fn handle_health(ctx: &ServerContext) -> HttpResponse {
    #[derive(Serialize)]
    struct HealthPayload {
        status: &'static str,
        model: Option<String>,
        model_loaded: bool,
        dictation_active: bool,
        queue_depth: usize,
    }

    let health = ctx.backend.health();
    let gate = ctx.gate.snapshot();
    HttpResponse::json(
        200,
        "OK",
        &HealthPayload {
            status: "ok",
            model: health.model,
            model_loaded: health.model_loaded,
            dictation_active: gate.dictation_active,
            queue_depth: gate.queue_depth,
        },
    )
}

fn handle_models(ctx: &ServerContext) -> HttpResponse {
    #[derive(Serialize)]
    struct ModelsPayload {
        object: &'static str,
        data: Vec<ApiModelEntry>,
    }

    let snapshot = ctx.backend.models();
    HttpResponse::json(
        200,
        "OK",
        &ModelsPayload {
            object: "list",
            data: snapshot.models,
        },
    )
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ResponseFormat {
    Json,
    Text,
    VerboseJson,
    Srt,
    Vtt,
}

impl ResponseFormat {
    fn parse(raw: Option<&str>) -> Result<Self, String> {
        let Some(value) = raw.map(str::trim).filter(|v| !v.is_empty()) else {
            return Ok(Self::Json);
        };
        match value.to_ascii_lowercase().as_str() {
            "json" => Ok(Self::Json),
            "text" => Ok(Self::Text),
            "verbose_json" => Ok(Self::VerboseJson),
            "srt" => Ok(Self::Srt),
            "vtt" => Ok(Self::Vtt),
            other => Err(format!(
                "Unsupported response_format '{}'. Expected one of: json, text, verbose_json, srt, vtt.",
                other
            )),
        }
    }
}

fn handle_transcribe(req: &HttpRequest, translate: bool, ctx: &ServerContext) -> HttpResponse {
    let Some(content_type) = req.header("content-type") else {
        return HttpResponse::openai_error(
            400,
            "Bad Request",
            "Missing Content-Type header (expected multipart/form-data).",
            "invalid_request_error",
            None,
            "missing_content_type",
        );
    };

    let parts = match parse_multipart(content_type, &req.body) {
        Ok(parts) => parts,
        Err(msg) => {
            return HttpResponse::openai_error(
                400,
                "Bad Request",
                msg,
                "invalid_request_error",
                None,
                "invalid_multipart",
            );
        }
    };

    let mut file_part = None;
    let mut model: Option<String> = None;
    let mut language: Option<String> = None;
    let mut prompt: Option<String> = None;
    let mut context: Option<String> = None;
    let mut response_format_raw: Option<String> = None;

    for part in parts {
        match part.name.as_str() {
            "file" => file_part = Some(part),
            "model" => model = parse_text_field(&part.data),
            "language" => language = parse_text_field(&part.data),
            "prompt" => prompt = parse_text_field(&part.data),
            "context" => context = parse_text_field(&part.data),
            "response_format" => response_format_raw = parse_text_field(&part.data),
            _ => {}
        }
    }

    let response_format = match ResponseFormat::parse(response_format_raw.as_deref()) {
        Ok(fmt) => fmt,
        Err(msg) => {
            return HttpResponse::openai_error(
                400,
                "Bad Request",
                msg,
                "invalid_request_error",
                Some("response_format"),
                "invalid_response_format",
            );
        }
    };

    let Some(file_part) = file_part else {
        return HttpResponse::openai_error(
            400,
            "Bad Request",
            "Missing required multipart field 'file'.",
            "invalid_request_error",
            Some("file"),
            "missing_file",
        );
    };
    if file_part.data.is_empty() {
        return HttpResponse::openai_error(
            400,
            "Bad Request",
            "Uploaded audio file is empty.",
            "invalid_request_error",
            Some("file"),
            "empty_file",
        );
    }

    // Decode audio on the connection thread BEFORE acquiring the engine gate so
    // bad uploads fail immediately and CPU decoding never holds the GPU slot.
    let ext_hint = infer_audio_extension(
        file_part.filename.as_deref(),
        file_part.content_type.as_deref(),
    );
    let file_bytes = file_part.data;
    let pcm = match catch_unwind(AssertUnwindSafe(|| {
        decode_audio_bytes(file_bytes, ext_hint.as_deref())
    })) {
        Ok(Ok(samples)) => samples,
        Ok(Err(e)) => {
            return HttpResponse::openai_error(
                400,
                "Bad Request",
                format!("Failed to decode audio file: {}", e),
                "invalid_request_error",
                Some("file"),
                "invalid_audio",
            );
        }
        Err(_) => {
            return HttpResponse::openai_error(
                400,
                "Bad Request",
                "Failed to decode audio file.",
                "invalid_request_error",
                Some("file"),
                "invalid_audio",
            );
        }
    };

    let low_priority_patterns = ctx
        .low_priority_user_agents
        .read()
        .map(|g| g.clone())
        .unwrap_or_default();
    let priority = classify_request_priority(&req.headers, &low_priority_patterns);

    let deadline = Instant::now() + ctx.max_wait;
    let mut lease = match ctx.gate.acquire(priority, ctx.max_wait, Some(&ctx.stop)) {
        Ok(lease) => Some(lease),
        Err(busy) => return busy_response(&busy),
    };

    let combined_prompt = match (prompt, context) {
        (Some(p), Some(c)) if p != c => Some(format!("{}, {}", p, c)),
        (Some(p), _) => Some(p),
        (None, Some(c)) => Some(c),
        (None, None) => None,
    };

    let external_req = ExternalTranscriptionRequest {
        model,
        language,
        prompt: combined_prompt,
        translate_to_english: translate,
    };

    let result = ctx.backend.transcribe(pcm, external_req, &mut || {
        let should_yield = lease
            .as_ref()
            .is_some_and(EngineLease::should_yield_to_dictation);
        if should_yield {
            lease = None;
            let remaining = deadline.saturating_duration_since(Instant::now());
            if remaining.is_zero() {
                return Err(GateBusy::TimedOut {
                    retry_after_secs: DEFAULT_RETRY_AFTER_SECS,
                    dictation_active: true,
                });
            }
            lease = Some(ctx.gate.acquire(priority, remaining, Some(&ctx.stop))?);
        }
        Ok(())
    });
    drop(lease);

    match result {
        Ok(outcome) => format_transcription_response(&outcome, translate, response_format),
        Err(ExternalTranscriptionError::NoModelSelected) => HttpResponse::openai_error(
            503,
            "Service Unavailable",
            ExternalTranscriptionError::NoModelSelected.to_string(),
            "server_error",
            None,
            "no_model_selected",
        ),
        Err(err @ ExternalTranscriptionError::ModelNotActive { .. }) => HttpResponse::openai_error(
            400,
            "Bad Request",
            err.to_string(),
            "invalid_request_error",
            Some("model"),
            "model_not_active",
        ),
        Err(err @ ExternalTranscriptionError::ModelNotLoaded(_)) => HttpResponse::openai_error(
            503,
            "Service Unavailable",
            err.to_string(),
            "server_error",
            None,
            "model_not_loaded",
        ),
        Err(err @ ExternalTranscriptionError::TranslationUnsupported(_)) => {
            HttpResponse::openai_error(
                400,
                "Bad Request",
                err.to_string(),
                "invalid_request_error",
                None,
                "translation_unsupported",
            )
        }
        Err(ExternalTranscriptionError::Busy(busy)) => busy_response(&busy),
        Err(ExternalTranscriptionError::Failed(msg)) => HttpResponse::openai_error(
            500,
            "Internal Server Error",
            msg,
            "server_error",
            None,
            "transcription_failed",
        ),
    }
}

fn busy_response(busy: &GateBusy) -> HttpResponse {
    match busy {
        GateBusy::Cancelled => HttpResponse::openai_error(
            503,
            "Service Unavailable",
            busy.message(),
            "server_error",
            None,
            "server_shutting_down",
        ),
        GateBusy::QueueFull { .. } | GateBusy::TimedOut { .. } => HttpResponse::openai_error(
            429,
            "Too Many Requests",
            busy.message(),
            "rate_limit_error",
            None,
            "engine_busy",
        )
        .with_header("Retry-After", busy.retry_after_secs().to_string()),
    }
}

fn parse_text_field(bytes: &[u8]) -> Option<String> {
    std::str::from_utf8(bytes)
        .ok()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_string)
}

fn format_transcription_response(
    result: &ExternalTranscriptionResult,
    translate: bool,
    format: ResponseFormat,
) -> HttpResponse {
    match format {
        ResponseFormat::Json => {
            #[derive(Serialize)]
            struct JsonPayload<'a> {
                text: &'a str,
            }
            HttpResponse::json(
                200,
                "OK",
                &JsonPayload {
                    text: &result.text,
                },
            )
        }
        ResponseFormat::Text => HttpResponse::text(200, "OK", result.text.clone()),
        ResponseFormat::VerboseJson => {
            #[derive(Serialize)]
            struct VerboseSegment<'a> {
                id: u32,
                start: f64,
                end: f64,
                text: &'a str,
            }
            #[derive(Serialize)]
            struct VerbosePayload<'a> {
                task: &'static str,
                language: &'a str,
                duration: f64,
                text: &'a str,
                segments: Vec<VerboseSegment<'a>>,
            }
            let segments = if result.text.is_empty() {
                Vec::new()
            } else {
                vec![VerboseSegment {
                    id: 0,
                    start: 0.0,
                    end: result.duration_secs,
                    text: &result.text,
                }]
            };
            HttpResponse::json(
                200,
                "OK",
                &VerbosePayload {
                    task: if translate { "translate" } else { "transcribe" },
                    language: result.language.as_deref().unwrap_or(""),
                    duration: result.duration_secs,
                    text: &result.text,
                    segments,
                },
            )
        }
        ResponseFormat::Srt => {
            HttpResponse::text(200, "OK", format_srt(&result.text, result.duration_secs))
        }
        ResponseFormat::Vtt => {
            HttpResponse::text(200, "OK", format_vtt(&result.text, result.duration_secs))
        }
    }
}

fn format_srt(text: &str, duration_secs: f64) -> String {
    if text.is_empty() {
        return String::new();
    }
    format!(
        "1\n00:00:00,000 --> {}\n{}\n",
        format_timestamp(duration_secs, ','),
        text
    )
}

fn format_vtt(text: &str, duration_secs: f64) -> String {
    if text.is_empty() {
        return "WEBVTT\n\n".to_string();
    }
    format!(
        "WEBVTT\n\n00:00:00.000 --> {}\n{}\n",
        format_timestamp(duration_secs, '.'),
        text
    )
}

fn format_timestamp(seconds: f64, millis_sep: char) -> String {
    let total_ms = (seconds.max(0.0) * 1000.0).round() as u64;
    let hours = total_ms / 3_600_000;
    let minutes = (total_ms % 3_600_000) / 60_000;
    let secs = (total_ms % 60_000) / 1000;
    let millis = total_ms % 1000;
    format!(
        "{:02}:{:02}:{:02}{}{:03}",
        hours, minutes, secs, millis_sep, millis
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use hound::{SampleFormat, WavSpec, WavWriter};
    use std::io::{Cursor, Read, Write};
    use std::sync::Mutex;

    struct MockBackend {
        model_id: String,
        delay: Duration,
        calls: Arc<Mutex<Vec<String>>>,
    }

    impl MockBackend {
        fn new(model_id: &str) -> Self {
            Self {
                model_id: model_id.to_string(),
                delay: Duration::ZERO,
                calls: Arc::new(Mutex::new(Vec::new())),
            }
        }
    }

    impl ApiBackend for MockBackend {
        fn models(&self) -> ApiModelsSnapshot {
            ApiModelsSnapshot {
                models: vec![ApiModelEntry {
                    id: self.model_id.clone(),
                    object: "model",
                    created: 0,
                    owned_by: "handy",
                    ready: true,
                    loaded: true,
                }],
            }
        }

        fn health(&self) -> ApiHealthSnapshot {
            ApiHealthSnapshot {
                model: Some(self.model_id.clone()),
                model_loaded: true,
            }
        }

        fn transcribe(
            &self,
            audio: Vec<f32>,
            req: ExternalTranscriptionRequest,
            _yield_between_chunks: &mut dyn FnMut() -> Result<(), GateBusy>,
        ) -> Result<ExternalTranscriptionResult, ExternalTranscriptionError> {
            if let Some(requested) = req.model.as_deref() {
                if !requested.is_empty()
                    && requested != "whisper-1"
                    && requested != "default"
                    && requested != self.model_id
                {
                    return Err(ExternalTranscriptionError::ModelNotActive {
                        requested: requested.to_string(),
                        active: self.model_id.clone(),
                    });
                }
            }
            if !self.delay.is_zero() {
                thread::sleep(self.delay);
            }
            let tag = req.prompt.clone().unwrap_or_else(|| "default".to_string());
            self.calls.lock().unwrap().push(tag.clone());
            Ok(ExternalTranscriptionResult {
                text: format!(
                    "transcribed {} samples (lang={}, prompt={})",
                    audio.len(),
                    req.language.as_deref().unwrap_or("auto"),
                    tag
                ),
                language: req.language.or_else(|| Some("en".to_string())),
                model: self.model_id.clone(),
                duration_secs: audio.len() as f64 / 16_000.0,
            })
        }
    }

    fn make_wav_bytes(sample_count: usize) -> Vec<u8> {
        let spec = WavSpec {
            channels: 1,
            sample_rate: 16_000,
            bits_per_sample: 16,
            sample_format: SampleFormat::Int,
        };
        let mut cursor = Cursor::new(Vec::new());
        {
            let mut writer = WavWriter::new(&mut cursor, spec).unwrap();
            for i in 0..sample_count {
                let s = ((i as f32 / 16_000.0) * 440.0 * std::f32::consts::TAU).sin() * 0.2;
                writer.write_sample((s * i16::MAX as f32) as i16).unwrap();
            }
            writer.finalize().unwrap();
        }
        cursor.into_inner()
    }

    fn send_raw(addr: SocketAddr, raw: &[u8]) -> (u16, String, String) {
        let mut stream = TcpStream::connect(addr).unwrap();
        stream
            .set_read_timeout(Some(Duration::from_secs(5)))
            .unwrap();
        stream.write_all(raw).unwrap();
        stream.flush().unwrap();
        let mut buf = Vec::new();
        stream.read_to_end(&mut buf).unwrap();
        let response = String::from_utf8(buf).unwrap();
        let (head, body) = response.split_once("\r\n\r\n").unwrap();
        let status: u16 = head
            .lines()
            .next()
            .unwrap()
            .split_whitespace()
            .nth(1)
            .unwrap()
            .parse()
            .unwrap();
        (status, head.to_string(), body.to_string())
    }

    fn build_multipart_post(
        addr: SocketAddr,
        path: &str,
        extra_headers: &[(&str, &str)],
        fields: &[(&str, &str)],
        wav: &[u8],
    ) -> Vec<u8> {
        let boundary = "handyTestBoundary";
        let mut body = Vec::new();
        for (name, val) in fields {
            body.extend_from_slice(
                format!(
                    "--{boundary}\r\nContent-Disposition: form-data; name=\"{name}\"\r\n\r\n{val}\r\n"
                )
                .as_bytes(),
            );
        }
        body.extend_from_slice(
            format!(
                "--{boundary}\r\nContent-Disposition: form-data; name=\"file\"; filename=\"clip.wav\"\r\nContent-Type: audio/wav\r\n\r\n"
            )
            .as_bytes(),
        );
        body.extend_from_slice(wav);
        body.extend_from_slice(format!("\r\n--{boundary}--\r\n").as_bytes());

        let mut req = format!(
            "POST {path} HTTP/1.1\r\nHost: {addr}\r\nContent-Type: multipart/form-data; boundary={boundary}\r\nContent-Length: {}\r\n",
            body.len()
        );
        for (k, v) in extra_headers {
            req.push_str(&format!("{k}: {v}\r\n"));
        }
        req.push_str("\r\n");
        let mut raw = req.into_bytes();
        raw.extend_from_slice(&body);
        raw
    }

    #[test]
    fn root_health_and_models_endpoints_respond_over_tcp() {
        let gate = Arc::new(EngineGate::default());
        let backend = Arc::new(MockBackend::new("parakeet-unified-en-0.6b"));
        let server = RunningServer::start(LocalApiConfig::new(0, vec![]), gate, backend).unwrap();
        let addr = server.bound_addr();

        let (status, _, body) = send_raw(
            addr,
            format!("GET / HTTP/1.1\r\nHost: {addr}\r\n\r\n").as_bytes(),
        );
        assert_eq!(status, 200);
        let root_json: serde_json::Value = serde_json::from_str(&body).unwrap();
        assert_eq!(root_json["service"], "handy");

        let (status, _, body) = send_raw(
            addr,
            format!("GET /health HTTP/1.1\r\nHost: {addr}\r\n\r\n").as_bytes(),
        );
        assert_eq!(status, 200);
        let health_json: serde_json::Value = serde_json::from_str(&body).unwrap();
        assert_eq!(health_json["model"], "parakeet-unified-en-0.6b");
        assert_eq!(health_json["model_loaded"], true);
        assert_eq!(health_json["dictation_active"], false);

        let (status, _, body) = send_raw(
            addr,
            format!("GET /v1/models HTTP/1.1\r\nHost: {addr}\r\n\r\n").as_bytes(),
        );
        assert_eq!(status, 200);
        let models_json: serde_json::Value = serde_json::from_str(&body).unwrap();
        assert_eq!(models_json["object"], "list");
        assert_eq!(models_json["data"][0]["id"], "parakeet-unified-en-0.6b");

        server.stop();
    }

    #[test]
    fn transcriptions_endpoint_decodes_wav_and_supports_formats() {
        let gate = Arc::new(EngineGate::default());
        let backend = Arc::new(MockBackend::new("parakeet-unified-en-0.6b"));
        let server = RunningServer::start(LocalApiConfig::new(0, vec![]), gate, backend).unwrap();
        let addr = server.bound_addr();
        let wav = make_wav_bytes(16_000);

        // JSON response with Screenpipe-style fields (`whisper-1`, `context`, `prompt`).
        let raw = build_multipart_post(
            addr,
            "/v1/audio/transcriptions",
            &[],
            &[
                ("model", "whisper-1"),
                ("language", "en"),
                ("prompt", "Screenpipe"),
                ("context", "Screenpipe"),
                ("response_format", "json"),
            ],
            &wav,
        );
        let (status, _, body) = send_raw(addr, &raw);
        assert_eq!(status, 200);
        let json: serde_json::Value = serde_json::from_str(&body).unwrap();
        assert_eq!(
            json["text"],
            "transcribed 16000 samples (lang=en, prompt=Screenpipe)"
        );

        // Plain text format.
        let raw = build_multipart_post(
            addr,
            "/v1/audio/transcriptions",
            &[],
            &[("response_format", "text")],
            &wav,
        );
        let (status, _, body) = send_raw(addr, &raw);
        assert_eq!(status, 200);
        assert!(body.contains("transcribed 16000 samples"));

        // Verbose JSON format.
        let raw = build_multipart_post(
            addr,
            "/v1/audio/transcriptions",
            &[],
            &[("response_format", "verbose_json")],
            &wav,
        );
        let (status, _, body) = send_raw(addr, &raw);
        assert_eq!(status, 200);
        let vjson: serde_json::Value = serde_json::from_str(&body).unwrap();
        assert_eq!(vjson["task"], "transcribe");
        assert_eq!(vjson["duration"], 1.0);
        assert_eq!(vjson["segments"].as_array().unwrap().len(), 1);

        // Unknown model returns 400 invalid_request_error.
        let raw = build_multipart_post(
            addr,
            "/v1/audio/transcriptions",
            &[],
            &[("model", "whisper-large-v3")],
            &wav,
        );
        let (status, _, body) = send_raw(addr, &raw);
        assert_eq!(status, 400);
        let err_json: serde_json::Value = serde_json::from_str(&body).unwrap();
        assert_eq!(err_json["error"]["code"], "model_not_active");

        server.stop();
    }

    #[test]
    fn dictation_timeout_returns_429_with_retry_after() {
        let gate = Arc::new(EngineGate::default());
        gate.set_dictation_active(true);

        let mut cfg = LocalApiConfig::new(0, vec!["screenpipe".to_string()]);
        cfg.max_wait = Duration::from_millis(80);
        let backend = Arc::new(MockBackend::new("parakeet-unified-en-0.6b"));
        let server = RunningServer::start(cfg, Arc::clone(&gate), backend).unwrap();
        let addr = server.bound_addr();
        let wav = make_wav_bytes(1600);

        let raw = build_multipart_post(
            addr,
            "/v1/audio/transcriptions",
            &[("User-Agent", "screenpipe/0.3")],
            &[("model", "whisper-1")],
            &wav,
        );
        let (status, head, body) = send_raw(addr, &raw);
        assert_eq!(status, 429);
        assert!(head.contains("Retry-After: 2"));
        let err_json: serde_json::Value = serde_json::from_str(&body).unwrap();
        assert_eq!(err_json["error"]["code"], "engine_busy");

        server.stop();
    }

    #[test]
    fn low_priority_user_agent_yields_to_normal_http_client() {
        let gate = Arc::new(EngineGate::default());
        gate.set_dictation_active(true);

        let mut backend = MockBackend::new("parakeet-unified-en-0.6b");
        backend.delay = Duration::from_millis(30);
        let calls = Arc::clone(&backend.calls);

        let server = RunningServer::start(
            LocalApiConfig::new(0, vec!["screenpipe".to_string()]),
            Arc::clone(&gate),
            Arc::new(backend),
        )
        .unwrap();
        let addr = server.bound_addr();
        let wav = make_wav_bytes(1600);

        // Queue low-priority Screenpipe request first.
        let low_raw = build_multipart_post(
            addr,
            "/v1/audio/transcriptions",
            &[("User-Agent", "screenpipe/1.0")],
            &[("prompt", "low-client")],
            &wav,
        );
        let low_handle = thread::spawn(move || send_raw(addr, &low_raw));

        let deadline = Instant::now() + Duration::from_secs(2);
        while gate.snapshot().queue_depth < 1 && Instant::now() < deadline {
            thread::sleep(Duration::from_millis(10));
        }
        assert_eq!(gate.snapshot().queue_depth, 1);

        // Queue normal-priority client second.
        let normal_raw = build_multipart_post(
            addr,
            "/v1/audio/transcriptions",
            &[("User-Agent", "curl/8.5")],
            &[("prompt", "normal-client")],
            &wav,
        );
        let normal_handle = thread::spawn(move || send_raw(addr, &normal_raw));

        let deadline = Instant::now() + Duration::from_secs(2);
        while gate.snapshot().queue_depth < 2 && Instant::now() < deadline {
            thread::sleep(Duration::from_millis(10));
        }
        assert_eq!(gate.snapshot().queue_depth, 2);

        // Release interactive dictation: normal client must run before low client.
        gate.set_dictation_active(false);
        let (normal_status, _, _) = normal_handle.join().unwrap();
        let (low_status, _, _) = low_handle.join().unwrap();
        assert_eq!(normal_status, 200);
        assert_eq!(low_status, 200);
        assert_eq!(*calls.lock().unwrap(), vec!["normal-client", "low-client"]);

        server.stop();
    }

    #[test]
    fn rejects_non_loopback_host_header_with_403() {
        let gate = Arc::new(EngineGate::default());
        let backend = Arc::new(MockBackend::new("parakeet-unified-en-0.6b"));
        let server = RunningServer::start(LocalApiConfig::new(0, vec![]), gate, backend).unwrap();
        let addr = server.bound_addr();

        let (status, _, body) = send_raw(addr, b"GET /health HTTP/1.1\r\nHost: evil.com\r\n\r\n");
        assert_eq!(status, 403);
        let err_json: serde_json::Value = serde_json::from_str(&body).unwrap();
        assert_eq!(err_json["error"]["code"], "forbidden_host");

        server.stop();
    }
}
