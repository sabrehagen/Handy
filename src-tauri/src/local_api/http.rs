//! Minimal, dependency-free HTTP/1.1 and RFC 7578 `multipart/form-data`
//! codec for Handy's loopback local API server.

use serde::Serialize;
use std::io::{BufRead, BufReader, Read, Write};

/// Maximum total size of HTTP request line + headers (16 KiB).
pub const MAX_HEADER_BYTES: usize = 16 * 1024;

/// Maximum number of HTTP headers per request.
pub const MAX_HEADERS: usize = 64;

/// Maximum request body size (100 MiB) to guard memory against huge uploads.
pub const MAX_BODY_BYTES: usize = 100 * 1024 * 1024;

/// Parsed HTTP/1.1 request.
#[derive(Debug, Clone)]
pub struct HttpRequest {
    pub method: String,
    pub path: String,
    pub query: Option<String>,
    pub headers: Vec<(String, String)>,
    pub body: Vec<u8>,
}

impl HttpRequest {
    /// Returns the first header value matching `name` (ASCII case-insensitive).
    pub fn header(&self, name: &str) -> Option<&str> {
        self.headers
            .iter()
            .find(|(k, _)| k.eq_ignore_ascii_case(name))
            .map(|(_, v)| v.as_str())
    }
}

/// Reason reading/validating an HTTP request failed before routing.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum HttpReadError {
    /// Client closed the connection before sending a request.
    EmptyConnection,
    /// Malformed HTTP syntax or missing required framing headers.
    BadRequest(String),
    /// Non-loopback `Host` header (DNS rebinding guard).
    ForbiddenHost(String),
    /// Request body exceeded `max_body_bytes`.
    PayloadTooLarge(usize),
    /// Underlying socket read error or timeout.
    Io(String),
}

/// Outgoing HTTP/1.1 response.
#[derive(Debug, Clone)]
pub struct HttpResponse {
    pub status: u16,
    pub reason: &'static str,
    pub content_type: &'static str,
    pub headers: Vec<(String, String)>,
    pub body: Vec<u8>,
}

impl HttpResponse {
    pub fn json<T: Serialize>(status: u16, reason: &'static str, payload: &T) -> Self {
        let body = serde_json::to_vec(payload).unwrap_or_else(|_| b"{}".to_vec());
        Self {
            status,
            reason,
            content_type: "application/json; charset=utf-8",
            headers: Vec::new(),
            body,
        }
    }

    pub fn text(status: u16, reason: &'static str, text: String) -> Self {
        Self {
            status,
            reason,
            content_type: "text/plain; charset=utf-8",
            headers: Vec::new(),
            body: text.into_bytes(),
        }
    }

    pub fn openai_error(
        status: u16,
        reason: &'static str,
        message: impl Into<String>,
        error_type: &'static str,
        param: Option<&'static str>,
        code: &'static str,
    ) -> Self {
        #[derive(Serialize)]
        struct ErrorEnvelope<'a> {
            error: ErrorBody<'a>,
        }
        #[derive(Serialize)]
        struct ErrorBody<'a> {
            message: String,
            #[serde(rename = "type")]
            error_type: &'a str,
            param: Option<&'a str>,
            code: &'a str,
        }

        Self::json(
            status,
            reason,
            &ErrorEnvelope {
                error: ErrorBody {
                    message: message.into(),
                    error_type,
                    param,
                    code,
                },
            },
        )
    }

    pub fn with_header(mut self, name: impl Into<String>, value: impl Into<String>) -> Self {
        self.headers.push((name.into(), value.into()));
        self
    }

    pub fn write_to<W: Write>(&self, writer: &mut W) -> std::io::Result<()> {
        write!(
            writer,
            "HTTP/1.1 {} {}\r\nContent-Type: {}\r\nContent-Length: {}\r\nConnection: close\r\n",
            self.status,
            self.reason,
            self.content_type,
            self.body.len()
        )?;
        for (name, value) in &self.headers {
            write!(writer, "{}: {}\r\n", name, value)?;
        }
        writer.write_all(b"\r\n")?;
        writer.write_all(&self.body)?;
        writer.flush()
    }
}

/// Validates that an HTTP `Host` header targets a loopback address (`localhost`,
/// `127.0.0.1`, or `[::1]`, with optional numeric `:port`), blocking browser
/// DNS rebinding attacks against the local server.
pub fn is_loopback_host(host: &str) -> bool {
    let trimmed = host.trim();
    if trimmed.is_empty() {
        return false;
    }

    if let Some(rest) = trimmed.strip_prefix('[') {
        let Some((addr, after)) = rest.split_once(']') else {
            return false;
        };
        if addr != "::1" {
            return false;
        }
        return after.is_empty() || valid_port_suffix(after);
    }

    let (hostname, port_suffix) = match trimmed.rsplit_once(':') {
        Some((h, p)) => (h, Some(p)),
        None => (trimmed, None),
    };
    if let Some(port) = port_suffix {
        if port.is_empty() || !port.bytes().all(|b| b.is_ascii_digit()) {
            return false;
        }
    }

    hostname.eq_ignore_ascii_case("localhost") || hostname == "127.0.0.1"
}

fn valid_port_suffix(suffix: &str) -> bool {
    suffix
        .strip_prefix(':')
        .is_some_and(|p| !p.is_empty() && p.bytes().all(|b| b.is_ascii_digit()))
}

/// Reads a single HTTP/1.1 request from `stream`, handling `Host` validation,
/// `Expect: 100-continue`, `Content-Length`, and `Transfer-Encoding: chunked`.
pub fn read_http_request<S: Read + Write>(
    stream: &mut S,
    max_body_bytes: usize,
) -> Result<HttpRequest, HttpReadError> {
    let mut reader = BufReader::new(stream);
    let mut total_header_bytes = 0usize;

    let request_line = read_line_limited(&mut reader, MAX_HEADER_BYTES)?;
    let Some(request_line) = request_line else {
        return Err(HttpReadError::EmptyConnection);
    };
    total_header_bytes += request_line.len();

    let mut parts = request_line.split_whitespace();
    let method = parts
        .next()
        .ok_or_else(|| HttpReadError::BadRequest("Missing HTTP method".to_string()))?
        .to_string();
    let target = parts
        .next()
        .ok_or_else(|| HttpReadError::BadRequest("Missing HTTP request target".to_string()))?;
    let version = parts
        .next()
        .ok_or_else(|| HttpReadError::BadRequest("Missing HTTP version".to_string()))?;
    if parts.next().is_some() || !version.starts_with("HTTP/1.") {
        return Err(HttpReadError::BadRequest(format!(
            "Unsupported HTTP request line: {}",
            request_line
        )));
    }

    let (path, query) = match target.split_once('?') {
        Some((p, q)) => (p.to_string(), Some(q.to_string())),
        None => (target.to_string(), None),
    };

    let mut headers = Vec::new();
    loop {
        if total_header_bytes >= MAX_HEADER_BYTES {
            return Err(HttpReadError::BadRequest(
                "HTTP headers exceed maximum allowed size".to_string(),
            ));
        }
        let Some(line) = read_line_limited(&mut reader, MAX_HEADER_BYTES - total_header_bytes)?
        else {
            return Err(HttpReadError::BadRequest(
                "Unexpected EOF while reading HTTP headers".to_string(),
            ));
        };
        total_header_bytes += line.len() + 2;
        if line.is_empty() {
            break;
        }
        if headers.len() >= MAX_HEADERS {
            return Err(HttpReadError::BadRequest(
                "Too many HTTP headers".to_string(),
            ));
        }
        let Some((name, value)) = line.split_once(':') else {
            return Err(HttpReadError::BadRequest(format!(
                "Malformed HTTP header: {}",
                line
            )));
        };
        let name = name.trim();
        if name.is_empty() {
            return Err(HttpReadError::BadRequest(
                "Empty HTTP header name".to_string(),
            ));
        }
        headers.push((name.to_string(), value.trim().to_string()));
    }

    // DNS rebinding protection: validate Host header when present, and require
    // it for HTTP/1.1 requests.
    let host_header = headers
        .iter()
        .find(|(k, _)| k.eq_ignore_ascii_case("host"))
        .map(|(_, v)| v.as_str());
    match host_header {
        Some(host) if !is_loopback_host(host) => {
            return Err(HttpReadError::ForbiddenHost(host.to_string()));
        }
        None if version == "HTTP/1.1" => {
            return Err(HttpReadError::BadRequest(
                "Missing Host header in HTTP/1.1 request".to_string(),
            ));
        }
        _ => {}
    }

    let is_chunked = headers.iter().any(|(k, v)| {
        k.eq_ignore_ascii_case("transfer-encoding") && v.to_ascii_lowercase().contains("chunked")
    });
    let content_length = match headers
        .iter()
        .find(|(k, _)| k.eq_ignore_ascii_case("content-length"))
    {
        Some((_, v)) => {
            let parsed = v.parse::<usize>().map_err(|_| {
                HttpReadError::BadRequest(format!("Invalid Content-Length header: {}", v))
            })?;
            Some(parsed)
        }
        None => None,
    };

    if let Some(len) = content_length {
        if len > max_body_bytes {
            return Err(HttpReadError::PayloadTooLarge(max_body_bytes));
        }
    }

    // Honor `Expect: 100-continue` (sent by `curl -F` on larger uploads) only
    // after headers and Content-Length pass validation.
    let expects_continue = headers.iter().any(|(k, v)| {
        k.eq_ignore_ascii_case("expect") && v.trim().eq_ignore_ascii_case("100-continue")
    });
    if expects_continue && (is_chunked || content_length.unwrap_or(0) > 0) {
        let inner = reader.get_mut();
        inner
            .write_all(b"HTTP/1.1 100 Continue\r\n\r\n")
            .and_then(|()| inner.flush())
            .map_err(|e| HttpReadError::Io(e.to_string()))?;
    }

    let body = if is_chunked {
        read_chunked_body(&mut reader, max_body_bytes)?
    } else if let Some(len) = content_length {
        let mut buf = vec![0u8; len];
        reader
            .read_exact(&mut buf)
            .map_err(|e| HttpReadError::Io(format!("Failed reading request body: {}", e)))?;
        buf
    } else {
        Vec::new()
    };

    Ok(HttpRequest {
        method,
        path,
        query,
        headers,
        body,
    })
}

fn read_line_limited<R: BufRead>(
    reader: &mut R,
    max_len: usize,
) -> Result<Option<String>, HttpReadError> {
    let mut raw = Vec::new();
    let mut total = 0usize;
    loop {
        let available = reader
            .fill_buf()
            .map_err(|e| HttpReadError::Io(e.to_string()))?;
        if available.is_empty() {
            if raw.is_empty() {
                return Ok(None);
            }
            break;
        }
        if let Some(pos) = available.iter().position(|&b| b == b'\n') {
            let take = pos + 1;
            if total + take > max_len {
                return Err(HttpReadError::BadRequest(
                    "HTTP header line exceeds maximum length".to_string(),
                ));
            }
            raw.extend_from_slice(&available[..take]);
            reader.consume(take);
            break;
        } else {
            let take = available.len();
            if total + take > max_len {
                return Err(HttpReadError::BadRequest(
                    "HTTP header line exceeds maximum length".to_string(),
                ));
            }
            raw.extend_from_slice(available);
            total += take;
            reader.consume(take);
        }
    }

    while matches!(raw.last(), Some(b'\n' | b'\r')) {
        raw.pop();
    }
    String::from_utf8(raw)
        .map(Some)
        .map_err(|_| HttpReadError::BadRequest("HTTP headers must be valid UTF-8".to_string()))
}

fn read_chunked_body<R: BufRead>(
    reader: &mut R,
    max_body_bytes: usize,
) -> Result<Vec<u8>, HttpReadError> {
    let mut body = Vec::new();
    loop {
        let Some(size_line) = read_line_limited(reader, 1024)? else {
            return Err(HttpReadError::BadRequest(
                "Unexpected EOF reading chunked transfer size".to_string(),
            ));
        };
        let hex = size_line.split(';').next().unwrap_or("").trim();
        let chunk_size = usize::from_str_radix(hex, 16).map_err(|_| {
            HttpReadError::BadRequest(format!("Invalid chunk size: {}", size_line))
        })?;

        if chunk_size == 0 {
            // Drain optional trailing headers until blank line.
            loop {
                match read_line_limited(reader, 1024)? {
                    Some(line) if line.is_empty() => break,
                    Some(_) => continue,
                    None => break,
                }
            }
            break;
        }

        if body.len().saturating_add(chunk_size) > max_body_bytes {
            return Err(HttpReadError::PayloadTooLarge(max_body_bytes));
        }

        let start = body.len();
        body.resize(start + chunk_size, 0);
        reader
            .read_exact(&mut body[start..])
            .map_err(|e| HttpReadError::Io(format!("Failed reading chunk data: {}", e)))?;

        // Consume the CRLF (or LF) terminating the chunk payload.
        let mut crlf = [0u8; 1];
        reader
            .read_exact(&mut crlf)
            .map_err(|e| HttpReadError::Io(format!("Failed reading chunk terminator: {}", e)))?;
        if crlf[0] == b'\r' {
            let mut lf = [0u8; 1];
            reader
                .read_exact(&mut lf)
                .map_err(|e| HttpReadError::Io(format!("Failed reading chunk LF: {}", e)))?;
            if lf[0] != b'\n' {
                return Err(HttpReadError::BadRequest(
                    "Invalid chunk terminator".to_string(),
                ));
            }
        } else if crlf[0] != b'\n' {
            return Err(HttpReadError::BadRequest(
                "Invalid chunk terminator".to_string(),
            ));
        }
    }
    Ok(body)
}

/// One part extracted from a `multipart/form-data` request body.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MultipartPart {
    pub name: String,
    pub filename: Option<String>,
    pub content_type: Option<String>,
    pub data: Vec<u8>,
}

/// Extracts the `boundary` parameter from a `multipart/form-data` Content-Type.
pub fn extract_multipart_boundary(content_type: &str) -> Result<String, String> {
    let mut segments = content_type.split(';');
    let media_type = segments.next().unwrap_or("").trim();
    if !media_type.eq_ignore_ascii_case("multipart/form-data") {
        return Err(format!(
            "Expected Content-Type multipart/form-data, got '{}'",
            media_type
        ));
    }

    for param in segments {
        let Some((key, raw_value)) = param.split_once('=') else {
            continue;
        };
        if key.trim().eq_ignore_ascii_case("boundary") {
            let value = raw_value.trim();
            let unquoted = value
                .strip_prefix('"')
                .and_then(|v| v.strip_suffix('"'))
                .unwrap_or(value);
            if unquoted.is_empty() {
                return Err("Multipart boundary is empty".to_string());
            }
            return Ok(unquoted.to_string());
        }
    }

    Err("Missing boundary parameter in Content-Type".to_string())
}

/// Parses a binary-safe RFC 7578 `multipart/form-data` payload.
pub fn parse_multipart(content_type: &str, body: &[u8]) -> Result<Vec<MultipartPart>, String> {
    let boundary = extract_multipart_boundary(content_type)?;
    let delimiter = format!("--{}", boundary).into_bytes();

    let Some(first_pos) = find_bytes(body, &delimiter) else {
        return Err("Multipart boundary not found in request body".to_string());
    };

    let mut cursor = first_pos + delimiter.len();
    let mut parts = Vec::new();

    loop {
        if cursor + 2 <= body.len() && &body[cursor..cursor + 2] == b"--" {
            break;
        }
        if cursor + 2 <= body.len() && &body[cursor..cursor + 2] == b"\r\n" {
            cursor += 2;
        } else if cursor < body.len() && body[cursor] == b'\n' {
            cursor += 1;
        } else {
            return Err("Malformed multipart boundary line".to_string());
        }

        let remaining = &body[cursor..];
        let (headers_end, sep_len) = if let Some(pos) = find_bytes(remaining, b"\r\n\r\n") {
            (pos, 4)
        } else if let Some(pos) = find_bytes(remaining, b"\n\n") {
            (pos, 2)
        } else {
            return Err("Malformed multipart part headers".to_string());
        };

        let header_bytes = &remaining[..headers_end];
        let header_str = std::str::from_utf8(header_bytes)
            .map_err(|_| "Multipart part headers must be valid UTF-8".to_string())?;
        let (name, filename, part_content_type) = parse_part_headers(header_str)?;

        let data_start = cursor + headers_end + sep_len;
        let search_slice = &body[data_start..];
        let Some((data_end_rel, next_delim_rel)) = find_next_boundary(search_slice, &delimiter)
        else {
            return Err("Unterminated multipart part".to_string());
        };

        let data = search_slice[..data_end_rel].to_vec();
        parts.push(MultipartPart {
            name,
            filename,
            content_type: part_content_type,
            data,
        });

        cursor = data_start + next_delim_rel + delimiter.len();
    }

    Ok(parts)
}

fn find_next_boundary(slice: &[u8], delimiter: &[u8]) -> Option<(usize, usize)> {
    // A boundary immediately following an empty part can begin at offset 0.
    if slice.starts_with(delimiter) && is_boundary_end(slice, delimiter.len()) {
        return Some((0, 0));
    }
    let mut offset = 0usize;
    while offset < slice.len() {
        let rel = find_bytes(&slice[offset..], delimiter)?;
        let pos = offset + rel;
        if is_boundary_end(slice, pos + delimiter.len()) {
            if pos >= 2 && &slice[pos - 2..pos] == b"\r\n" {
                return Some((pos - 2, pos));
            }
            if pos >= 1 && slice[pos - 1] == b'\n' {
                return Some((pos - 1, pos));
            }
        }
        offset = pos + 1;
    }
    None
}

fn is_boundary_end(slice: &[u8], after_delim: usize) -> bool {
    let rest = &slice[after_delim..];
    rest.is_empty()
        || rest.starts_with(b"\r\n")
        || rest.starts_with(b"\n")
        || rest.starts_with(b"--")
}

fn parse_part_headers(raw: &str) -> Result<(String, Option<String>, Option<String>), String> {
    let mut name: Option<String> = None;
    let mut filename: Option<String> = None;
    let mut content_type: Option<String> = None;

    for line in raw.lines() {
        let line = line.trim();
        if line.is_empty() {
            continue;
        }
        let Some((key, value)) = line.split_once(':') else {
            continue;
        };
        let key = key.trim();
        let value = value.trim();
        if key.eq_ignore_ascii_case("content-disposition") {
            for param in value.split(';').skip(1) {
                let Some((pk, pv)) = param.split_once('=') else {
                    continue;
                };
                let pk = pk.trim();
                let pv = unquote_param(pv.trim());
                if pk.eq_ignore_ascii_case("name") {
                    name = Some(pv);
                } else if pk.eq_ignore_ascii_case("filename") {
                    filename = Some(pv);
                }
            }
        } else if key.eq_ignore_ascii_case("content-type") {
            content_type = Some(value.to_string());
        }
    }

    let name = name.ok_or_else(|| "Multipart part missing Content-Disposition name".to_string())?;
    Ok((name, filename, content_type))
}

fn unquote_param(value: &str) -> String {
    if let Some(inner) = value.strip_prefix('"').and_then(|v| v.strip_suffix('"')) {
        inner.replace("\\\"", "\"").replace("\\\\", "\\")
    } else {
        value.to_string()
    }
}

fn find_bytes(haystack: &[u8], needle: &[u8]) -> Option<usize> {
    if needle.is_empty() || needle.len() > haystack.len() {
        return None;
    }
    haystack.windows(needle.len()).position(|w| w == needle)
}

/// Infers a Symphonia file-extension hint from a multipart part's filename or
/// MIME type.
pub fn infer_audio_extension(filename: Option<&str>, content_type: Option<&str>) -> Option<String> {
    if let Some(name) = filename {
        if let Some(ext) = std::path::Path::new(name)
            .extension()
            .and_then(|e| e.to_str())
            .map(|e| e.trim().to_ascii_lowercase())
            .filter(|e| !e.is_empty())
        {
            return Some(ext);
        }
    }

    let mime = content_type?
        .split(';')
        .next()
        .unwrap_or("")
        .trim()
        .to_ascii_lowercase();
    let ext = match mime.as_str() {
        "audio/wav" | "audio/wave" | "audio/x-wav" | "audio/vnd.wave" => "wav",
        "audio/mpeg" | "audio/mp3" => "mp3",
        "audio/flac" | "audio/x-flac" => "flac",
        "audio/ogg" | "application/ogg" => "ogg",
        "audio/opus" => "opus",
        "audio/webm" | "video/webm" => "webm",
        "audio/mp4" | "audio/m4a" | "audio/x-m4a" | "audio/aac" => "m4a",
        "audio/aiff" | "audio/x-aiff" => "aiff",
        _ => return None,
    };
    Some(ext.to_string())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Cursor;

    struct MemoryStream {
        read: Cursor<Vec<u8>>,
        written: Vec<u8>,
    }

    impl MemoryStream {
        fn new(input: Vec<u8>) -> Self {
            Self {
                read: Cursor::new(input),
                written: Vec::new(),
            }
        }
    }

    impl Read for MemoryStream {
        fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
            self.read.read(buf)
        }
    }

    impl Write for MemoryStream {
        fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
            self.written.extend_from_slice(buf);
            Ok(buf.len())
        }

        fn flush(&mut self) -> std::io::Result<()> {
            Ok(())
        }
    }

    #[test]
    fn host_guard_allows_only_loopback_hosts() {
        assert!(is_loopback_host("127.0.0.1"));
        assert!(is_loopback_host("127.0.0.1:8178"));
        assert!(is_loopback_host("localhost"));
        assert!(is_loopback_host("LOCALHOST:8178"));
        assert!(is_loopback_host("[::1]"));
        assert!(is_loopback_host("[::1]:8178"));

        assert!(!is_loopback_host(""));
        assert!(!is_loopback_host("evil.com"));
        assert!(!is_loopback_host("localhost.evil.com:8178"));
        assert!(!is_loopback_host("127.0.0.1.evil.com"));
        assert!(!is_loopback_host("0.0.0.0:8178"));
        assert!(!is_loopback_host("127.0.0.1:abc"));
    }

    #[test]
    fn reads_chunked_request_with_expect_continue() {
        let raw = concat!(
            "POST /v1/audio/transcriptions HTTP/1.1\r\n",
            "Host: 127.0.0.1:8178\r\n",
            "Expect: 100-continue\r\n",
            "Transfer-Encoding: chunked\r\n",
            "\r\n",
            "5\r\nhello\r\n",
            "6\r\n world\r\n",
            "0\r\n\r\n"
        );
        let mut stream = MemoryStream::new(raw.as_bytes().to_vec());
        let req = read_http_request(&mut stream, MAX_BODY_BYTES).unwrap();
        assert_eq!(req.method, "POST");
        assert_eq!(req.path, "/v1/audio/transcriptions");
        assert_eq!(req.body, b"hello world");
        assert_eq!(stream.written, b"HTTP/1.1 100 Continue\r\n\r\n");
    }

    #[test]
    fn rejects_non_loopback_host() {
        let raw = "GET /health HTTP/1.1\r\nHost: attacker.example:8178\r\n\r\n";
        let mut stream = MemoryStream::new(raw.as_bytes().to_vec());
        let err = read_http_request(&mut stream, MAX_BODY_BYTES).unwrap_err();
        assert_eq!(
            err,
            HttpReadError::ForbiddenHost("attacker.example:8178".to_string())
        );
    }

    #[test]
    fn rejects_oversized_content_length() {
        let raw = "POST /v1/audio/transcriptions HTTP/1.1\r\nHost: localhost:8178\r\nContent-Length: 2048\r\n\r\n";
        let mut stream = MemoryStream::new(raw.as_bytes().to_vec());
        let err = read_http_request(&mut stream, 1024).unwrap_err();
        assert_eq!(err, HttpReadError::PayloadTooLarge(1024));
    }

    #[test]
    fn parses_binary_multipart_form_data() {
        let binary_audio: Vec<u8> = vec![0x52, 0x49, 0x46, 0x46, 0x00, 0xff, 0x0d, 0x0a, 0x42];
        let mut body = Vec::new();
        body.extend_from_slice(
            b"--bound123\r\nContent-Disposition: form-data; name=\"model\"\r\n\r\nwhisper-1\r\n",
        );
        body.extend_from_slice(
            b"--bound123\r\nContent-Disposition: form-data; name=\"file\"; filename=\"audio.wav\"\r\nContent-Type: audio/wav\r\n\r\n",
        );
        body.extend_from_slice(&binary_audio);
        body.extend_from_slice(b"\r\n--bound123--\r\n");

        let parts = parse_multipart("multipart/form-data; boundary=\"bound123\"", &body).unwrap();
        assert_eq!(parts.len(), 2);
        assert_eq!(parts[0].name, "model");
        assert_eq!(parts[0].data, b"whisper-1");
        assert_eq!(parts[1].name, "file");
        assert_eq!(parts[1].filename.as_deref(), Some("audio.wav"));
        assert_eq!(parts[1].content_type.as_deref(), Some("audio/wav"));
        assert_eq!(parts[1].data, binary_audio);
    }

    #[test]
    fn infers_audio_extension_from_filename_or_mime() {
        assert_eq!(
            infer_audio_extension(Some("clip.MP3"), Some("application/octet-stream")).as_deref(),
            Some("mp3")
        );
        assert_eq!(
            infer_audio_extension(None, Some("audio/wav; charset=binary")).as_deref(),
            Some("wav")
        );
        assert_eq!(
            infer_audio_extension(Some("upload"), Some("audio/mpeg")).as_deref(),
            Some("mp3")
        );
        assert_eq!(infer_audio_extension(None, None), None);
    }
}
