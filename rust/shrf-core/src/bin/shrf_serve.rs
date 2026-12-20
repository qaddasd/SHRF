//! Zero-dependency multi-client HTTP/1.1 OpenAI-compatible inference server for SHRF.
//!
//! Endpoints:
//!   GET  /health
//!   GET  /v1/models
//!   POST /v1/completions      (JSON or `stream: true` SSE)
//!   POST /v1/chat/completions (JSON or `stream: true` SSE)
//!
//! Usage:
//!   shrf-serve --self-test
//!   shrf-serve --model <dir> [--tokenizer <path>] [--quant f32|q8|q4] [--host 127.0.0.1] [--port 8080]
use std::io::{self, BufRead, BufReader, Read, Write};
use std::net::{Shutdown, TcpListener, TcpStream};
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::mpsc::{self, TrySendError};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use shrf_core::engine::DecoderEngine;
use shrf_core::episodic::os_random_sip_keys;
use shrf_core::json::{json_escape, parse_json, JsonVal};
use shrf_core::loader::{build_synthetic_model, load_model_dir};
use shrf_core::quant::QuantMode;
use shrf_core::tokenizer::BpeTokenizer;

const MAX_CONCURRENT_CONNS: usize = 64;
const IO_TIMEOUT: Duration = Duration::from_secs(30);
const MAX_BODY_BYTES: usize = 16 * 1024 * 1024;
const MAX_TOKENS_LIMIT: usize = 4096;

struct ServerState {
    engine: Mutex<Box<DecoderEngine>>,
    tokenizer: BpeTokenizer,
    model_name: String,
    quant: QuantMode,
    vocab_size: usize,
    weight_bytes: usize,
    eos_token_ids: Vec<u32>,
    req_counter: AtomicU64,
    active_conns: AtomicUsize,
    max_conns: usize,
}

struct ConnGuard {
    state: Arc<ServerState>,
}

impl Drop for ConnGuard {
    fn drop(&mut self) {
        self.state.active_conns.fetch_sub(1, Ordering::AcqRel);
    }
}

fn try_acquire_conn(state: &Arc<ServerState>) -> Option<ConnGuard> {
    let mut cur = state.active_conns.load(Ordering::Acquire);
    loop {
        if cur >= state.max_conns {
            return None;
        }
        match state.active_conns.compare_exchange_weak(
            cur,
            cur + 1,
            Ordering::AcqRel,
            Ordering::Acquire,
        ) {
            Ok(_) => {
                return Some(ConnGuard {
                    state: Arc::clone(state),
                });
            }
            Err(actual) => cur = actual,
        }
    }
}

fn reject_overloaded(mut stream: TcpStream) {
    // Non-blocking best-effort 503 response so slow/stalled clients can never stall accept().
    let _ = stream.set_nonblocking(true);
    let _ = stream.set_nodelay(true);
    let body = r#"{"error":{"message":"server busy: maximum concurrent connections exceeded"}}"#;
    let resp = format!(
        "HTTP/1.1 503 Service Unavailable\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\nAccess-Control-Allow-Origin: *\r\n\r\n{body}",
        body.len()
    );
    let _ = stream.write(resp.as_bytes());
    let _ = stream.shutdown(Shutdown::Write);
}

fn dispatch_connection(stream: TcpStream, state: &Arc<ServerState>) {
    let Some(guard) = try_acquire_conn(state) else {
        reject_overloaded(stream);
        return;
    };
    let _ = stream.set_read_timeout(Some(IO_TIMEOUT));
    let _ = stream.set_write_timeout(Some(IO_TIMEOUT));
    let _ = stream.set_nodelay(true);
    let st = Arc::clone(state);
    if let Err(e) = std::thread::Builder::new()
        .name("shrf-http".into())
        .spawn(move || {
            let _guard = guard;
            handle_client(stream, st);
        })
    {
        eprintln!("connection worker spawn failed: {e}");
    }
}

fn unix_timestamp() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_secs())
}

struct HttpRequest {
    method: String,
    path: String,
    body: Vec<u8>,
}

enum HttpReadError {
    Empty,
    BadRequest(&'static str),
    PayloadTooLarge,
    NotImplemented(&'static str),
    Io,
}

const MAX_HTTP_HEADER_LINE: u64 = 8192;
const MAX_HTTP_HEADERS: usize = 64;

fn read_bounded_line<R: BufRead>(reader: &mut R, buf: &mut String) -> Result<usize, HttpReadError> {
    buf.clear();
    let n = reader
        .take(MAX_HTTP_HEADER_LINE + 1)
        .read_line(buf)
        .map_err(|_| HttpReadError::Io)?;
    if n as u64 > MAX_HTTP_HEADER_LINE && !buf.ends_with('\n') {
        return Err(HttpReadError::BadRequest(
            "HTTP header line exceeds 8 KiB limit",
        ));
    }
    Ok(n)
}

fn read_http_request(stream: &mut TcpStream) -> Result<HttpRequest, HttpReadError> {
    let deadline = Instant::now() + IO_TIMEOUT;
    let mut reader = BufReader::new(stream.try_clone().map_err(|_| HttpReadError::Io)?);
    let mut req_line = String::new();
    let n = read_bounded_line(&mut reader, &mut req_line)?;
    if n == 0 {
        return Err(HttpReadError::Empty);
    }
    let parts: Vec<&str> = req_line.split_whitespace().collect();
    if parts.len() != 3 || !parts[2].starts_with("HTTP/1.") {
        return Err(HttpReadError::BadRequest("malformed HTTP request line"));
    }
    let method = parts[0].to_string();
    let path = parts[1].split('?').next().unwrap_or(parts[1]).to_string();

    let mut content_length: Option<usize> = None;
    let mut header_count = 0usize;
    let mut line = String::new();
    loop {
        if Instant::now() > deadline {
            return Err(HttpReadError::Io);
        }
        header_count += 1;
        if header_count > MAX_HTTP_HEADERS {
            return Err(HttpReadError::BadRequest("too many HTTP headers"));
        }
        let bytes = read_bounded_line(&mut reader, &mut line)?;
        if bytes == 0 || line == "\r\n" || line == "\n" {
            break;
        }
        let Some((k, v)) = line.split_once(':') else {
            return Err(HttpReadError::BadRequest("malformed HTTP header"));
        };
        let key = k.trim();
        if key.eq_ignore_ascii_case("transfer-encoding") {
            return Err(HttpReadError::NotImplemented(
                "Transfer-Encoding is not supported",
            ));
        }
        if key.eq_ignore_ascii_case("content-length") {
            if content_length.is_some() {
                return Err(HttpReadError::BadRequest("duplicate Content-Length header"));
            }
            let cl: usize = v
                .trim()
                .parse()
                .map_err(|_| HttpReadError::BadRequest("invalid Content-Length header"))?;
            if cl > MAX_BODY_BYTES {
                return Err(HttpReadError::PayloadTooLarge);
            }
            content_length = Some(cl);
        }
    }
    let target_len = content_length.unwrap_or(0);
    // Read incrementally in 16 KiB chunks so an unfulfilled large Content-Length never pre-allocates RAM.
    let mut body = Vec::new();
    let mut remaining = target_len;
    let mut chunk = [0u8; 16 * 1024];
    while remaining > 0 {
        if Instant::now() > deadline {
            return Err(HttpReadError::Io);
        }
        let want = remaining.min(chunk.len());
        let got = reader
            .read(&mut chunk[..want])
            .map_err(|_| HttpReadError::Io)?;
        if got == 0 {
            return Err(HttpReadError::BadRequest("truncated request body"));
        }
        body.try_reserve(got)
            .map_err(|_| HttpReadError::PayloadTooLarge)?;
        body.extend_from_slice(&chunk[..got]);
        remaining -= got;
    }
    Ok(HttpRequest { method, path, body })
}

fn write_json_response(stream: &mut TcpStream, status: u16, reason: &str, json_body: &str) {
    let resp = format!(
        "HTTP/1.1 {status} {reason}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\nAccess-Control-Allow-Origin: *\r\n\r\n{}",
        json_body.len(),
        json_body
    );
    let _ = stream.write_all(resp.as_bytes());
    let _ = stream.flush();
}

fn write_sse_headers(stream: &mut TcpStream) -> io::Result<()> {
    let hdr = "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\nConnection: close\r\nAccess-Control-Allow-Origin: *\r\n\r\n";
    stream.write_all(hdr.as_bytes())?;
    stream.flush()
}

fn format_chat_prompt(messages: &[JsonVal]) -> String {
    let mut out = String::new();
    for msg in messages {
        let role = msg.get("role").and_then(JsonVal::as_str).unwrap_or("user");
        let content = msg.get("content").and_then(JsonVal::as_str).unwrap_or("");
        out.push_str(role);
        out.push_str(": ");
        out.push_str(content);
        out.push('\n');
    }
    out.push_str("assistant: ");
    out
}

enum SseEvent {
    Token(u32),
    Done { ok: bool, stopped_by_eos: bool },
}

fn format_sse_delta(
    is_chat: bool,
    id_str: &str,
    created: u64,
    model_esc: &str,
    text: &str,
) -> String {
    let delta_esc = json_escape(text);
    if is_chat {
        format!(
            "data: {{\"id\":\"{id_str}\",\"object\":\"chat.completion.chunk\",\"created\":{created},\"model\":{model_esc},\"choices\":[{{\"index\":0,\"delta\":{{\"content\":{delta_esc}}},\"finish_reason\":null}}]}}\n\n"
        )
    } else {
        format!(
            "data: {{\"id\":\"{id_str}\",\"object\":\"text_completion\",\"created\":{created},\"model\":{model_esc},\"choices\":[{{\"index\":0,\"text\":{delta_esc},\"finish_reason\":null}}]}}\n\n"
        )
    }
}

fn handle_completion(stream: &mut TcpStream, state: &Arc<ServerState>, body: &[u8], is_chat: bool) {
    let Ok(json) = parse_json(body) else {
        write_json_response(
            stream,
            400,
            "Bad Request",
            r#"{"error":{"message":"invalid JSON payload"}}"#,
        );
        return;
    };

    let prompt_text = if is_chat {
        match json.get("messages").and_then(JsonVal::as_arr) {
            Some(msgs) if !msgs.is_empty() => format_chat_prompt(msgs),
            _ => {
                write_json_response(
                    stream,
                    400,
                    "Bad Request",
                    r#"{"error":{"message":"missing or empty 'messages' array"}}"#,
                );
                return;
            }
        }
    } else {
        match json.get("prompt").and_then(JsonVal::as_str) {
            Some(p) => p.to_string(),
            None => {
                write_json_response(
                    stream,
                    400,
                    "Bad Request",
                    r#"{"error":{"message":"missing string 'prompt'"}}"#,
                );
                return;
            }
        }
    };

    let max_tokens = match json.get("max_tokens") {
        None | Some(JsonVal::Null) => 32usize,
        Some(v) => match v.as_usize() {
            Some(n) if (1..=MAX_TOKENS_LIMIT).contains(&n) => n,
            _ => {
                write_json_response(
                    stream,
                    400,
                    "Bad Request",
                    r#"{"error":{"message":"max_tokens must be an integer in [1, 4096]"}}"#,
                );
                return;
            }
        },
    };
    let temperature = match json.get("temperature") {
        None | Some(JsonVal::Null) => 0.0f32,
        Some(v) => match v.as_f64() {
            Some(t) if t.is_finite() && t >= 0.0 => t as f32,
            _ => {
                write_json_response(
                    stream,
                    400,
                    "Bad Request",
                    r#"{"error":{"message":"temperature must be finite and non-negative"}}"#,
                );
                return;
            }
        },
    };
    let top_k = match json.get("top_k") {
        None | Some(JsonVal::Null) => 0usize,
        Some(v) => match v.as_usize() {
            Some(k) => k,
            None => {
                write_json_response(
                    stream,
                    400,
                    "Bad Request",
                    r#"{"error":{"message":"top_k must be a non-negative integer"}}"#,
                );
                return;
            }
        },
    };
    let do_stream = match json.get("stream") {
        None | Some(JsonVal::Null) => false,
        Some(v) => match v.as_bool() {
            Some(b) => b,
            None => {
                write_json_response(
                    stream,
                    400,
                    "Bad Request",
                    r#"{"error":{"message":"stream must be a boolean"}}"#,
                );
                return;
            }
        },
    };

    let mut prompt_ids = state.tokenizer.encode(&prompt_text, false, false);
    if prompt_ids.is_empty() {
        if let Some(bos) = state.tokenizer.bos_token_id {
            prompt_ids.push(bos);
        } else {
            prompt_ids.push(0);
        }
    }
    if prompt_ids
        .iter()
        .any(|&id| (id as usize) >= state.vocab_size)
    {
        write_json_response(
            stream,
            400,
            "Bad Request",
            r#"{"error":{"message":"prompt contains token ID outside model vocabulary"}}"#,
        );
        return;
    }

    let req_id = state.req_counter.fetch_add(1, Ordering::Relaxed) + 1;
    let id_str = if is_chat {
        format!("chatcmpl-shrf-{req_id}")
    } else {
        format!("cmpl-shrf-{req_id}")
    };
    let created = unix_timestamp();
    let model_esc = json_escape(&state.model_name);
    let eos_ids: Vec<u32> = if !state.eos_token_ids.is_empty() {
        state.eos_token_ids.clone()
    } else if let Some(tok_eos) = state.tokenizer.eos_token_id {
        vec![tok_eos]
    } else {
        Vec::new()
    };

    if do_stream {
        if write_sse_headers(stream).is_err() {
            return;
        }
        // Decouple engine lock from TCP socket I/O via bounded non-blocking channel.
        let (tx, rx) = mpsc::sync_channel::<SseEvent>(max_tokens + 1);
        let st_gen = Arc::clone(state);
        let prompt_gen = prompt_ids.clone();
        let eos_gen = eos_ids.clone();
        let gen_handle = std::thread::Builder::new()
            .name("shrf-gen".into())
            .spawn(move || {
                let mut eng = st_gen.engine.lock().unwrap_or_else(|e| e.into_inner());
                eng.reset();
                let mut stopped_by_eos = false;
                let ok = eng.generate_stream_eos_slice(
                    &prompt_gen,
                    max_tokens,
                    &eos_gen,
                    temperature,
                    top_k,
                    |tid| {
                        if eos_gen.contains(&tid) {
                            stopped_by_eos = true;
                        }
                        match tx.try_send(SseEvent::Token(tid)) {
                            Ok(()) => true,
                            Err(TrySendError::Disconnected(_) | TrySendError::Full(_)) => false,
                        }
                    },
                );
                drop(eng);
                let _ = tx.try_send(SseEvent::Done { ok, stopped_by_eos });
            });

        let mut sdec = state.tokenizer.stream_decoder(true);
        let mut gen_count = 0usize;
        let mut write_failed = false;
        let mut ok_final = false;
        let mut stopped_by_eos_final = false;

        match gen_handle {
            Ok(handle) => {
                for ev in rx {
                    match ev {
                        SseEvent::Token(tid) => {
                            gen_count += 1;
                            let text = sdec.push(tid);
                            if !text.is_empty() {
                                let chunk =
                                    format_sse_delta(is_chat, &id_str, created, &model_esc, &text);
                                if stream.write_all(chunk.as_bytes()).is_err()
                                    || stream.flush().is_err()
                                {
                                    write_failed = true;
                                    break;
                                }
                            }
                        }
                        SseEvent::Done { ok, stopped_by_eos } => {
                            ok_final = ok;
                            stopped_by_eos_final = stopped_by_eos;
                            break;
                        }
                    }
                }
                if !write_failed {
                    let _ = handle.join();
                }
            }
            Err(_) => {
                // Fallback if OS cannot spawn generator thread: finish generation before writing SSE.
                let mut out_ids = Vec::with_capacity(max_tokens);
                let ok = {
                    let mut eng = state.engine.lock().unwrap_or_else(|e| e.into_inner());
                    eng.reset();
                    eng.generate_stream_eos_slice(
                        &prompt_ids,
                        max_tokens,
                        &eos_ids,
                        temperature,
                        top_k,
                        |tid| {
                            if eos_ids.contains(&tid) {
                                stopped_by_eos_final = true;
                            }
                            out_ids.push(tid);
                            true
                        },
                    )
                };
                ok_final = ok;
                for tid in out_ids {
                    gen_count += 1;
                    let text = sdec.push(tid);
                    if !text.is_empty() {
                        let chunk = format_sse_delta(is_chat, &id_str, created, &model_esc, &text);
                        if stream.write_all(chunk.as_bytes()).is_err() || stream.flush().is_err() {
                            write_failed = true;
                            break;
                        }
                    }
                }
            }
        }

        if ok_final && !write_failed {
            let tail = sdec.flush();
            if !tail.is_empty() {
                let chunk = format_sse_delta(is_chat, &id_str, created, &model_esc, &tail);
                let _ = stream.write_all(chunk.as_bytes());
            }
            let reason = if stopped_by_eos_final {
                "stop"
            } else if gen_count >= max_tokens {
                "length"
            } else {
                "stop"
            };
            let final_chunk = if is_chat {
                format!(
                    "data: {{\"id\":\"{id_str}\",\"object\":\"chat.completion.chunk\",\"created\":{created},\"model\":{model_esc},\"choices\":[{{\"index\":0,\"delta\":{{}},\"finish_reason\":\"{reason}\"}}]}}\n\ndata: [DONE]\n\n"
                )
            } else {
                format!(
                    "data: {{\"id\":\"{id_str}\",\"object\":\"text_completion\",\"created\":{created},\"model\":{model_esc},\"choices\":[{{\"index\":0,\"text\":\"\",\"finish_reason\":\"{reason}\"}}]}}\n\ndata: [DONE]\n\n"
                )
            };
            let _ = stream.write_all(final_chunk.as_bytes());
            let _ = stream.flush();
        }
        return;
    }

    let mut out_ids = Vec::with_capacity(max_tokens);
    let mut stopped_by_eos = false;
    let ok = {
        let mut eng = state.engine.lock().unwrap_or_else(|e| e.into_inner());
        eng.reset();
        eng.generate_stream_eos_slice(
            &prompt_ids,
            max_tokens,
            &eos_ids,
            temperature,
            top_k,
            |tid| {
                if eos_ids.contains(&tid) {
                    stopped_by_eos = true;
                }
                out_ids.push(tid);
                true
            },
        )
    };
    if !ok {
        write_json_response(
            stream,
            500,
            "Internal Server Error",
            r#"{"error":{"message":"native generation failed"}}"#,
        );
        return;
    }

    let generated_text = state.tokenizer.decode(&out_ids, true);
    let text_esc = json_escape(&generated_text);
    let finish = if stopped_by_eos {
        "stop"
    } else if out_ids.len() >= max_tokens {
        "length"
    } else {
        "stop"
    };
    let prompt_toks = prompt_ids.len();
    let comp_toks = out_ids.len();
    let total_toks = prompt_toks + comp_toks;
    let payload = if is_chat {
        format!(
            "{{\"id\":\"{id_str}\",\"object\":\"chat.completion\",\"created\":{created},\"model\":{model_esc},\"choices\":[{{\"index\":0,\"message\":{{\"role\":\"assistant\",\"content\":{text_esc}}},\"finish_reason\":\"{finish}\"}}],\"usage\":{{\"prompt_tokens\":{prompt_toks},\"completion_tokens\":{comp_toks},\"total_tokens\":{total_toks}}}}}"
        )
    } else {
        format!(
            "{{\"id\":\"{id_str}\",\"object\":\"text_completion\",\"created\":{created},\"model\":{model_esc},\"choices\":[{{\"index\":0,\"text\":{text_esc},\"finish_reason\":\"{finish}\"}}],\"usage\":{{\"prompt_tokens\":{prompt_toks},\"completion_tokens\":{comp_toks},\"total_tokens\":{total_toks}}}}}"
        )
    };
    write_json_response(stream, 200, "OK", &payload);
}

fn handle_client(mut stream: TcpStream, state: Arc<ServerState>) {
    let _ = stream.set_read_timeout(Some(IO_TIMEOUT));
    let _ = stream.set_write_timeout(Some(IO_TIMEOUT));
    let _ = stream.set_nodelay(true);
    match read_http_request(&mut stream) {
        Ok(req) => match (req.method.as_str(), req.path.as_str()) {
            ("GET", "/health") => {
                let vocab = state.vocab_size;
                let mb = (state.weight_bytes as f64) / (1024.0 * 1024.0);
                let body = format!(
                    "{{\"status\":\"ok\",\"model\":{},\"quant\":\"{}\",\"vocab_size\":{vocab},\"weight_mib\":{mb:.2}}}",
                    json_escape(&state.model_name),
                    state.quant.as_str()
                );
                write_json_response(&mut stream, 200, "OK", &body);
            }
            ("GET", "/v1/models") => {
                let body = format!(
                    "{{\"object\":\"list\",\"data\":[{{\"id\":{},\"object\":\"model\",\"owned_by\":\"shrf\"}}]}}",
                    json_escape(&state.model_name)
                );
                write_json_response(&mut stream, 200, "OK", &body);
            }
            ("POST", "/v1/completions") => handle_completion(&mut stream, &state, &req.body, false),
            ("POST", "/v1/chat/completions") => {
                handle_completion(&mut stream, &state, &req.body, true)
            }
            ("OPTIONS", _) => {
                let resp = "HTTP/1.1 204 No Content\r\nAccess-Control-Allow-Origin: *\r\nAccess-Control-Allow-Methods: GET, POST, OPTIONS\r\nAccess-Control-Allow-Headers: Content-Type, Authorization\r\nConnection: close\r\n\r\n";
                let _ = stream.write_all(resp.as_bytes());
                let _ = stream.flush();
            }
            _ => write_json_response(
                &mut stream,
                404,
                "Not Found",
                r#"{"error":{"message":"endpoint not found"}}"#,
            ),
        },
        Err(HttpReadError::BadRequest(msg)) => {
            let body = format!("{{\"error\":{{\"message\":{}}}}}", json_escape(msg));
            write_json_response(&mut stream, 400, "Bad Request", &body);
        }
        Err(HttpReadError::PayloadTooLarge) => {
            write_json_response(
                &mut stream,
                413,
                "Payload Too Large",
                r#"{"error":{"message":"request body exceeds 16 MiB limit"}}"#,
            );
        }
        Err(HttpReadError::NotImplemented(msg)) => {
            let body = format!("{{\"error\":{{\"message\":{}}}}}", json_escape(msg));
            write_json_response(&mut stream, 501, "Not Implemented", &body);
        }
        Err(HttpReadError::Empty | HttpReadError::Io) => {}
    }
    let _ = stream.shutdown(Shutdown::Write);
}

fn send_http(addr: &str, raw_req: &str) -> Result<String, String> {
    let mut stream = TcpStream::connect(addr).map_err(|e| format!("connect {addr}: {e}"))?;
    stream
        .write_all(raw_req.as_bytes())
        .map_err(|e| format!("write: {e}"))?;
    stream.flush().map_err(|e| format!("flush: {e}"))?;
    let mut resp = String::new();
    stream
        .read_to_string(&mut resp)
        .map_err(|e| format!("read: {e}"))?;
    Ok(resp)
}

fn run_self_test() -> Result<(), String> {
    let eng = build_synthetic_model("hybrid_v3", 4, 64, 259, QuantMode::Q4_0)?;
    let vocab_size = eng.vocab_size();
    let weight_bytes = eng.weight_bytes();
    let state = Arc::new(ServerState {
        engine: Mutex::new(eng),
        tokenizer: BpeTokenizer::byte_fallback(),
        model_name: "shrf-hybrid-v3-selftest".into(),
        quant: QuantMode::Q4_0,
        vocab_size,
        weight_bytes,
        eos_token_ids: vec![257],
        req_counter: AtomicU64::new(0),
        active_conns: AtomicUsize::new(0),
        max_conns: MAX_CONCURRENT_CONNS,
    });

    let listener = TcpListener::bind("127.0.0.1:0").map_err(|e| format!("bind: {e}"))?;
    let addr = listener.local_addr().map_err(|e| format!("addr: {e}"))?;
    listener
        .set_nonblocking(true)
        .map_err(|e| format!("nonblocking: {e}"))?;
    let stop = Arc::new(AtomicBool::new(false));
    let stop_srv = Arc::clone(&stop);
    let srv_state = Arc::clone(&state);

    let srv_thread = std::thread::spawn(move || {
        while !stop_srv.load(Ordering::Relaxed) {
            match listener.accept() {
                Ok((stream, _)) => {
                    let _ = stream.set_nonblocking(false);
                    dispatch_connection(stream, &srv_state);
                }
                Err(ref e) if e.kind() == io::ErrorKind::WouldBlock => {
                    std::thread::sleep(Duration::from_millis(2));
                }
                Err(_) => break,
            }
        }
    });

    let addr_str = addr.to_string();

    // 1. GET /health
    let r_health = send_http(
        &addr_str,
        "GET /health HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n",
    )?;
    if !r_health.contains("200 OK") || !r_health.contains("\"status\":\"ok\"") {
        stop.store(true, Ordering::Relaxed);
        let _ = srv_thread.join();
        return Err(format!("GET /health failed: {r_health}"));
    }

    // 2. GET /v1/models
    let r_models = send_http(
        &addr_str,
        "GET /v1/models HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n",
    )?;
    if !r_models.contains("200 OK") || !r_models.contains("shrf-hybrid-v3-selftest") {
        stop.store(true, Ordering::Relaxed);
        let _ = srv_thread.join();
        return Err(format!("GET /v1/models failed: {r_models}"));
    }

    // 3. POST /v1/completions (non-streaming)
    let body_cmpl = r#"{"prompt":"Hello SHRF","max_tokens":8,"temperature":0.0}"#;
    let req_cmpl = format!(
        "POST /v1/completions HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body_cmpl}",
        body_cmpl.len()
    );
    let r_cmpl = send_http(&addr_str, &req_cmpl)?;
    if !r_cmpl.contains("200 OK") || !r_cmpl.contains("\"object\":\"text_completion\"") {
        stop.store(true, Ordering::Relaxed);
        let _ = srv_thread.join();
        return Err(format!("POST /v1/completions failed: {r_cmpl}"));
    }

    // 4. POST /v1/chat/completions (SSE stream: true)
    let body_chat = r#"{"messages":[{"role":"user","content":"Hi"}],"max_tokens":6,"temperature":0.0,"stream":true}"#;
    let req_chat = format!(
        "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body_chat}",
        body_chat.len()
    );
    let r_chat = send_http(&addr_str, &req_chat)?;
    if !r_chat.contains("text/event-stream")
        || !r_chat.contains("chat.completion.chunk")
        || !r_chat.contains("data: [DONE]")
    {
        stop.store(true, Ordering::Relaxed);
        let _ = srv_thread.join();
        return Err(format!("POST /v1/chat/completions SSE failed: {r_chat}"));
    }

    // 5. Bounded concurrency overload -> immediate 503 Service Unavailable
    state
        .active_conns
        .store(MAX_CONCURRENT_CONNS, Ordering::Release);
    let r_busy = send_http(
        &addr_str,
        "GET /health HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n",
    )?;
    state.active_conns.store(0, Ordering::Release);
    if !r_busy.contains("503 Service Unavailable") {
        stop.store(true, Ordering::Relaxed);
        let _ = srv_thread.join();
        return Err(format!("503 overload check failed: {r_busy}"));
    }

    stop.store(true, Ordering::Relaxed);
    let _ = srv_thread.join();
    println!(
        "SHRF-SERVE SELF-TEST PASSED (health=ok, models=ok, completions=ok, chat_sse=ok, overload_503=ok, quant=q4_0)"
    );
    Ok(())
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    if args.len() <= 1 || args.iter().any(|a| a == "--help" || a == "-h") {
        println!(
            "Usage:\n  shrf-serve --self-test\n  shrf-serve --model DIR [--tokenizer PATH] [--quant f32|q8|q4] [--host 127.0.0.1] [--port 8080]"
        );
        return;
    }

    let mut model_dir: Option<PathBuf> = None;
    let mut tokenizer_path: Option<PathBuf> = None;
    let mut quant = QuantMode::F32;
    let mut host = "127.0.0.1".to_string();
    let mut port = 8080u16;
    let mut do_self_test = false;

    let mut idx = 1;
    while idx < args.len() {
        match args[idx].as_str() {
            "--self-test" => do_self_test = true,
            "--model" | "--model-dir" if idx + 1 < args.len() => {
                idx += 1;
                model_dir = Some(PathBuf::from(&args[idx]));
            }
            "--tokenizer" if idx + 1 < args.len() => {
                idx += 1;
                tokenizer_path = Some(PathBuf::from(&args[idx]));
            }
            "--quant" if idx + 1 < args.len() => {
                idx += 1;
                quant = match QuantMode::from_name(&args[idx]) {
                    Some(q) => q,
                    None => {
                        eprintln!("Invalid --quant {:?} (expected f32|q8|q4)", args[idx]);
                        std::process::exit(2);
                    }
                };
            }
            "--host" if idx + 1 < args.len() => {
                idx += 1;
                host = args[idx].clone();
            }
            "--port" if idx + 1 < args.len() => {
                idx += 1;
                port = match args[idx].parse::<u16>() {
                    Ok(p) => p,
                    Err(_) => {
                        eprintln!("Invalid --port {:?} (expected integer 0..65535)", args[idx]);
                        std::process::exit(2);
                    }
                };
            }
            other => {
                eprintln!("Unknown argument: {other}");
                std::process::exit(2);
            }
        }
        idx += 1;
    }

    if do_self_test {
        if let Err(e) = run_self_test() {
            eprintln!("Error: {e}");
            std::process::exit(1);
        }
        return;
    }

    let Some(dir) = model_dir else {
        eprintln!("Error: --model <dir> or --self-test is required");
        std::process::exit(2);
    };

    let mut loaded = match load_model_dir(&dir, quant) {
        Ok(m) => m,
        Err(e) => {
            eprintln!("Error loading model: {e}");
            std::process::exit(1);
        }
    };
    let (seed, _) = os_random_sip_keys();
    loaded.engine.set_seed(seed);
    let tokenizer = if let Some(tp) = tokenizer_path {
        match BpeTokenizer::from_file(&tp) {
            Ok(t) => t,
            Err(e) => {
                eprintln!("Error loading tokenizer: {e}");
                std::process::exit(1);
            }
        }
    } else {
        let auto = dir.join("tokenizer.json");
        if auto.is_file() {
            match BpeTokenizer::from_file(&auto) {
                Ok(t) => t,
                Err(e) => {
                    eprintln!("Error loading {}: {e}", auto.display());
                    std::process::exit(1);
                }
            }
        } else {
            BpeTokenizer::byte_fallback()
        }
    };

    let bind_addr = format!("{host}:{port}");
    let listener = match TcpListener::bind(&bind_addr) {
        Ok(l) => l,
        Err(e) => {
            eprintln!("Error binding {bind_addr}: {e}");
            std::process::exit(1);
        }
    };
    let mb = (loaded.engine.weight_bytes() as f64) / (1024.0 * 1024.0);
    println!(
        "shrf-serve listening on http://{bind_addr} (model={}, quant={}, weight={mb:.2} MiB, vocab={})",
        loaded.model_name,
        quant.as_str(),
        loaded.engine.vocab_size()
    );

    let vocab_size = loaded.engine.vocab_size();
    let weight_bytes = loaded.engine.weight_bytes();
    let state = Arc::new(ServerState {
        engine: Mutex::new(loaded.engine),
        tokenizer,
        model_name: loaded.model_name,
        quant,
        vocab_size,
        weight_bytes,
        eos_token_ids: loaded.eos_token_ids,
        req_counter: AtomicU64::new(0),
        active_conns: AtomicUsize::new(0),
        max_conns: MAX_CONCURRENT_CONNS,
    });

    for incoming in listener.incoming() {
        match incoming {
            Ok(stream) => dispatch_connection(stream, &state),
            Err(e) => eprintln!("accept error: {e}"),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bounded_concurrency_enforces_limit_and_releases_on_drop() {
        let eng = build_synthetic_model("hybrid_v3", 1, 32, 64, QuantMode::Q8_0).unwrap();
        let state = Arc::new(ServerState {
            vocab_size: eng.vocab_size(),
            weight_bytes: eng.weight_bytes(),
            engine: Mutex::new(eng),
            tokenizer: BpeTokenizer::byte_fallback(),
            model_name: "test".into(),
            quant: QuantMode::Q8_0,
            eos_token_ids: Vec::new(),
            req_counter: AtomicU64::new(0),
            active_conns: AtomicUsize::new(0),
            max_conns: 2,
        });
        let g1 = try_acquire_conn(&state).expect("slot 1");
        let g2 = try_acquire_conn(&state).expect("slot 2");
        assert!(try_acquire_conn(&state).is_none());
        assert_eq!(state.active_conns.load(Ordering::Acquire), 2);
        drop(g1);
        assert_eq!(state.active_conns.load(Ordering::Acquire), 1);
        let g3 = try_acquire_conn(&state).expect("slot 3 after release");
        assert!(try_acquire_conn(&state).is_none());
        drop(g2);
        drop(g3);
        assert_eq!(state.active_conns.load(Ordering::Acquire), 0);
    }

    #[test]
    fn self_test_end_to_end() {
        run_self_test().expect("shrf-serve self-test must pass");
    }
}
