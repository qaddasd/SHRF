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
use std::net::{TcpListener, TcpStream};
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use shrf_core::engine::DecoderEngine;
use shrf_core::json::{json_escape, parse_json, JsonVal};
use shrf_core::loader::{build_synthetic_model, load_model_dir};
use shrf_core::quant::QuantMode;
use shrf_core::tokenizer::BpeTokenizer;

struct ServerState {
    engine: Mutex<Box<DecoderEngine>>,
    tokenizer: BpeTokenizer,
    model_name: String,
    quant: QuantMode,
    eos_token_id: Option<u32>,
    req_counter: AtomicU64,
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

fn read_http_request(stream: &mut TcpStream) -> Result<HttpRequest, String> {
    let mut reader = BufReader::new(stream.try_clone().map_err(|e| format!("clone: {e}"))?);
    let mut req_line = String::new();
    let n = reader
        .read_line(&mut req_line)
        .map_err(|e| format!("read line: {e}"))?;
    if n == 0 {
        return Err("empty request".into());
    }
    let parts: Vec<&str> = req_line.split_whitespace().collect();
    if parts.len() < 2 {
        return Err("malformed HTTP request line".into());
    }
    let method = parts[0].to_string();
    let path = parts[1].split('?').next().unwrap_or(parts[1]).to_string();

    let mut content_length = 0usize;
    loop {
        let mut line = String::new();
        let bytes = reader
            .read_line(&mut line)
            .map_err(|e| format!("read header: {e}"))?;
        if bytes == 0 || line == "\r\n" || line == "\n" {
            break;
        }
        if let Some((k, v)) = line.split_once(':') {
            if k.trim().eq_ignore_ascii_case("content-length") {
                content_length = v.trim().parse().unwrap_or(0);
            }
        }
    }
    if content_length > 16 * 1024 * 1024 {
        return Err("request body exceeds 16 MiB limit".into());
    }
    let mut body = vec![0u8; content_length];
    if content_length > 0 {
        reader
            .read_exact(&mut body)
            .map_err(|e| format!("read body: {e}"))?;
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

fn handle_completion(stream: &mut TcpStream, state: &ServerState, body: &[u8], is_chat: bool) {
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

    let max_tokens = json
        .get("max_tokens")
        .and_then(JsonVal::as_usize)
        .unwrap_or(32)
        .clamp(1, 4096);
    let temperature = json
        .get("temperature")
        .and_then(JsonVal::as_f64)
        .unwrap_or(0.0) as f32;
    let top_k = json.get("top_k").and_then(JsonVal::as_usize).unwrap_or(0);
    let do_stream = json
        .get("stream")
        .and_then(JsonVal::as_bool)
        .unwrap_or(false);
    if !temperature.is_finite() || temperature < 0.0 {
        write_json_response(
            stream,
            400,
            "Bad Request",
            r#"{"error":{"message":"temperature must be finite and non-negative"}}"#,
        );
        return;
    }

    let mut prompt_ids = state.tokenizer.encode(&prompt_text, false, false);
    if prompt_ids.is_empty() {
        if let Some(bos) = state.tokenizer.bos_token_id {
            prompt_ids.push(bos);
        } else {
            prompt_ids.push(0);
        }
    }
    let vocab_sz = state.engine.lock().unwrap().vocab_size() as u32;
    for id in &mut prompt_ids {
        if *id >= vocab_sz {
            *id %= vocab_sz;
        }
    }

    let req_id = state.req_counter.fetch_add(1, Ordering::Relaxed) + 1;
    let id_str = if is_chat {
        format!("chatcmpl-shrf-{req_id}")
    } else {
        format!("cmpl-shrf-{req_id}")
    };
    let created = unix_timestamp();
    let model_esc = json_escape(&state.model_name);
    let eos_id = state.eos_token_id.or(state.tokenizer.eos_token_id);

    let mut eng = state.engine.lock().unwrap_or_else(|e| e.into_inner());
    eng.reset();

    if do_stream {
        if write_sse_headers(stream).is_err() {
            return;
        }
        let mut sdec = state.tokenizer.stream_decoder(true);
        let mut gen_count = 0usize;
        let mut write_failed = false;
        let ok = eng.generate_stream(
            &prompt_ids,
            max_tokens,
            eos_id,
            temperature,
            top_k,
            |tid| {
                gen_count += 1;
                let text = sdec.push(tid);
                if !text.is_empty() {
                    let delta_esc = json_escape(&text);
                    let chunk = if is_chat {
                        format!(
                            "data: {{\"id\":\"{id_str}\",\"object\":\"chat.completion.chunk\",\"created\":{created},\"model\":{model_esc},\"choices\":[{{\"index\":0,\"delta\":{{\"content\":{delta_esc}}},\"finish_reason\":null}}]}}\n\n"
                        )
                    } else {
                        format!(
                            "data: {{\"id\":\"{id_str}\",\"object\":\"text_completion\",\"created\":{created},\"model\":{model_esc},\"choices\":[{{\"index\":0,\"text\":{delta_esc},\"finish_reason\":null}}]}}\n\n"
                        )
                    };
                    if stream.write_all(chunk.as_bytes()).is_err() || stream.flush().is_err() {
                        write_failed = true;
                        return false;
                    }
                }
                true
            },
        );
        if ok && !write_failed {
            let tail = sdec.flush();
            if !tail.is_empty() {
                let delta_esc = json_escape(&tail);
                let chunk = if is_chat {
                    format!(
                        "data: {{\"id\":\"{id_str}\",\"object\":\"chat.completion.chunk\",\"created\":{created},\"model\":{model_esc},\"choices\":[{{\"index\":0,\"delta\":{{\"content\":{delta_esc}}},\"finish_reason\":null}}]}}\n\n"
                    )
                } else {
                    format!(
                        "data: {{\"id\":\"{id_str}\",\"object\":\"text_completion\",\"created\":{created},\"model\":{model_esc},\"choices\":[{{\"index\":0,\"text\":{delta_esc},\"finish_reason\":null}}]}}\n\n"
                    )
                };
                let _ = stream.write_all(chunk.as_bytes());
            }
            let reason = if gen_count >= max_tokens {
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
    if !eng.generate(
        &prompt_ids,
        max_tokens,
        eos_id,
        temperature,
        top_k,
        &mut out_ids,
    ) {
        write_json_response(
            stream,
            500,
            "Internal Server Error",
            r#"{"error":{"message":"native generation failed"}}"#,
        );
        return;
    }
    drop(eng);

    let generated_text = state.tokenizer.decode(&out_ids, true);
    let text_esc = json_escape(&generated_text);
    let finish = if out_ids.len() >= max_tokens {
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
    let _ = stream.set_read_timeout(Some(Duration::from_secs(30)));
    let _ = stream.set_write_timeout(Some(Duration::from_secs(30)));
    let Ok(req) = read_http_request(&mut stream) else {
        return;
    };
    match (req.method.as_str(), req.path.as_str()) {
        ("GET", "/health") => {
            let vocab = state.engine.lock().unwrap().vocab_size();
            let mb = (state.engine.lock().unwrap().weight_bytes() as f64) / (1024.0 * 1024.0);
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
        ("POST", "/v1/chat/completions") => handle_completion(&mut stream, &state, &req.body, true),
        ("OPTIONS", _) => {
            let resp = "HTTP/1.1 204 No Content\r\nAccess-Control-Allow-Origin: *\r\nAccess-Control-Allow-Methods: GET, POST, OPTIONS\r\nAccess-Control-Allow-Headers: Content-Type, Authorization\r\nConnection: close\r\n\r\n";
            let _ = stream.write_all(resp.as_bytes());
        }
        _ => write_json_response(
            &mut stream,
            404,
            "Not Found",
            r#"{"error":{"message":"endpoint not found"}}"#,
        ),
    }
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
    let state = Arc::new(ServerState {
        engine: Mutex::new(eng),
        tokenizer: BpeTokenizer::byte_fallback(),
        model_name: "shrf-hybrid-v3-selftest".into(),
        quant: QuantMode::Q4_0,
        eos_token_id: Some(257),
        req_counter: AtomicU64::new(0),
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
                    let st = Arc::clone(&srv_state);
                    std::thread::spawn(move || handle_client(stream, st));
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

    stop.store(true, Ordering::Relaxed);
    let _ = srv_thread.join();
    println!(
        "SHRF-SERVE SELF-TEST PASSED (health=ok, models=ok, completions=ok, chat_sse=ok, quant=q4_0)"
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
                port = args[idx].parse().unwrap_or(8080);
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

    let loaded = match load_model_dir(&dir, quant) {
        Ok(m) => m,
        Err(e) => {
            eprintln!("Error loading model: {e}");
            std::process::exit(1);
        }
    };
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
            BpeTokenizer::from_file(&auto).unwrap_or_else(|_| BpeTokenizer::byte_fallback())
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

    let state = Arc::new(ServerState {
        engine: Mutex::new(loaded.engine),
        tokenizer,
        model_name: loaded.model_name,
        quant,
        eos_token_id: loaded.eos_token_id,
        req_counter: AtomicU64::new(0),
    });

    for incoming in listener.incoming() {
        match incoming {
            Ok(stream) => {
                let st = Arc::clone(&state);
                std::thread::spawn(move || handle_client(stream, st));
            }
            Err(e) => eprintln!("accept error: {e}"),
        }
    }
}
