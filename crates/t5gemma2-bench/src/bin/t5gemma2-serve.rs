use std::io::{BufRead, BufReader, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::path::PathBuf;
use std::process::{Command, Stdio};
use std::time::Instant;

use anyhow::Context;
use clap::Parser;
use serde::{Deserialize, Serialize};
use t5gemma2_model::{
    generate_with_hook_and_stop, parse_compute_type, select_device, GenerationConfig, LoadOptions,
    NoopHook, T5Gemma2ForConditionalGeneration,
};
use tokenizers::Tokenizer;

const UI_HTML: &str = include_str!("ui.html");

#[derive(Parser, Debug)]
#[command(
    name = "t5gemma2-serve",
    about = "Minimal HTTP server + embedded web UI for T5Gemma 2 Rust/Candle"
)]
struct Args {
    /// Path to HF checkpoint directory (config.json, model.safetensors, tokenizer.json).
    #[arg(long)]
    model_dir: PathBuf,

    /// Bind host address.
    #[arg(long, default_value = "127.0.0.1")]
    host: String,

    /// Bind port.
    #[arg(long, default_value_t = 8080)]
    port: u16,

    /// Target device: auto | cpu | cuda | metal
    #[arg(long, default_value = "auto")]
    device: String,

    /// Compute dtype / quantization: auto | fp32 | fp16 | bf16 | q8_0 | q4_0 | q4k
    #[arg(long, default_value = "auto")]
    dtype: String,

    /// Skip loading the SigLIP vision tower (default true for text-only serving).
    #[arg(long, default_value_t = true)]
    no_vision: bool,

    /// Opt-in to loading the SigLIP vision tower.
    #[arg(long, default_value_t = false)]
    with_vision: bool,

    /// Python executable used by /api/run-sympy.
    #[arg(long, default_value = ".venv/bin/python")]
    python: String,
}

#[derive(Debug, Serialize)]
struct HealthResponse {
    status: &'static str,
    model_dir: String,
    device: String,
    dtype: String,
    quant_mode: String,
    text_weight_mb: f64,
    gpu_weight_mb: f64,
    load_ms: f64,
}

#[derive(Debug, Deserialize)]
struct GenerateRequest {
    prompt: String,
    #[serde(default = "default_max_new_tokens")]
    max_new_tokens: usize,
    #[serde(default)]
    temperature: f64,
    #[serde(default)]
    top_k: Option<usize>,
    #[serde(default)]
    top_p: Option<f64>,
    #[serde(default = "default_rep_penalty")]
    repetition_penalty: f64,
    #[serde(default)]
    stop: Option<String>,
}

fn default_max_new_tokens() -> usize {
    192
}

fn default_rep_penalty() -> f64 {
    1.0
}

#[derive(Debug, Serialize)]
struct GenerateResponse {
    output: String,
    input_tokens: usize,
    output_tokens: usize,
    encode_ms: f64,
    ttft_ms: f64,
    decode_ms: f64,
    total_ms: f64,
    decode_tok_per_sec: f64,
    stopped_on_eos: bool,
}

#[derive(Debug, Deserialize)]
struct RunSympyRequest {
    code: String,
}

#[derive(Debug, Serialize)]
struct RunSympyResponse {
    ok: bool,
    result: Option<String>,
    stdout: Option<String>,
    error: Option<String>,
}

struct ServerState {
    model: T5Gemma2ForConditionalGeneration,
    tokenizer: Tokenizer,
    model_dir: String,
    device_name: String,
    load_ms: f64,
    python: String,
}

fn read_http_request(stream: &mut TcpStream) -> anyhow::Result<Option<(String, String, Vec<u8>)>> {
    let mut reader = BufReader::new(stream.try_clone()?);
    let mut req_line = String::new();
    let n = reader.read_line(&mut req_line)?;
    if n == 0 {
        return Ok(None);
    }
    let parts: Vec<&str> = req_line.trim().split_whitespace().collect();
    if parts.len() < 2 {
        return Ok(None);
    }
    let method = parts[0].to_string();
    let path = parts[1].to_string();

    let mut content_length = 0usize;
    loop {
        let mut line = String::new();
        if reader.read_line(&mut line)? == 0 {
            break;
        }
        let trimmed = line.trim();
        if trimmed.is_empty() {
            break;
        }
        if let Some((k, v)) = trimmed.split_once(':') {
            if k.eq_ignore_ascii_case("content-length") {
                content_length = v.trim().parse().unwrap_or(0);
            }
        }
    }

    let mut body = vec![0u8; content_length];
    if content_length > 0 {
        reader.read_exact(&mut body)?;
    }
    Ok(Some((method, path, body)))
}

fn write_response(
    stream: &mut TcpStream,
    status: &str,
    content_type: &str,
    body: &[u8],
) -> anyhow::Result<()> {
    let header = format!(
        "HTTP/1.1 {status}\r\nContent-Type: {content_type}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
        body.len()
    );
    stream.write_all(header.as_bytes())?;
    stream.write_all(body)?;
    stream.flush()?;
    Ok(())
}

fn write_json<T: Serialize>(stream: &mut TcpStream, status: &str, value: &T) -> anyhow::Result<()> {
    let body = serde_json::to_vec(value)?;
    write_response(stream, status, "application/json; charset=utf-8", &body)
}

fn run_sympy_code(python: &str, code: &str) -> RunSympyResponse {
    let wrapper = r#"
import contextlib, io, json, sys
code = sys.stdin.read()
buf = io.StringIO()
ns = {}
try:
    with contextlib.redirect_stdout(buf):
        exec(compile(code, "<sympy_ui>", "exec"), ns)
    res = ns.get("result", None)
    print(json.dumps({"ok": True, "result": str(res) if "result" in ns else "(no `result` variable assigned)", "stdout": buf.getvalue()}))
except Exception as e:
    print(json.dumps({"ok": False, "error": f"{type(e).__name__}: {e}", "stdout": buf.getvalue()}))
"#;
    let child = Command::new(python)
        .args(["-c", wrapper])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn();
    let mut child = match child {
        Ok(c) => c,
        Err(e) => {
            return RunSympyResponse {
                ok: false,
                result: None,
                stdout: None,
                error: Some(format!("failed to spawn {python}: {e}")),
            };
        }
    };
    if let Some(mut stdin) = child.stdin.take() {
        let _ = stdin.write_all(code.as_bytes());
    }
    match child.wait_with_output() {
        Ok(out) => {
            let text = String::from_utf8_lossy(&out.stdout);
            if let Ok(v) = serde_json::from_str::<serde_json::Value>(text.trim()) {
                RunSympyResponse {
                    ok: v.get("ok").and_then(|x| x.as_bool()).unwrap_or(false),
                    result: v.get("result").and_then(|x| x.as_str()).map(str::to_string),
                    stdout: v
                        .get("stdout")
                        .and_then(|x| x.as_str())
                        .filter(|s| !s.is_empty())
                        .map(str::to_string),
                    error: v.get("error").and_then(|x| x.as_str()).map(str::to_string),
                }
            } else {
                let err = String::from_utf8_lossy(&out.stderr).trim().to_string();
                RunSympyResponse {
                    ok: false,
                    result: None,
                    stdout: None,
                    error: Some(if err.is_empty() {
                        format!("unexpected output: {}", text.trim())
                    } else {
                        err
                    }),
                }
            }
        }
        Err(e) => RunSympyResponse {
            ok: false,
            result: None,
            stdout: None,
            error: Some(e.to_string()),
        },
    }
}

fn handle_connection(mut stream: TcpStream, state: &ServerState) -> anyhow::Result<()> {
    let Some((method, path, body)) = read_http_request(&mut stream)? else {
        return Ok(());
    };
    let clean_path = path.split('?').next().unwrap_or(&path);

    match (method.as_str(), clean_path) {
        ("GET", "/") | ("GET", "/index.html") => {
            write_response(&mut stream, "200 OK", "text/html; charset=utf-8", UI_HTML.as_bytes())
        }
        ("GET", "/api/health") => {
            let resp = HealthResponse {
                status: "ok",
                model_dir: state.model_dir.clone(),
                device: state.device_name.clone(),
                dtype: format!("{:?}", state.model.dtype()),
                quant_mode: format!("{:?}", state.model.quant_mode()),
                text_weight_mb: (state.model.text_weight_bytes() as f64) / (1024.0 * 1024.0),
                gpu_weight_mb: (state.model.gpu_text_weight_bytes() as f64) / (1024.0 * 1024.0),
                load_ms: state.load_ms,
            };
            write_json(&mut stream, "200 OK", &resp)
        }
        ("POST", "/api/generate") => {
            let req: GenerateRequest = match serde_json::from_slice(&body) {
                Ok(r) => r,
                Err(e) => {
                    return write_json(
                        &mut stream,
                        "400 Bad Request",
                        &serde_json::json!({ "error": format!("invalid JSON: {e}") }),
                    );
                }
            };
            let enc = match state.tokenizer.encode(req.prompt, true) {
                Ok(e) => e,
                Err(e) => {
                    return write_json(
                        &mut stream,
                        "500 Internal Server Error",
                        &serde_json::json!({ "error": format!("tokenize failed: {e}") }),
                    );
                }
            };
            let input_ids = enc.get_ids();
            let gen_cfg = GenerationConfig {
                max_new_tokens: req.max_new_tokens.clamp(1, 1024),
                temperature: req.temperature,
                top_k: req.top_k,
                top_p: req.top_p,
                repetition_penalty: req.repetition_penalty,
                ..Default::default()
            };
            let stop_ref = req.stop.as_deref().filter(|s| !s.is_empty());
            let tok_ref = &state.tokenizer;
            let mut hook = NoopHook;
            let out = match generate_with_hook_and_stop(
                &state.model,
                input_ids,
                None,
                &gen_cfg,
                &mut hook,
                |ids| {
                    if let Some(stop_str) = stop_ref {
                        if let Ok(decoded) = tok_ref.decode(ids, true) {
                            return decoded.contains(stop_str);
                        }
                    }
                    false
                },
            ) {
                Ok(o) => o,
                Err(e) => {
                    return write_json(
                        &mut stream,
                        "500 Internal Server Error",
                        &serde_json::json!({ "error": format!("generation failed: {e}") }),
                    );
                }
            };
            let mut output = state
                .tokenizer
                .decode(&out.token_ids, true)
                .unwrap_or_default();
            if let Some(stop_str) = stop_ref {
                if let Some(idx) = output.find(stop_str) {
                    output.truncate(idx);
                }
            }
            let resp = GenerateResponse {
                output: output.trim().to_string(),
                input_tokens: input_ids.len(),
                output_tokens: out.num_generated_tokens,
                encode_ms: out.encode_ms,
                ttft_ms: out.ttft_ms,
                decode_ms: out.decode_ms,
                total_ms: out.total_ms,
                decode_tok_per_sec: out.decode_tok_per_sec,
                stopped_on_eos: out.stopped_on_eos,
            };
            write_json(&mut stream, "200 OK", &resp)
        }
        ("POST", "/api/run-sympy") => {
            let req: RunSympyRequest = match serde_json::from_slice(&body) {
                Ok(r) => r,
                Err(e) => {
                    return write_json(
                        &mut stream,
                        "400 Bad Request",
                        &serde_json::json!({ "error": format!("invalid JSON: {e}") }),
                    );
                }
            };
            let resp = run_sympy_code(&state.python, &req.code);
            write_json(&mut stream, "200 OK", &resp)
        }
        _ => write_json(
            &mut stream,
            "404 Not Found",
            &serde_json::json!({ "error": "not found" }),
        ),
    }
}

fn main() -> anyhow::Result<()> {
    let args = Args::parse();
    let device = select_device(&args.device)?;
    let compute_type = parse_compute_type(&args.dtype)?;

    let t_load = Instant::now();
    let tokenizer_path = args.model_dir.join("tokenizer.json");
    let tokenizer = Tokenizer::from_file(&tokenizer_path)
        .map_err(|e| anyhow::anyhow!("failed to load tokenizer {}: {e}", tokenizer_path.display()))?;
    let model = T5Gemma2ForConditionalGeneration::from_dir_with_options(
        &args.model_dir,
        &device,
        LoadOptions {
            compute_type,
            load_vision: args.with_vision,
            lm_head_q8: false,
            calibration: None,
        },
    )
    .with_context(|| format!("failed to load model from {}", args.model_dir.display()))?;
    let load_ms = t_load.elapsed().as_secs_f64() * 1000.0;

    let state = ServerState {
        model,
        tokenizer,
        model_dir: args.model_dir.display().to_string(),
        device_name: format!("{device:?}"),
        load_ms,
        python: args.python,
    };

    let addr = format!("{}:{}", args.host, args.port);
    let listener = TcpListener::bind(&addr)
        .with_context(|| format!("failed to bind {addr}"))?;

    println!(
        "T5Gemma2 UI server listening on http://{addr}\n  model: {}\n  device: {}\n  dtype: {:?} (quant={:?})\n  gpu_weight_mb: {:.1} MB\n  load_ms: {:.1} ms",
        state.model_dir,
        state.device_name,
        state.model.dtype(),
        state.model.quant_mode(),
        (state.model.gpu_text_weight_bytes() as f64) / (1024.0 * 1024.0),
        state.load_ms
    );

    for stream in listener.incoming() {
        match stream {
            Ok(s) => {
                if let Err(e) = handle_connection(s, &state) {
                    eprintln!("request error: {e}");
                }
            }
            Err(e) => eprintln!("accept error: {e}"),
        }
    }
    Ok(())
}
