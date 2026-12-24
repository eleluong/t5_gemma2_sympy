use std::fs::File;
use std::io::{BufRead, BufReader, Write};
use std::path::PathBuf;
use std::time::Instant;

use anyhow::Context;
use clap::Parser;
use serde::{Deserialize, Serialize};
use t5gemma2_model::{
    generate, generate_with_hook_and_stop, parse_compute_type, select_device, GenerationConfig,
    LoadOptions, NoopHook, SummaryCollector, T5Gemma2ForConditionalGeneration,
};
use tokenizers::{Tokenizer, TruncationParams};

#[derive(Parser, Debug)]
#[command(name = "t5gemma2-bench", about = "Run T5Gemma 2 Rust/Candle on JSONL tasks and measure latency/throughput")]
struct Args {
    /// Path to HF checkpoint directory (config.json, model.safetensors, tokenizer.json).
    #[arg(long)]
    model_dir: PathBuf,

    /// Input JSONL task file (e.g. data/sympy_tasks.jsonl).
    #[arg(long, default_value = "data/sympy_tasks.jsonl")]
    tasks: PathBuf,

    /// Output JSONL file for predictions + per-task timings.
    #[arg(long, default_value = "results/sympy_preds.jsonl")]
    out_preds: PathBuf,

    /// Output JSON file for aggregate timing summary.
    #[arg(long, default_value = "results/sympy_bench_summary.json")]
    out_summary: PathBuf,

    /// Target device: auto | cpu | cuda | metal
    #[arg(long, default_value = "auto")]
    device: String,

    /// Compute dtype / quantization: auto | fp32 | fp16 | bf16 | q8_0 | q4_0 | q4k
    #[arg(long, default_value = "auto")]
    dtype: String,

    /// Skip loading the SigLIP vision tower (~800 MB saved for text-only serving).
    #[arg(long, default_value_t = false)]
    no_vision: bool,

    /// Optional stop sequence string (e.g. "###") for early decode termination.
    #[arg(long)]
    stop: Option<String>,

    /// Collect synchronized per-op GPU/CPU timing breakdown via SummaryCollector.
    #[arg(long, default_value_t = false)]
    profile: bool,

    /// Max input tokens (overrides tokenizer.json default truncation).
    #[arg(long, default_value_t = 768)]
    max_input_tokens: usize,

    /// Max new tokens to generate per task.
    #[arg(long, default_value_t = 512)]
    max_new_tokens: usize,

    /// Sampling temperature (0.0 = greedy).
    #[arg(long, default_value_t = 0.0)]
    temperature: f64,

    /// Number of few-shot demonstrations prepended to each prompt (0 = zero-shot).
    #[arg(long, default_value_t = 2)]
    few_shot: usize,

    /// Optional limit on number of tasks to run.
    #[arg(long)]
    limit: Option<usize>,

    /// Number of warmup runs before timing.
    #[arg(long, default_value_t = 1)]
    warmup: usize,
}

#[derive(Debug, Deserialize)]
struct TaskRow {
    id: String,
    category: String,
    difficulty: String,
    prompt: String,
    text_solution: String,
    sympy_code: String,
}

#[derive(Debug, Serialize)]
struct PredRow {
    id: String,
    category: String,
    difficulty: String,
    input_tokens: usize,
    output_tokens: usize,
    encode_ms: f64,
    ttft_ms: f64,
    decode_ms: f64,
    total_ms: f64,
    decode_tok_per_sec: f64,
    stopped_on_eos: bool,
    prediction: String,
    raw_output: String,
}

#[derive(Debug, Serialize)]
struct BenchSummary {
    model_dir: String,
    device: String,
    dtype: String,
    quant_mode: String,
    vision_loaded: bool,
    text_weight_mb: f64,
    gpu_weight_mb: f64,
    load_ms: f64,
    num_tasks: usize,
    few_shot: usize,
    max_new_tokens: usize,
    total_input_tokens: usize,
    total_output_tokens: usize,
    mean_encode_ms: f64,
    mean_ttft_ms: f64,
    mean_decode_ms: f64,
    mean_total_ms: f64,
    p50_total_ms: f64,
    p95_total_ms: f64,
    mean_decode_tok_per_sec: f64,
    aggregate_decode_tok_per_sec: f64,
}

fn build_prompt(task: &TaskRow, demos: &[&TaskRow]) -> String {
    if demos.is_empty() {
        return task.prompt.clone();
    }
    let mut s = String::from(
        "Translate each step-by-step mathematical solution into executable SymPy Python code assigning the final answer to `result`.\n\n",
    );
    for d in demos {
        s.push_str("Solution:\n");
        s.push_str(&d.text_solution);
        s.push_str("\nSymPy:\n");
        s.push_str(&d.sympy_code);
        s.push_str("\n###\n\n");
    }
    s.push_str("Solution:\n");
    s.push_str(&task.text_solution);
    s.push_str("\nSymPy:\n");
    s
}

/// Extract clean Python snippet up to `###` or markdown fences if emitted.
fn clean_prediction(raw: &str) -> String {
    let mut text = raw.trim();
    if let Some(idx) = text.find("###") {
        text = text[..idx].trim();
    }
    if let Some(rest) = text.strip_prefix("```python") {
        text = rest.trim_start();
    } else if let Some(rest) = text.strip_prefix("```") {
        text = rest.trim_start();
    }
    if let Some(idx) = text.find("```") {
        text = text[..idx].trim();
    }
    text.trim().to_string()
}

fn percentile(sorted: &[f64], p: f64) -> f64 {
    if sorted.is_empty() {
        return 0.0;
    }
    let idx = ((sorted.len() as f64 - 1.0) * p).round() as usize;
    sorted[idx.min(sorted.len() - 1)]
}

fn main() -> anyhow::Result<()> {
    let args = Args::parse();

    let device = select_device(&args.device)?;
    let compute_type = parse_compute_type(&args.dtype)?;

    let t_load = Instant::now();
    let tokenizer_path = args.model_dir.join("tokenizer.json");
    let mut tokenizer = Tokenizer::from_file(&tokenizer_path)
        .map_err(|e| anyhow::anyhow!("failed to load tokenizer {}: {e}", tokenizer_path.display()))?;
    tokenizer
        .with_truncation(Some(TruncationParams {
            max_length: args.max_input_tokens,
            ..Default::default()
        }))
        .map_err(|e| anyhow::anyhow!("failed to configure tokenizer truncation: {e}"))?;
    let model = T5Gemma2ForConditionalGeneration::from_dir_with_options(
        &args.model_dir,
        &device,
        LoadOptions {
            compute_type,
            load_vision: !args.no_vision,
        },
    )
    .with_context(|| format!("failed to load model from {}", args.model_dir.display()))?;
    let load_ms = t_load.elapsed().as_secs_f64() * 1000.0;
    let text_weight_mb = (model.text_weight_bytes() as f64) / (1024.0 * 1024.0);
    let gpu_weight_mb = (model.gpu_text_weight_bytes() as f64) / (1024.0 * 1024.0);

    let file = File::open(&args.tasks)
        .with_context(|| format!("failed to open tasks {}", args.tasks.display()))?;
    let all_tasks: Vec<TaskRow> = BufReader::new(file)
        .lines()
        .filter_map(|l| l.ok())
        .filter(|l| !l.trim().is_empty())
        .map(|l| serde_json::from_str(&l))
        .collect::<Result<_, _>>()?;

    let gen_cfg = GenerationConfig {
        max_new_tokens: args.max_new_tokens,
        temperature: args.temperature,
        ..Default::default()
    };

    // Reserve first `few_shot` tasks as in-context examples (evaluated tasks exclude them if enough tasks exist).
    let n_demos = args.few_shot.min(all_tasks.len().saturating_sub(1));
    let demos: Vec<&TaskRow> = all_tasks.iter().take(n_demos).collect();
    let mut eval_tasks: Vec<&TaskRow> = all_tasks.iter().skip(n_demos).collect();
    if let Some(lim) = args.limit {
        eval_tasks.truncate(lim);
    }

    println!(
        "Loaded T5Gemma2 from {} on {:?} (act={:?}, quant={:?}, vision={}, total_text={:.1} MB, gpu_vram={:.1} MB) in {:.1} ms | demos={} | eval_tasks={}",
        args.model_dir.display(),
        device,
        model.dtype(),
        model.quant_mode(),
        model.encoder.has_vision(),
        text_weight_mb,
        gpu_weight_mb,
        load_ms,
        demos.len(),
        eval_tasks.len()
    );

    // Warmup
    if let Some(first) = eval_tasks.first() {
        let prompt = build_prompt(first, &demos);
        let enc = tokenizer
            .encode(prompt, true)
            .map_err(|e| anyhow::anyhow!("tokenize failed: {e}"))?;
        let warm_cfg = GenerationConfig {
            max_new_tokens: 8,
            ..gen_cfg.clone()
        };
        for _ in 0..args.warmup {
            let _ = generate(&model, enc.get_ids(), None, &warm_cfg)?;
        }
    }

    if let Some(parent) = args.out_preds.parent() {
        std::fs::create_dir_all(parent)?;
    }
    if let Some(parent) = args.out_summary.parent() {
        std::fs::create_dir_all(parent)?;
    }

    let mut preds_file = File::create(&args.out_preds)?;
    let mut rows = Vec::with_capacity(eval_tasks.len());
    let mut prof = if args.profile {
        Some(SummaryCollector::new(true))
    } else {
        None
    };

    for (idx, task) in eval_tasks.iter().enumerate() {
        let prompt = build_prompt(task, &demos);
        let enc = tokenizer
            .encode(prompt, true)
            .map_err(|e| anyhow::anyhow!("tokenize failed: {e}"))?;
        let input_ids = enc.get_ids();
        let stop_ref = args.stop.as_deref();
        let tok_ref = &tokenizer;
        let stop_fn = |ids: &[u32]| -> bool {
            if let Some(stop_str) = stop_ref {
                if let Ok(decoded) = tok_ref.decode(ids, true) {
                    return decoded.contains(stop_str);
                }
            }
            false
        };
        let out = if let Some(ref mut collector) = prof {
            generate_with_hook_and_stop(&model, input_ids, None, &gen_cfg, collector, stop_fn)?
        } else {
            let mut noop = NoopHook;
            generate_with_hook_and_stop(&model, input_ids, None, &gen_cfg, &mut noop, stop_fn)?
        };
        let raw_output = tokenizer
            .decode(&out.token_ids, true)
            .map_err(|e| anyhow::anyhow!("decode failed: {e}"))?;
        let prediction = clean_prediction(&raw_output);

        println!(
            "[{:02}/{:02}] {:<8} ({:<20}) in={:3} out={:2} enc={:6.1}ms ttft={:6.1}ms dec={:7.1}ms ({:5.1} tok/s) eos={}",
            idx + 1,
            eval_tasks.len(),
            task.id,
            task.category,
            input_ids.len(),
            out.num_generated_tokens,
            out.encode_ms,
            out.ttft_ms,
            out.decode_ms,
            out.decode_tok_per_sec,
            out.stopped_on_eos
        );

        let row = PredRow {
            id: task.id.clone(),
            category: task.category.clone(),
            difficulty: task.difficulty.clone(),
            input_tokens: input_ids.len(),
            output_tokens: out.num_generated_tokens,
            encode_ms: out.encode_ms,
            ttft_ms: out.ttft_ms,
            decode_ms: out.decode_ms,
            total_ms: out.total_ms,
            decode_tok_per_sec: out.decode_tok_per_sec,
            stopped_on_eos: out.stopped_on_eos,
            prediction,
            raw_output,
        };
        writeln!(preds_file, "{}", serde_json::to_string(&row)?)?;
        rows.push(row);
    }

    let n = rows.len().max(1) as f64;
    let total_in: usize = rows.iter().map(|r| r.input_tokens).sum();
    let total_out: usize = rows.iter().map(|r| r.output_tokens).sum();
    let total_dec_ms: f64 = rows.iter().map(|r| r.decode_ms).sum();
    let mut totals: Vec<f64> = rows.iter().map(|r| r.total_ms).collect();
    totals.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));

    let summary = BenchSummary {
        model_dir: args.model_dir.display().to_string(),
        device: format!("{device:?}"),
        dtype: format!("{:?}", model.dtype()),
        quant_mode: format!("{:?}", model.quant_mode()),
        vision_loaded: model.encoder.has_vision(),
        text_weight_mb,
        gpu_weight_mb,
        load_ms,
        num_tasks: rows.len(),
        few_shot: demos.len(),
        max_new_tokens: args.max_new_tokens,
        total_input_tokens: total_in,
        total_output_tokens: total_out,
        mean_encode_ms: rows.iter().map(|r| r.encode_ms).sum::<f64>() / n,
        mean_ttft_ms: rows.iter().map(|r| r.ttft_ms).sum::<f64>() / n,
        mean_decode_ms: total_dec_ms / n,
        mean_total_ms: rows.iter().map(|r| r.total_ms).sum::<f64>() / n,
        p50_total_ms: percentile(&totals, 0.50),
        p95_total_ms: percentile(&totals, 0.95),
        mean_decode_tok_per_sec: rows.iter().map(|r| r.decode_tok_per_sec).sum::<f64>() / n,
        aggregate_decode_tok_per_sec: if total_dec_ms > 0.0 {
            (total_out as f64) / (total_dec_ms / 1000.0)
        } else {
            0.0
        },
    };

    std::fs::write(&args.out_summary, serde_json::to_string_pretty(&summary)?)?;
    println!("\n=== Timing Summary ===");
    println!("{}", serde_json::to_string_pretty(&summary)?);
    if let Some(collector) = prof {
        let mut ops: Vec<_> = collector.by_op.into_iter().collect();
        ops.sort_by(|a, b| b.1.total_us.cmp(&a.1.total_us));
        let total_us: u64 = ops.iter().map(|(_, s)| s.total_us).sum();
        println!("\n=== Top Op Profile (sync_per_op=true) ===");
        for (name, stat) in ops.iter().take(15) {
            let pct = if total_us > 0 {
                (stat.total_us as f64) * 100.0 / (total_us as f64)
            } else {
                0.0
            };
            println!(
                "  {:<32} {:8.2} ms ({:5.1}%)  count={}",
                name,
                (stat.total_us as f64) / 1000.0,
                pct,
                stat.count
            );
        }
    }
    Ok(())
}
