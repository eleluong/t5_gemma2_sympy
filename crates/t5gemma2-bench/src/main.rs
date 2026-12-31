use std::collections::HashMap;
use std::fs::{File, OpenOptions};
use std::io::{BufRead, BufReader, Write};
use std::path::PathBuf;
use std::time::Instant;

use anyhow::Context;
use clap::Parser;
use serde::{Deserialize, Serialize};
use t5gemma2_model::{
    collect_calibration_scales, generate, generate_batch, generate_batch_with_hook_and_stop,
    generate_with_hook_and_stop, gpu_allocated_bytes, parse_compute_type, select_device,
    ComputeType, GenerationConfig, LoadOptions, NoopHook, SummaryCollector,
    T5Gemma2ForConditionalGeneration,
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

    /// Skip loading the SigLIP vision tower (default true for text-only serving).
    #[arg(long, default_value_t = true)]
    no_vision: bool,

    /// Opt-in to loading the SigLIP vision tower (overrides --no-vision).
    #[arg(long, default_value_t = false)]
    with_vision: bool,

    /// Quantize only the 262k-vocab lm_head to Q8_0 while keeping transformer layers in dense BF16/F32.
    #[arg(long, default_value_t = false)]
    lm_head_q8: bool,

    /// Run AWQ per-channel activation calibration before quantizing (Q8_0/Q4_0/Q4K or --lm-head-q8).
    #[arg(long, default_value_t = false)]
    calibrate: bool,

    /// Number of calibration samples from `--tasks` to collect AWQ activation statistics.
    #[arg(long, default_value_t = 16)]
    calib_samples: usize,

    /// AWQ calibration exponent alpha in `s_j = (rms_j / mean_rms)^alpha` (default: 0.5).
    #[arg(long, default_value_t = 0.5)]
    calib_alpha: f64,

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

    /// Optional nucleus sampling top-p (e.g. 0.95).
    #[arg(long)]
    top_p: Option<f64>,

    /// Base RNG seed for stochastic sampling.
    #[arg(long, default_value_t = 42)]
    seed: u64,

    /// Number of candidate rollouts to generate per prompt (1 = standard eval, >1 = DPO rollouts).
    #[arg(long, default_value_t = 1)]
    num_samples: usize,

    /// When --num-samples > 1, make sample 0 greedy (temp=0.0) and samples 1..K-1 stochastic.
    #[arg(long, default_value_t = false)]
    include_greedy: bool,

    /// Resume into an existing --out-preds JSONL, skipping prompt IDs with >= --num-samples rows.
    #[arg(long, default_value_t = false)]
    resume: bool,

    /// Number of few-shot demonstrations prepended to each prompt (0 = zero-shot).
    #[arg(long, default_value_t = 2)]
    few_shot: usize,

    /// Optional limit on number of tasks to run.
    #[arg(long)]
    limit: Option<usize>,

    /// Number of warmup runs before timing.
    #[arg(long, default_value_t = 1)]
    warmup: usize,

    /// Batch size for inference (1 = sequential, >1 = length-bucketed batched generation).
    #[arg(long, default_value_t = 1)]
    batch_size: usize,

    /// Optional thermal cooldown sleep in milliseconds inserted every `--cooldown-every` tasks (excluded from timing).
    #[arg(long, default_value_t = 0)]
    cooldown_ms: u64,

    /// Insert `--cooldown-ms` sleep after every N completed tasks (default: 5).
    #[arg(long, default_value_t = 5)]
    cooldown_every: usize,
}

#[derive(Debug, Deserialize)]
struct TaskRow {
    id: String,
    #[serde(default)]
    category: String,
    #[serde(default)]
    difficulty: String,
    prompt: String,
    #[serde(default)]
    text_solution: String,
    #[serde(default)]
    sympy_code: String,
}

#[derive(Debug, Serialize)]
struct PredRow {
    id: String,
    category: String,
    difficulty: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    sample_idx: Option<usize>,
    #[serde(skip_serializing_if = "Option::is_none")]
    strategy: Option<String>,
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

#[derive(Debug, Deserialize)]
struct ExistingPredId {
    id: String,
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
    #[serde(skip_serializing_if = "Option::is_none")]
    gpu_vram_loaded_mb: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    gpu_vram_peak_mb: Option<f64>,
    calibrated: bool,
    load_ms: f64,
    num_tasks: usize,
    batch_size: usize,
    few_shot: usize,
    max_new_tokens: usize,
    total_input_tokens: usize,
    total_output_tokens: usize,
    wall_total_ms: f64,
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

    let file = File::open(&args.tasks)
        .with_context(|| format!("failed to open tasks {}", args.tasks.display()))?;
    let all_tasks: Vec<TaskRow> = BufReader::new(file)
        .lines()
        .filter_map(|l| l.ok())
        .filter(|l| !l.trim().is_empty())
        .map(|l| serde_json::from_str(&l))
        .collect::<Result<_, _>>()?;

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

    let wants_calib = args.calibrate && (compute_type.quant_mode().is_quantized() || args.lm_head_q8);
    let calibration = if wants_calib {
        let t_cal = Instant::now();
        let dense_model = T5Gemma2ForConditionalGeneration::from_dir_with_options(
            &args.model_dir,
            &device,
            LoadOptions {
                compute_type: ComputeType::Auto,
                load_vision: false,
                lm_head_q8: false,
                calibration: None,
            },
        )?;
        let bos = dense_model.config.resolved_decoder_start_token_id();
        let n_cal = args.calib_samples.min(all_tasks.len()).max(1);
        let mut cal_pairs = Vec::with_capacity(n_cal);
        for task in &all_tasks[..n_cal] {
            let enc = tokenizer
                .encode(task.prompt.as_str(), true)
                .map_err(|e| anyhow::anyhow!("calib encode failed: {e}"))?
                .get_ids()
                .to_vec();
            let mut dec = vec![bos];
            if !task.sympy_code.trim().is_empty() {
                let tgt = tokenizer
                    .encode(task.sympy_code.as_str(), false)
                    .map_err(|e| anyhow::anyhow!("calib target encode failed: {e}"))?;
                dec.extend(tgt.get_ids().iter().take(128).copied());
            } else {
                dec.extend([10u32, 20, 30]);
            }
            cal_pairs.push((enc, dec));
        }
        let scales = collect_calibration_scales(&dense_model, &cal_pairs, args.calib_alpha)?;
        eprintln!(
            "Collected AWQ calibration scales ({} tensors, alpha={:.2}) from {} samples in {:.1} ms",
            scales.len(),
            args.calib_alpha,
            cal_pairs.len(),
            t_cal.elapsed().as_secs_f64() * 1000.0
        );
        drop(dense_model);
        Some(scales)
    } else {
        None
    };

    let model = T5Gemma2ForConditionalGeneration::from_dir_with_options(
        &args.model_dir,
        &device,
        LoadOptions {
            compute_type,
            load_vision: args.with_vision,
            lm_head_q8: args.lm_head_q8,
            calibration,
        },
    )
    .with_context(|| format!("failed to load model from {}", args.model_dir.display()))?;
    let load_ms = t_load.elapsed().as_secs_f64() * 1000.0;
    let text_weight_mb = (model.text_weight_bytes() as f64) / (1024.0 * 1024.0);
    let gpu_weight_mb = (model.gpu_text_weight_bytes() as f64) / (1024.0 * 1024.0);
    let gpu_vram_loaded_mb = gpu_allocated_bytes(&device).map(|b| (b as f64) / (1024.0 * 1024.0));
    let mut peak_vram_bytes = gpu_allocated_bytes(&device).unwrap_or(0);

    let num_samples = args.num_samples.max(1);
    let gen_cfg = GenerationConfig {
        max_new_tokens: args.max_new_tokens,
        temperature: args.temperature,
        top_p: args.top_p,
        seed: args.seed,
        ..Default::default()
    };

    // Reserve first `few_shot` tasks as in-context examples (evaluated tasks exclude them if enough tasks exist).
    let n_demos = args.few_shot.min(all_tasks.len().saturating_sub(1));
    let demos: Vec<&TaskRow> = all_tasks.iter().take(n_demos).collect();
    let mut eval_tasks: Vec<&TaskRow> = all_tasks.iter().skip(n_demos).collect();
    if let Some(lim) = args.limit {
        eval_tasks.truncate(lim);
    }

    // Optional resume: skip prompt IDs that already have >= num_samples rows in out_preds.
    let mut skipped_resumed = 0usize;
    if args.resume && args.out_preds.exists() {
        let existing_file = File::open(&args.out_preds)?;
        let mut counts: HashMap<String, usize> = HashMap::new();
        for line in BufReader::new(existing_file).lines().map_while(Result::ok) {
            if line.trim().is_empty() {
                continue;
            }
            if let Ok(rec) = serde_json::from_str::<ExistingPredId>(&line) {
                *counts.entry(rec.id).or_insert(0) += 1;
            }
        }
        let before = eval_tasks.len();
        eval_tasks.retain(|t| counts.get(&t.id).copied().unwrap_or(0) < num_samples);
        skipped_resumed = before - eval_tasks.len();
    }

    let batch_size = args.batch_size.max(1);

    println!(
        "Loaded T5Gemma2 from {} on {:?} (act={:?}, quant={:?}, lm_head_q8={}, cal={}, vision={}, total_text={:.1} MB, gpu_weights={:.1} MB, gpu_alloc={:.1} MB) in {:.1} ms | demos={} | eval_tasks={} (resumed_skip={}) | batch_size={} | num_samples={} (greedy0={})",
        args.model_dir.display(),
        device,
        model.dtype(),
        model.quant_mode(),
        args.lm_head_q8,
        wants_calib,
        model.encoder.has_vision(),
        text_weight_mb,
        gpu_weight_mb,
        gpu_vram_loaded_mb.unwrap_or(0.0),
        load_ms,
        demos.len(),
        eval_tasks.len(),
        skipped_resumed,
        batch_size,
        num_samples,
        args.include_greedy && num_samples > 1
    );

    // Pre-tokenize all eval tasks so we can length-bucket batches when batch_size > 1.
    let mut encoded_tasks: Vec<(usize, &TaskRow, Vec<u32>)> = Vec::with_capacity(eval_tasks.len());
    for (orig_idx, task) in eval_tasks.iter().enumerate() {
        let prompt = build_prompt(task, &demos);
        let enc = tokenizer
            .encode(prompt, true)
            .map_err(|e| anyhow::anyhow!("tokenize failed: {e}"))?;
        encoded_tasks.push((orig_idx, *task, enc.get_ids().to_vec()));
    }

    // Warmup
    if !encoded_tasks.is_empty() {
        let warm_cfg = GenerationConfig {
            max_new_tokens: 8,
            ..gen_cfg.clone()
        };
        if batch_size == 1 {
            let ids = &encoded_tasks[0].2;
            for _ in 0..args.warmup {
                let _ = generate(&model, ids, None, &warm_cfg)?;
            }
        } else {
            let warm_n = batch_size.min(encoded_tasks.len());
            let warm_refs: Vec<&[u32]> = encoded_tasks[..warm_n]
                .iter()
                .map(|(_, _, ids)| ids.as_slice())
                .collect();
            for _ in 0..args.warmup {
                let _ = generate_batch(&model, &warm_refs, &warm_cfg)?;
            }
        }
    }

    if let Some(parent) = args.out_preds.parent() {
        std::fs::create_dir_all(parent)?;
    }
    if let Some(parent) = args.out_summary.parent() {
        std::fs::create_dir_all(parent)?;
    }

    let mut preds_file = if args.resume && args.out_preds.exists() {
        OpenOptions::new().append(true).open(&args.out_preds)?
    } else {
        File::create(&args.out_preds)?
    };
    let mut rows = Vec::with_capacity(eval_tasks.len() * num_samples);
    let mut prof = if args.profile {
        Some(SummaryCollector::new(true))
    } else {
        None
    };

    let t_wall_all = Instant::now();
    let mut wall_decode_ms = 0.0f64;

    if num_samples > 1 {
        // Multi-sample DPO rollout mode: expand into (task, input_ids, sample_idx, is_greedy) jobs,
        // length-bucketed so all K copies of a prompt share identical encoder length with zero waste.
        encoded_tasks.sort_by_key(|(orig_idx, _, ids)| (ids.len(), *orig_idx));

        let mut greedy_jobs: Vec<(usize, &TaskRow, &[u32], usize)> = Vec::new();
        let mut sample_jobs: Vec<(usize, &TaskRow, &[u32], usize)> = Vec::new();
        for (idx, (_, task, ids)) in encoded_tasks.iter().enumerate() {
            if args.include_greedy {
                greedy_jobs.push((idx, *task, ids.as_slice(), 0));
                for s in 1..num_samples {
                    sample_jobs.push((idx, *task, ids.as_slice(), s));
                }
            } else {
                for s in 0..num_samples {
                    sample_jobs.push((idx, *task, ids.as_slice(), s));
                }
            }
        }

        let total_jobs = greedy_jobs.len() + sample_jobs.len();
        let mut done_jobs = 0usize;

        let greedy_cfg = GenerationConfig {
            temperature: 0.0,
            top_p: None,
            ..gen_cfg.clone()
        };

        let passes: [(&str, &Vec<(usize, &TaskRow, &[u32], usize)>, &GenerationConfig); 2] = [
            ("greedy", &greedy_jobs, &greedy_cfg),
            ("sample", &sample_jobs, &gen_cfg),
        ];

        for (strategy_name, jobs, base_cfg) in passes {
            if jobs.is_empty() {
                continue;
            }
            for (chunk_idx, chunk) in jobs.chunks(batch_size).enumerate() {
                let batch_refs: Vec<&[u32]> = chunk.iter().map(|(_, _, ids, _)| *ids).collect();
                let chunk_cfg = GenerationConfig {
                    seed: base_cfg
                        .seed
                        .wrapping_add((chunk_idx as u64).wrapping_mul(10007)),
                    ..base_cfg.clone()
                };
                let stop_ref = args.stop.as_deref();
                let tok_ref = &tokenizer;
                let stop_fn = |_b: usize, ids: &[u32]| -> bool {
                    if let Some(stop_str) = stop_ref {
                        if let Ok(decoded) = tok_ref.decode(ids, true) {
                            return decoded.contains(stop_str);
                        }
                    }
                    false
                };

                let t_chunk = Instant::now();
                let outs = if let Some(ref mut collector) = prof {
                    generate_batch_with_hook_and_stop(
                        &model,
                        &batch_refs,
                        &chunk_cfg,
                        collector,
                        stop_fn,
                    )?
                } else {
                    let mut noop = NoopHook;
                    generate_batch_with_hook_and_stop(
                        &model,
                        &batch_refs,
                        &chunk_cfg,
                        &mut noop,
                        stop_fn,
                    )?
                };
                let chunk_total_ms = t_chunk.elapsed().as_secs_f64() * 1000.0;
                let chunk_enc_ms = outs.first().map(|o| o.encode_ms).unwrap_or(0.0);
                let chunk_dec_ms = (chunk_total_ms - chunk_enc_ms).max(0.0);
                wall_decode_ms += chunk_dec_ms;

                let mut chunk_out_tokens = 0usize;
                let max_in = chunk.iter().map(|(_, _, ids, _)| ids.len()).max().unwrap_or(0);
                for ((_, task, input_ids, sample_idx), out) in chunk.iter().zip(outs.into_iter()) {
                    chunk_out_tokens += out.num_generated_tokens;
                    let raw_output = tokenizer
                        .decode(&out.token_ids, true)
                        .map_err(|e| anyhow::anyhow!("decode failed: {e}"))?;
                    let prediction = clean_prediction(&raw_output);
                    let row = PredRow {
                        id: task.id.clone(),
                        category: task.category.clone(),
                        difficulty: task.difficulty.clone(),
                        sample_idx: Some(*sample_idx),
                        strategy: Some(strategy_name.to_string()),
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
                preds_file.flush()?;
                let start_idx = done_jobs + 1;
                done_jobs += chunk.len();
                let batch_tok_s = if chunk_dec_ms > 0.0 {
                    (chunk_out_tokens as f64) / (chunk_dec_ms / 1000.0)
                } else {
                    0.0
                };
                let pct_done = 100.0 * (done_jobs as f64) / (total_jobs.max(1) as f64);
                let elapsed_s = t_wall_all.elapsed().as_secs_f64();
                let eta_s = if done_jobs > 0 && done_jobs < total_jobs {
                    elapsed_s * ((total_jobs - done_jobs) as f64) / (done_jobs as f64)
                } else {
                    0.0
                };
                let eta_m = (eta_s as u64) / 60;
                let eta_rem = (eta_s as u64) % 60;
                println!(
                    "[{:04}-{:04}/{:04} | {:5.1}% | eta {:02}m{:02}s] ({:<6}) batch={:3} max_in={:3} out={:5} enc={:6.1}ms dec={:7.1}ms ({:6.1} agg tok/s)",
                    start_idx,
                    done_jobs,
                    total_jobs,
                    pct_done,
                    eta_m,
                    eta_rem,
                    strategy_name,
                    chunk.len(),
                    max_in,
                    chunk_out_tokens,
                    chunk_enc_ms,
                    chunk_dec_ms,
                    batch_tok_s,
                );
                let _ = std::io::stdout().flush();
            }
        }
    } else if batch_size == 1 {
        for (idx, (_, task, input_ids)) in encoded_tasks.iter().enumerate() {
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
            wall_decode_ms += out.decode_ms;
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
                sample_idx: None,
                strategy: None,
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
            if let Some(cur) = gpu_allocated_bytes(&device) {
                peak_vram_bytes = peak_vram_bytes.max(cur);
            }
            if args.cooldown_ms > 0
                && args.cooldown_every > 0
                && (idx + 1) % args.cooldown_every == 0
                && idx + 1 < encoded_tasks.len()
            {
                std::thread::sleep(std::time::Duration::from_millis(args.cooldown_ms));
            }
        }
    } else {
        // Sort by input length ascending to minimize encoder padding waste within each batch.
        encoded_tasks.sort_by_key(|(orig_idx, _, ids)| (ids.len(), *orig_idx));
        let total_tasks = encoded_tasks.len();
        let mut done_count = 0usize;

        for chunk in encoded_tasks.chunks(batch_size) {
            let batch_refs: Vec<&[u32]> = chunk.iter().map(|(_, _, ids)| ids.as_slice()).collect();
            let stop_ref = args.stop.as_deref();
            let tok_ref = &tokenizer;
            let stop_fn = |_b: usize, ids: &[u32]| -> bool {
                if let Some(stop_str) = stop_ref {
                    if let Ok(decoded) = tok_ref.decode(ids, true) {
                        return decoded.contains(stop_str);
                    }
                }
                false
            };

            let t_chunk = Instant::now();
            let outs = if let Some(ref mut collector) = prof {
                generate_batch_with_hook_and_stop(&model, &batch_refs, &gen_cfg, collector, stop_fn)?
            } else {
                let mut noop = NoopHook;
                generate_batch_with_hook_and_stop(&model, &batch_refs, &gen_cfg, &mut noop, stop_fn)?
            };
            let chunk_total_ms = t_chunk.elapsed().as_secs_f64() * 1000.0;
            let chunk_enc_ms = outs.first().map(|o| o.encode_ms).unwrap_or(0.0);
            let chunk_dec_ms = (chunk_total_ms - chunk_enc_ms).max(0.0);
            wall_decode_ms += chunk_dec_ms;

            let mut chunk_out_tokens = 0usize;
            let max_in = chunk.iter().map(|(_, _, ids)| ids.len()).max().unwrap_or(0);
            for ((_, task, input_ids), out) in chunk.iter().zip(outs.into_iter()) {
                chunk_out_tokens += out.num_generated_tokens;
                let raw_output = tokenizer
                    .decode(&out.token_ids, true)
                    .map_err(|e| anyhow::anyhow!("decode failed: {e}"))?;
                let prediction = clean_prediction(&raw_output);
                let row = PredRow {
                    id: task.id.clone(),
                    category: task.category.clone(),
                    difficulty: task.difficulty.clone(),
                    sample_idx: None,
                    strategy: None,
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
            let start_idx = done_count + 1;
            done_count += chunk.len();
            let batch_tok_s = if chunk_dec_ms > 0.0 {
                (chunk_out_tokens as f64) / (chunk_dec_ms / 1000.0)
            } else {
                0.0
            };
            println!(
                "[{:03}-{:03}/{:03}] batch={:2} max_in={:3} out={:4} enc={:6.1}ms dec={:7.1}ms ({:6.1} agg tok/s)",
                start_idx,
                done_count,
                total_tasks,
                chunk.len(),
                max_in,
                chunk_out_tokens,
                chunk_enc_ms,
                chunk_dec_ms,
                batch_tok_s,
            );
        }
    }
    let wall_total_ms = t_wall_all.elapsed().as_secs_f64() * 1000.0;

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
        gpu_vram_loaded_mb,
        gpu_vram_peak_mb: gpu_vram_loaded_mb.map(|_| (peak_vram_bytes as f64) / (1024.0 * 1024.0)),
        calibrated: wants_calib,
        load_ms,
        num_tasks: rows.len(),
        batch_size,
        few_shot: demos.len(),
        max_new_tokens: args.max_new_tokens,
        total_input_tokens: total_in,
        total_output_tokens: total_out,
        wall_total_ms,
        mean_encode_ms: rows.iter().map(|r| r.encode_ms).sum::<f64>() / n,
        mean_ttft_ms: rows.iter().map(|r| r.ttft_ms).sum::<f64>() / n,
        mean_decode_ms: total_dec_ms / n,
        mean_total_ms: rows.iter().map(|r| r.total_ms).sum::<f64>() / n,
        p50_total_ms: percentile(&totals, 0.50),
        p95_total_ms: percentile(&totals, 0.95),
        mean_decode_tok_per_sec: rows.iter().map(|r| r.decode_tok_per_sec).sum::<f64>() / n,
        aggregate_decode_tok_per_sec: if wall_decode_ms > 0.0 {
            (total_out as f64) / (wall_decode_ms / 1000.0)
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
