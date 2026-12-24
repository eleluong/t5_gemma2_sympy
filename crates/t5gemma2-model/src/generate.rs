use std::time::Instant;

use candle_core::{DType, Device, Result, Tensor};
use rand::distributions::WeightedIndex;
use rand::prelude::*;
use serde::{Deserialize, Serialize};

use crate::hooks::{ModelHook, NoopHook};
use crate::model::T5Gemma2ForConditionalGeneration;

/// Decoding parameters for autoregressive generation.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GenerationConfig {
    pub max_new_tokens: usize,
    pub temperature: f64,
    pub top_k: Option<usize>,
    pub top_p: Option<f64>,
    pub repetition_penalty: f64,
    pub seed: u64,
    pub eos_token_ids: Option<Vec<u32>>,
    pub decoder_start_token_id: Option<u32>,
}

impl Default for GenerationConfig {
    fn default() -> Self {
        Self {
            max_new_tokens: 128,
            temperature: 0.0,
            top_k: None,
            top_p: None,
            repetition_penalty: 1.0,
            seed: 42,
            eos_token_ids: None,
            decoder_start_token_id: None,
        }
    }
}

/// Output of `generate`.
#[derive(Debug, Clone, Serialize)]
pub struct GenerationOutput {
    pub token_ids: Vec<u32>,
    pub encode_ms: f64,
    pub ttft_ms: f64,
    pub decode_ms: f64,
    pub total_ms: f64,
    pub decode_tok_per_sec: f64,
    pub num_generated_tokens: usize,
    pub stopped_on_eos: bool,
}

/// Run autoregressive generation for a single prompt (`batch_size = 1`, optional `pixel_values`).
pub fn generate(
    model: &T5Gemma2ForConditionalGeneration,
    input_ids: &[u32],
    pixel_values: Option<&Tensor>,
    gen_cfg: &GenerationConfig,
) -> anyhow::Result<GenerationOutput> {
    let mut hook = NoopHook;
    generate_with_hook_and_stop(model, input_ids, pixel_values, gen_cfg, &mut hook, |_| false)
}

/// Run autoregressive generation with an optional profiling `ModelHook` and a custom
/// early-stop predicate `should_stop(&generated_tokens)` (e.g. stop-sequence matching).
pub fn generate_with_hook_and_stop<H, F>(
    model: &T5Gemma2ForConditionalGeneration,
    input_ids: &[u32],
    pixel_values: Option<&Tensor>,
    gen_cfg: &GenerationConfig,
    hook: &mut H,
    mut should_stop: F,
) -> anyhow::Result<GenerationOutput>
where
    H: ModelHook,
    F: FnMut(&[u32]) -> bool,
{
    let device = model.device();
    let enc_len = input_ids.len();
    let enc_ids = Tensor::from_vec(input_ids.to_vec(), (1, enc_len), device)?;
    let enc_mask = vec![vec![1u32; enc_len]];

    let t_enc = Instant::now();
    let enc_hidden = model.encode_with_hook(&enc_ids, Some(&enc_mask), pixel_values, hook)?;
    let encode_ms = t_enc.elapsed().as_secs_f64() * 1000.0;

    let start_id = gen_cfg
        .decoder_start_token_id
        .unwrap_or_else(|| model.config.resolved_decoder_start_token_id());
    let eos_ids = gen_cfg
        .eos_token_ids
        .clone()
        .unwrap_or_else(|| model.config.resolved_eos_token_ids());

    let mut cache = model.new_cache();
    let mut generated = Vec::with_capacity(gen_cfg.max_new_tokens);
    let mut next_input = vec![start_id];
    let mut rng = StdRng::seed_from_u64(gen_cfg.seed);
    let mut stopped_on_eos = false;
    let mut ttft_ms = 0.0;

    let t_dec = Instant::now();
    for step in 0..gen_cfg.max_new_tokens {
        let dec_ids = Tensor::from_vec(next_input.clone(), (1, next_input.len()), device)?;
        let logits = model.decode_step_with_hook(
            &dec_ids,
            &enc_hidden,
            None,
            Some(&enc_mask),
            Some(&mut cache),
            true,
            hook,
        )?; // [1, 1, vocab]
        let logits_1d = logits
            .squeeze(0)?
            .squeeze(0)?
            .to_device(&Device::Cpu)?
            .to_dtype(DType::F32)?
            .to_vec1::<f32>()?;

        let next_tok = sample_next_token(&logits_1d, &generated, gen_cfg, &mut rng)?;
        if step == 0 {
            ttft_ms = encode_ms + t_dec.elapsed().as_secs_f64() * 1000.0;
        }
        generated.push(next_tok);
        if eos_ids.contains(&next_tok) || should_stop(&generated) {
            stopped_on_eos = true;
            break;
        }
        next_input = vec![next_tok];
    }
    let decode_ms = t_dec.elapsed().as_secs_f64() * 1000.0;
    let total_ms = encode_ms + decode_ms;
    let decode_tok_per_sec = if decode_ms > 0.0 {
        (generated.len() as f64) / (decode_ms / 1000.0)
    } else {
        0.0
    };

    Ok(GenerationOutput {
        num_generated_tokens: generated.len(),
        token_ids: generated,
        encode_ms,
        ttft_ms,
        decode_ms,
        total_ms,
        decode_tok_per_sec,
        stopped_on_eos,
    })
}

pub fn sample_next_token(
    raw_logits: &[f32],
    history: &[u32],
    cfg: &GenerationConfig,
    rng: &mut StdRng,
) -> Result<u32> {
    let mut logits = raw_logits.to_vec();

    // Apply Hugging Face style repetition penalty.
    if (cfg.repetition_penalty - 1.0).abs() > 1e-6 && !history.is_empty() {
        let penalty = cfg.repetition_penalty as f32;
        for &tok in history {
            let idx = tok as usize;
            if idx < logits.len() {
                if logits[idx] > 0.0 {
                    logits[idx] /= penalty;
                } else {
                    logits[idx] *= penalty;
                }
            }
        }
    }

    // Greedy argmax path.
    if cfg.temperature <= 0.0 {
        let (best_idx, _) = logits
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.partial_cmp(b.1).unwrap_or(std::cmp::Ordering::Equal))
            .unwrap_or((0, &0.0));
        return Ok(best_idx as u32);
    }

    // Temperature scaling.
    let inv_t = 1.0 / (cfg.temperature as f32);
    let mut candidates: Vec<(usize, f32)> = logits
        .into_iter()
        .enumerate()
        .map(|(i, v)| (i, v * inv_t))
        .collect();

    // Sort descending by logit for top-k / top-p truncation.
    if cfg.top_k.is_some() || cfg.top_p.is_some() {
        candidates.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
    }

    if let Some(k) = cfg.top_k {
        let k = k.max(1).min(candidates.len());
        candidates.truncate(k);
    }

    let max_logit = candidates
        .iter()
        .map(|(_, v)| *v)
        .fold(f32::NEG_INFINITY, f32::max);
    let mut probs: Vec<f32> = candidates.iter().map(|(_, v)| (v - max_logit).exp()).collect();
    let sum: f32 = probs.iter().sum();
    if sum > 0.0 {
        for p in &mut probs {
            *p /= sum;
        }
    }

    if let Some(p_thresh) = cfg.top_p {
        let p_thresh = p_thresh as f32;
        if p_thresh < 1.0 {
            let mut cum = 0.0f32;
            let mut keep = 0usize;
            for &p in &probs {
                cum += p;
                keep += 1;
                if cum >= p_thresh {
                    break;
                }
            }
            keep = keep.max(1);
            candidates.truncate(keep);
            probs.truncate(keep);
        }
    }

    let dist = WeightedIndex::new(&probs)
        .map_err(|e| candle_core::Error::Msg(format!("sampling failed: {e}")))?;
    Ok(candidates[dist.sample(rng)].0 as u32)
}
