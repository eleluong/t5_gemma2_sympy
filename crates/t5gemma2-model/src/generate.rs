use std::time::Instant;

use candle_core::{DType, Device, Result, Tensor, D};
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

/// Fast argmax over the last dimension of `[B, 1, V]` logits, returning `Vec<u32>` on CPU.
/// Uses the fused 2-stage Metal argmax kernel directly on `BF16`/`F16`/`F32` (no `F32` cast).
fn fast_greedy_argmax(logits: &Tensor) -> Result<Vec<u32>> {
    let logits_2d = logits.squeeze(1)?;
    #[cfg(feature = "metal")]
    if logits_2d.device().is_metal()
        && crate::metal_fused::metal_fused_enabled()
        && matches!(logits_2d.dtype(), DType::BF16 | DType::F16 | DType::F32)
    {
        return crate::metal_fused::fused_argmax_last_dim(&logits_2d)?
            .to_device(&Device::Cpu)?
            .to_vec1::<u32>();
    }
    logits_2d
        .to_dtype(DType::F32)?
        .argmax(D::Minus1)?
        .to_device(&Device::Cpu)?
        .to_vec1::<u32>()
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

    let fast_greedy =
        gen_cfg.temperature <= 0.0 && (gen_cfg.repetition_penalty - 1.0).abs() <= 1e-6;
    let fast_gpu_sample = !fast_greedy
        && !device.is_cpu()
        && gen_cfg.temperature > 0.0
        && (gen_cfg.repetition_penalty - 1.0).abs() <= 1e-6;
    if fast_gpu_sample {
        let _ = device.set_seed(gen_cfg.seed);
    }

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
        let next_tok = if fast_greedy {
            fast_greedy_argmax(&logits)?[0]
        } else if fast_gpu_sample {
            let logits_2d = logits.squeeze(1)?.to_dtype(DType::F32)?;
            sample_batch_on_device(&logits_2d, gen_cfg)?[0]
        } else {
            let logits_1d = logits
                .squeeze(0)?
                .squeeze(0)?
                .to_device(&Device::Cpu)?
                .to_dtype(DType::F32)?
                .to_vec1::<f32>()?;
            sample_next_token(&logits_1d, &generated, gen_cfg, &mut rng)?
        };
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

/// Run batched autoregressive generation for multiple prompts (`batch_size >= 1`, text-only).
///
/// Encoder inputs are right-padded with `pad_token_id` and masked via `attention_mask`,
/// so each sequence produces identical tokens to single-item `generate`.
pub fn generate_batch(
    model: &T5Gemma2ForConditionalGeneration,
    batch_input_ids: &[&[u32]],
    gen_cfg: &GenerationConfig,
) -> anyhow::Result<Vec<GenerationOutput>> {
    let mut hook = NoopHook;
    generate_batch_with_hook_and_stop(model, batch_input_ids, gen_cfg, &mut hook, |_, _| false)
}

/// Run batched autoregressive generation with an optional profiling `ModelHook` and a per-item
/// early-stop predicate `should_stop(batch_idx, &generated_tokens)`.
pub fn generate_batch_with_hook_and_stop<H, F>(
    model: &T5Gemma2ForConditionalGeneration,
    batch_input_ids: &[&[u32]],
    gen_cfg: &GenerationConfig,
    hook: &mut H,
    mut should_stop: F,
) -> anyhow::Result<Vec<GenerationOutput>>
where
    H: ModelHook,
    F: FnMut(usize, &[u32]) -> bool,
{
    let batch_size = batch_input_ids.len();
    if batch_size == 0 {
        return Ok(Vec::new());
    }
    if batch_size == 1 {
        let out = generate_with_hook_and_stop(
            model,
            batch_input_ids[0],
            None,
            gen_cfg,
            hook,
            |ids| should_stop(0, ids),
        )?;
        return Ok(vec![out]);
    }

    let device = model.device();
    let pad_id = model.config.resolved_pad_token_id();
    let max_enc_len = batch_input_ids
        .iter()
        .map(|s| s.len())
        .max()
        .unwrap_or(0)
        .max(1);

    let mut enc_ids_flat = vec![pad_id; batch_size * max_enc_len];
    let mut enc_mask = Vec::with_capacity(batch_size);
    for (b, ids) in batch_input_ids.iter().enumerate() {
        let row_start = b * max_enc_len;
        enc_ids_flat[row_start..row_start + ids.len()].copy_from_slice(ids);
        let mut mask_row = vec![0u32; max_enc_len];
        for m in mask_row.iter_mut().take(ids.len()) {
            *m = 1;
        }
        enc_mask.push(mask_row);
    }

    let enc_ids = Tensor::from_vec(enc_ids_flat, (batch_size, max_enc_len), device)?;
    let t_enc = Instant::now();
    let mut enc_hidden = model.encode_with_hook(&enc_ids, Some(&enc_mask), None, hook)?;
    let encode_ms = t_enc.elapsed().as_secs_f64() * 1000.0;

    let start_id = gen_cfg
        .decoder_start_token_id
        .unwrap_or_else(|| model.config.resolved_decoder_start_token_id());
    let eos_ids = gen_cfg
        .eos_token_ids
        .clone()
        .unwrap_or_else(|| model.config.resolved_eos_token_ids());

    let mut cache = model.new_cache();
    let mut generated: Vec<Vec<u32>> = vec![Vec::with_capacity(gen_cfg.max_new_tokens); batch_size];
    let mut finished = vec![false; batch_size];
    let mut stopped_on_eos = vec![false; batch_size];
    let mut finish_decode_ms = vec![0.0f64; batch_size];
    let mut rngs: Vec<StdRng> = (0..batch_size)
        .map(|i| StdRng::seed_from_u64(gen_cfg.seed.wrapping_add(i as u64)))
        .collect();
    let mut ttft_ms = 0.0;

    // Active-batch tracking: maps compact slot `0..cur_b` -> original batch index `0..batch_size`.
    let mut active_orig: Vec<usize> = (0..batch_size).collect();
    let mut local_finished = vec![false; batch_size];
    let mut next_tokens = vec![start_id; batch_size];

    let no_rep_penalty = (gen_cfg.repetition_penalty - 1.0).abs() <= 1e-6;
    let fast_greedy = gen_cfg.temperature <= 0.0 && no_rep_penalty;
    let fast_gpu_sample = !fast_greedy && !device.is_cpu() && gen_cfg.temperature > 0.0 && no_rep_penalty;
    if fast_gpu_sample {
        let _ = device.set_seed(gen_cfg.seed);
    }

    let t_dec = Instant::now();
    for step in 0..gen_cfg.max_new_tokens {
        let cur_b = active_orig.len();
        let dec_ids = Tensor::from_vec(next_tokens.clone(), (cur_b, 1), device)?;
        let logits = model.decode_step_with_hook(
            &dec_ids,
            &enc_hidden,
            None,
            Some(&enc_mask),
            Some(&mut cache),
            true,
            hook,
        )?; // [cur_b, 1, vocab]

        let sampled: Vec<u32> = if fast_greedy {
            fast_greedy_argmax(&logits)?
        } else if fast_gpu_sample {
            let logits_2d = logits.squeeze(1)?.to_dtype(DType::F32)?;
            sample_batch_on_device(&logits_2d, gen_cfg)?
        } else {
            let logits_2d = logits
                .squeeze(1)?
                .to_device(&Device::Cpu)?
                .to_dtype(DType::F32)?
                .to_vec2::<f32>()?;
            let mut toks = Vec::with_capacity(cur_b);
            for local_i in 0..cur_b {
                if local_finished[local_i] {
                    toks.push(pad_id);
                } else {
                    let orig_b = active_orig[local_i];
                    toks.push(sample_next_token(
                        &logits_2d[local_i],
                        &generated[orig_b],
                        gen_cfg,
                        &mut rngs[orig_b],
                    )?);
                }
            }
            toks
        };

        let step_elapsed_ms = t_dec.elapsed().as_secs_f64() * 1000.0;
        if step == 0 {
            ttft_ms = encode_ms + step_elapsed_ms;
        }

        let mut remaining_active = 0usize;
        for local_i in 0..cur_b {
            if local_finished[local_i] {
                next_tokens[local_i] = pad_id;
                continue;
            }
            let orig_b = active_orig[local_i];
            let next_tok = sampled[local_i];
            generated[orig_b].push(next_tok);
            if eos_ids.contains(&next_tok) || should_stop(orig_b, &generated[orig_b]) {
                finished[orig_b] = true;
                local_finished[local_i] = true;
                stopped_on_eos[orig_b] = true;
                finish_decode_ms[orig_b] = step_elapsed_ms;
                next_tokens[local_i] = pad_id;
            } else {
                next_tokens[local_i] = next_tok;
                remaining_active += 1;
            }
        }
        if remaining_active == 0 {
            break;
        }

        // Dynamic active-batch compaction: shrink batch + KV cache once enough sequences finish
        // so tail stragglers do not keep running full batch_size through all decoder layers + lm_head.
        if remaining_active < cur_b
            && (remaining_active * 4 <= cur_b * 3
                || cur_b - remaining_active >= 8
                || remaining_active <= 8)
        {
            let mut keep_local: Vec<u32> = Vec::with_capacity(remaining_active);
            let mut new_active_orig: Vec<usize> = Vec::with_capacity(remaining_active);
            let mut new_next_tokens: Vec<u32> = Vec::with_capacity(remaining_active);
            let mut new_enc_mask: Vec<Vec<u32>> = Vec::with_capacity(remaining_active);
            for local_i in 0..cur_b {
                if !local_finished[local_i] {
                    keep_local.push(local_i as u32);
                    new_active_orig.push(active_orig[local_i]);
                    new_next_tokens.push(next_tokens[local_i]);
                    new_enc_mask.push(std::mem::take(&mut enc_mask[local_i]));
                }
            }
            let keep_idx = Tensor::from_vec(keep_local, (remaining_active,), device)?;
            enc_hidden = enc_hidden.contiguous()?.index_select(&keep_idx, 0)?;
            cache.index_select(&keep_idx)?;
            enc_mask = new_enc_mask;
            active_orig = new_active_orig;
            next_tokens = new_next_tokens;
            local_finished = vec![false; remaining_active];
        }
    }
    let batch_decode_ms = t_dec.elapsed().as_secs_f64() * 1000.0;

    let mut outputs = Vec::with_capacity(batch_size);
    for b in 0..batch_size {
        let dec_ms = if finished[b] {
            finish_decode_ms[b]
        } else {
            batch_decode_ms
        };
        let total_ms = encode_ms + dec_ms;
        let num_gen = generated[b].len();
        let decode_tok_per_sec = if dec_ms > 0.0 {
            (num_gen as f64) / (dec_ms / 1000.0)
        } else {
            0.0
        };
        outputs.push(GenerationOutput {
            num_generated_tokens: num_gen,
            token_ids: std::mem::take(&mut generated[b]),
            encode_ms,
            ttft_ms,
            decode_ms: dec_ms,
            total_ms,
            decode_tok_per_sec,
            stopped_on_eos: stopped_on_eos[b],
        });
    }
    Ok(outputs)
}

/// On-device batched temperature + top-k / top-p sampling via GPU binary-search threshold + Gumbel-Max.
///
/// Transfers only `[B]` sampled `u32` token IDs to CPU (256 bytes for `B=64`) instead of `[B, vocab]`
/// F32 logits (67 MB for `B=64, V=262144`), eliminating the CPU full-vocab sort bottleneck.
pub fn sample_batch_on_device(logits_2d: &Tensor, cfg: &GenerationConfig) -> Result<Vec<u32>> {
    let (b, vocab) = logits_2d.dims2()?;
    let device = logits_2d.device();
    let scaled = (logits_2d * (1.0 / cfg.temperature))?;

    let top_p = cfg.top_p.filter(|&p| p > 0.0 && p < 1.0).map(|p| p as f32);
    let top_k = cfg.top_k.filter(|&k| k > 0 && k < vocab);

    let final_mask = if top_p.is_none() && top_k.is_none() {
        None
    } else {
        let probs = candle_nn::ops::softmax_last_dim(&scaled)?;
        let p_max = probs.max_keepdim(D::Minus1)?; // [B, 1]
        let zeros_bv = probs.zeros_like()?;
        let min_tau = Tensor::from_vec(vec![1e-7f32; b], (b, 1), device)?;

        let tau_p = if let Some(p_thresh) = top_p {
            let top_p_t = Tensor::from_vec(vec![p_thresh; b], (b, 1), device)?;
            let mut lo = Tensor::zeros((b, 1), DType::F32, device)?;
            let mut hi = p_max.clone();
            for _ in 0..16 {
                let mid = ((&lo + &hi)? * 0.5)?;
                let mask = probs.ge(&mid.broadcast_as((b, vocab))?)?;
                let mass = mask.where_cond(&probs, &zeros_bv)?.sum_keepdim(D::Minus1)?;
                let cond = mass.ge(&top_p_t)?;
                lo = cond.where_cond(&mid, &lo)?;
                hi = cond.where_cond(&hi, &mid)?;
            }
            Some(lo.maximum(&min_tau)?)
        } else {
            None
        };

        let tau_k = if let Some(k) = top_k {
            let k_t = Tensor::from_vec(vec![k as f32; b], (b, 1), device)?;
            let mut lo = Tensor::zeros((b, 1), DType::F32, device)?;
            let mut hi = p_max.clone();
            for _ in 0..16 {
                let mid = ((&lo + &hi)? * 0.5)?;
                let mask = probs.ge(&mid.broadcast_as((b, vocab))?)?;
                let count = mask.to_dtype(DType::F32)?.sum_keepdim(D::Minus1)?;
                let cond = count.gt(&k_t)?;
                lo = cond.where_cond(&mid, &lo)?;
                hi = cond.where_cond(&hi, &mid)?;
            }
            Some(hi.maximum(&min_tau)?.minimum(&p_max)?)
        } else {
            None
        };

        let tau = match (tau_p, tau_k) {
            (Some(tp), Some(tk)) => tp.maximum(&tk)?.minimum(&p_max)?,
            (Some(tp), None) => tp.minimum(&p_max)?,
            (None, Some(tk)) => tk,
            (None, None) => unreachable!(),
        };

        Some(probs.ge(&tau.broadcast_as((b, vocab))?)?)
    };

    // Keep u strictly inside (0, 1) so Gumbel noise -ln(-ln(u)) is always finite (never +inf),
    // and apply top-p/top-k masking AFTER adding Gumbel noise so masked tokens can never win.
    let u = Tensor::rand(1e-6f32, 1.0f32 - 1e-6f32, (b, vocab), device)?
        .clamp(1e-6f32, 1.0f32 - 1e-6f32)?;
    let gumbel = u.log()?.neg()?.log()?.neg()?;
    let noisy = (&scaled + &gumbel)?;
    let scores = match final_mask {
        Some(mask) => {
            let neg_inf = (noisy.zeros_like()? + (-1e30f64))?;
            mask.where_cond(&noisy, &neg_inf)?
        }
        None => noisy,
    };
    scores
        .argmax(D::Minus1)?
        .to_device(&Device::Cpu)?
        .to_vec1::<u32>()
}

pub fn sample_next_token(
    raw_logits: &[f32],
    history: &[u32],
    cfg: &GenerationConfig,
    rng: &mut StdRng,
) -> Result<u32> {
    let apply_rep = (cfg.repetition_penalty - 1.0).abs() > 1e-6 && !history.is_empty();
    let mut owned_logits: Vec<f32>;
    let logits: &[f32] = if apply_rep {
        owned_logits = raw_logits.to_vec();
        let penalty = cfg.repetition_penalty as f32;
        for &tok in history {
            let idx = tok as usize;
            if idx < owned_logits.len() {
                if owned_logits[idx] > 0.0 {
                    owned_logits[idx] /= penalty;
                } else {
                    owned_logits[idx] *= penalty;
                }
            }
        }
        &owned_logits
    } else {
        raw_logits
    };

    // Greedy argmax path.
    if cfg.temperature <= 0.0 {
        let (best_idx, _) = logits
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.partial_cmp(b.1).unwrap_or(std::cmp::Ordering::Equal))
            .unwrap_or((0, &0.0));
        return Ok(best_idx as u32);
    }

    let inv_t = 1.0 / (cfg.temperature as f32);
    let p_thresh = cfg.top_p.filter(|&p| p > 0.0 && p < 1.0).map(|p| p as f32);
    let top_k = cfg.top_k.filter(|&k| k > 0 && k < logits.len());

    // Fast O(V) top-p path when top_k is not set: filter out negligible logits (< max - 14.0)
    // before sorting so we sort ~5-100 tokens instead of the full 262k vocabulary.
    if top_k.is_none() {
        let mut max_s = f32::NEG_INFINITY;
        for &v in logits {
            let s = v * inv_t;
            if s > max_s {
                max_s = s;
            }
        }
        if let Some(p_cut) = p_thresh {
            let cutoff = max_s - 14.0;
            let mut sum_exp = 0.0f32;
            let mut filtered: Vec<(usize, f32)> = Vec::with_capacity(64);
            for (i, &v) in logits.iter().enumerate() {
                let s = v * inv_t;
                let e = (s - max_s).exp();
                sum_exp += e;
                if s >= cutoff {
                    filtered.push((i, e));
                }
            }
            if sum_exp > 0.0 && !filtered.is_empty() {
                filtered.sort_unstable_by(|a, b| {
                    b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal)
                });
                let target_mass = p_cut * sum_exp;
                let mut cum = 0.0f32;
                let mut keep = 0usize;
                for &(_, e) in &filtered {
                    cum += e;
                    keep += 1;
                    if cum >= target_mass {
                        break;
                    }
                }
                if cum >= target_mass {
                    keep = keep.max(1);
                    let probs: Vec<f32> = filtered[..keep].iter().map(|(_, e)| *e).collect();
                    let dist = WeightedIndex::new(&probs)
                        .map_err(|e| candle_core::Error::Msg(format!("sampling failed: {e}")))?;
                    return Ok(filtered[dist.sample(rng)].0 as u32);
                }
            }
        } else {
            // Pure temperature sampling without top_k/top_p: no sorting required.
            let probs: Vec<f32> = logits.iter().map(|&v| (v * inv_t - max_s).exp()).collect();
            let dist = WeightedIndex::new(&probs)
                .map_err(|e| candle_core::Error::Msg(format!("sampling failed: {e}")))?;
            return Ok(dist.sample(rng) as u32);
        }
    }

    // General path (with top_k or ultra-flat top_p fallback): use O(V) quickselect when top_k is set.
    let mut candidates: Vec<(usize, f32)> = logits
        .iter()
        .enumerate()
        .map(|(i, &v)| (i, v * inv_t))
        .collect();

    if let Some(k) = top_k {
        let k = k.max(1).min(candidates.len());
        candidates.select_nth_unstable_by(k - 1, |a, b| {
            b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal)
        });
        candidates.truncate(k);
        candidates.sort_unstable_by(|a, b| {
            b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal)
        });
    } else if p_thresh.is_some() {
        candidates.sort_unstable_by(|a, b| {
            b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal)
        });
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

    if let Some(p_cut) = p_thresh {
        let mut cum = 0.0f32;
        let mut keep = 0usize;
        for &p in &probs {
            cum += p;
            keep += 1;
            if cum >= p_cut {
                break;
            }
        }
        keep = keep.max(1);
        candidates.truncate(keep);
        probs.truncate(keep);
    }

    let dist = WeightedIndex::new(&probs)
        .map_err(|e| candle_core::Error::Msg(format!("sampling failed: {e}")))?;
    Ok(candidates[dist.sample(rng)].0 as u32)
}
