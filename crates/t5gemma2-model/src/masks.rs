use candle_core::{DType, Device, Result, Tensor};

const NEG_INF: f32 = -1e9;

/// Holds the two encoder attention masks (both `[B, 1, L, L]` additive biases, `0.0` keep / `-inf` mask).
/// A `None` entry means "no masking needed" (all tokens valid and full attention).
pub struct EncoderAttentionMasks {
    pub full: Option<Tensor>,
    pub sliding: Option<Tensor>,
}

/// Holds the two decoder merged attention masks (`[B, 1, Q, past + Q + enc_len]`).
pub struct DecoderMergedMasks {
    pub full: Tensor,
    pub sliding: Tensor,
}

/// Build bidirectional `full_attention` and `sliding_attention` masks for the encoder.
///
/// Mirrors `sliding_window_mask_function(sliding_window, is_causal=False)` in HF `modeling_t5gemma2.py`:
/// `left_window = (W + 1) / 2`, `right_window = W / 2 + 1`,
/// allowed iff `(dist >= 0 && dist < left_window) || (dist < 0 && -dist < right_window)`.
pub fn build_encoder_masks(
    attention_mask: Option<&[Vec<u32>]>,
    batch_size: usize,
    seq_len: usize,
    sliding_window: Option<usize>,
    dtype: DType,
    device: &Device,
) -> Result<EncoderAttentionMasks> {
    let has_padding = attention_mask
        .map(|rows| rows.iter().any(|r| r.iter().any(|&m| m == 0)))
        .unwrap_or(false);

    let full = if has_padding {
        let rows = attention_mask.unwrap();
        let mut data = vec![0.0f32; batch_size * seq_len * seq_len];
        for b in 0..batch_size {
            let row = &rows[b];
            for q in 0..seq_len {
                for k in 0..seq_len {
                    if row.get(k).copied().unwrap_or(0) == 0 {
                        data[(b * seq_len + q) * seq_len + k] = NEG_INF;
                    }
                }
            }
        }
        let t = Tensor::from_vec(data, (batch_size, 1, seq_len, seq_len), device)?;
        Some(if dtype != DType::F32 {
            t.to_dtype(dtype)?
        } else {
            t
        })
    } else {
        None
    };

    let sliding = match sliding_window {
        Some(w) if seq_len > (w + 1) / 2 || has_padding => {
            let left_w = ((w + 1) / 2) as isize;
            let right_w = (w / 2 + 1) as isize;
            let mut data = vec![0.0f32; batch_size * seq_len * seq_len];
            for b in 0..batch_size {
                let row = attention_mask.map(|r| r[b].as_slice());
                for q in 0..seq_len {
                    for k in 0..seq_len {
                        let dist = q as isize - k as isize;
                        let in_window = (dist >= 0 && dist < left_w) || (dist < 0 && -dist < right_w);
                        let valid_key = row.map(|r| r.get(k).copied().unwrap_or(0) != 0).unwrap_or(true);
                        if !in_window || !valid_key {
                            data[(b * seq_len + q) * seq_len + k] = NEG_INF;
                        }
                    }
                }
            }
            let t = Tensor::from_vec(data, (batch_size, 1, seq_len, seq_len), device)?;
            Some(if dtype != DType::F32 {
                t.to_dtype(dtype)?
            } else {
                t
            })
        }
        _ => full.clone(),
    };

    Ok(EncoderAttentionMasks { full, sliding })
}

/// Build merged `[self_attn | cross_attn]` additive masks for `T5Gemma2MergedAttention`.
///
/// Output shape for both `full` and `sliding` is `[B, 1, q_len, past_len + q_len + enc_len]`.
pub fn build_decoder_merged_masks(
    batch_size: usize,
    q_len: usize,
    past_len: usize,
    enc_len: usize,
    decoder_attention_mask: Option<&[Vec<u32>]>,
    encoder_attention_mask: Option<&[Vec<u32>]>,
    sliding_window: Option<usize>,
    dtype: DType,
    device: &Device,
) -> Result<DecoderMergedMasks> {
    let kv_self_len = past_len + q_len;
    let total_k = kv_self_len + enc_len;

    let mut full_data = vec![0.0f32; batch_size * q_len * total_k];
    let mut sliding_data = vec![0.0f32; batch_size * q_len * total_k];
    let sw = sliding_window.map(|w| w as isize);

    for b in 0..batch_size {
        let dec_row = decoder_attention_mask.map(|r| r[b].as_slice());
        let enc_row = encoder_attention_mask.map(|r| r[b].as_slice());

        for qi in 0..q_len {
            let abs_q = (past_len + qi) as isize;
            let base = (b * q_len + qi) * total_k;

            // Self-attention segment [0 .. past_len + q_len)
            for k in 0..kv_self_len {
                let abs_k = k as isize;
                let dist = abs_q - abs_k;
                let dec_valid = dec_row
                    .map(|r| r.get(k).copied().unwrap_or(1) != 0)
                    .unwrap_or(true);
                let causal_ok = dist >= 0 && dec_valid;
                if !causal_ok {
                    full_data[base + k] = NEG_INF;
                    sliding_data[base + k] = NEG_INF;
                } else if let Some(w) = sw {
                    if dist >= w {
                        sliding_data[base + k] = NEG_INF;
                    }
                }
            }

            // Cross-attention segment [kv_self_len .. total_k)
            for ek in 0..enc_len {
                let enc_valid = enc_row
                    .map(|r| r.get(ek).copied().unwrap_or(1) != 0)
                    .unwrap_or(true);
                if !enc_valid {
                    full_data[base + kv_self_len + ek] = NEG_INF;
                    sliding_data[base + kv_self_len + ek] = NEG_INF;
                }
            }
        }
    }

    let full = Tensor::from_vec(full_data, (batch_size, 1, q_len, total_k), device)?;
    let sliding = Tensor::from_vec(sliding_data, (batch_size, 1, q_len, total_k), device)?;
    if dtype != DType::F32 {
        Ok(DecoderMergedMasks {
            full: full.to_dtype(dtype)?,
            sliding: sliding.to_dtype(dtype)?,
        })
    } else {
        Ok(DecoderMergedMasks { full, sliding })
    }
}
