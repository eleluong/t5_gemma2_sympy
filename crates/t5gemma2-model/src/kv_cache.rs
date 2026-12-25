use candle_core::{Result, Tensor};

/// Per-layer self-attention KV cache (`[B, n_kv_heads, L, head_dim]`).
#[derive(Debug, Clone, Default)]
pub struct LayerKvCache {
    k: Option<Tensor>,
    v: Option<Tensor>,
}

impl LayerKvCache {
    pub fn seq_len(&self) -> usize {
        self.k.as_ref().and_then(|t| t.dim(2).ok()).unwrap_or(0)
    }

    pub fn append(&mut self, new_k: Tensor, new_v: Tensor) -> Result<(Tensor, Tensor)> {
        let (k, v) = match (self.k.take(), self.v.take()) {
            (Some(prev_k), Some(prev_v)) => (
                Tensor::cat(&[&prev_k, &new_k], 2)?,
                Tensor::cat(&[&prev_v, &new_v], 2)?,
            ),
            _ => (new_k, new_v),
        };
        self.k = Some(k.clone());
        self.v = Some(v.clone());
        Ok((k, v))
    }

    pub fn clear(&mut self) {
        self.k = None;
        self.v = None;
    }

    /// Compact batch dimension (dim 0) to keep only active sequence indices.
    pub fn index_select(&mut self, indices: &Tensor) -> Result<()> {
        if let (Some(k), Some(v)) = (self.k.take(), self.v.take()) {
            self.k = Some(k.contiguous()?.index_select(indices, 0)?);
            self.v = Some(v.contiguous()?.index_select(indices, 0)?);
        }
        Ok(())
    }
}

/// Encoder-decoder cache matching `transformers.EncoderDecoderCache` for T5Gemma 2:
/// - `self_attn[layer]` grows autoregressively along sequence dim 2.
/// - `cross_attn[layer]` is computed once from `encoder_hidden_states` and reused for all decode steps.
#[derive(Debug, Clone)]
pub struct EncoderDecoderCache {
    self_attn: Vec<LayerKvCache>,
    cross_attn: Vec<Option<(Tensor, Tensor)>>,
}

impl EncoderDecoderCache {
    pub fn new(num_layers: usize) -> Self {
        Self {
            self_attn: vec![LayerKvCache::default(); num_layers],
            cross_attn: vec![None; num_layers],
        }
    }

    pub fn num_layers(&self) -> usize {
        self.self_attn.len()
    }

    pub fn get_seq_length(&self) -> usize {
        self.self_attn.first().map(LayerKvCache::seq_len).unwrap_or(0)
    }

    pub fn update_self(
        &mut self,
        layer_idx: usize,
        new_k: Tensor,
        new_v: Tensor,
    ) -> Result<(Tensor, Tensor)> {
        self.self_attn[layer_idx].append(new_k, new_v)
    }

    pub fn get_cross(&self, layer_idx: usize) -> Option<&(Tensor, Tensor)> {
        self.cross_attn.get(layer_idx).and_then(|o| o.as_ref())
    }

    pub fn set_cross(&mut self, layer_idx: usize, k: Tensor, v: Tensor) {
        self.cross_attn[layer_idx] = Some((k, v));
    }

    pub fn clear(&mut self) {
        for layer in &mut self.self_attn {
            layer.clear();
        }
        for cross in &mut self.cross_attn {
            *cross = None;
        }
    }

    /// Compact batch dimension (dim 0) across all self-attention and cross-attention caches.
    pub fn index_select(&mut self, indices: &Tensor) -> Result<()> {
        for layer in &mut self.self_attn {
            layer.index_select(indices)?;
        }
        for cross in &mut self.cross_attn {
            if let Some((k, v)) = cross.take() {
                *cross = Some((
                    k.contiguous()?.index_select(indices, 0)?,
                    v.contiguous()?.index_select(indices, 0)?,
                ));
            }
        }
        Ok(())
    }
}
