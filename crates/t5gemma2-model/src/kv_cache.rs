use candle_core::{Result, Tensor};

const INITIAL_SELF_CAPACITY: usize = 256;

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

/// Pre-allocated merged cross + self KV buffer for one T5Gemma 2 decoder layer.
///
/// Layout along dim 2: `[0 .. enc_len)` holds cross-attention KV (written once per prompt),
/// and `[enc_len .. enc_len + self_len)` holds self-attention KV (written in-place via `slice_set`).
/// During unmasked single-token decode (when `self_len <= sliding_window` or full attention),
/// returning `narrow(2, 0, enc_len + self_len)` is **zero-copy** — eliminating both the
/// self-KV append copy and the `[self, cross]` concatenation copy on every decode step.
#[derive(Debug, Clone, Default)]
struct MergedLayerKvCache {
    k_buf: Option<Tensor>,
    v_buf: Option<Tensor>,
    enc_len: usize,
    self_len: usize,
    self_cap: usize,
}

impl MergedLayerKvCache {
    fn has_cross(&self) -> bool {
        self.k_buf.is_some()
    }

    fn init_cross(&mut self, k_cross: &Tensor, v_cross: &Tensor) -> Result<()> {
        let (b, h_kv, enc_len, d) = k_cross.dims4()?;
        let self_cap = INITIAL_SELF_CAPACITY;
        let total_cap = enc_len + self_cap;
        let k_buf = Tensor::zeros((b, h_kv, total_cap, d), k_cross.dtype(), k_cross.device())?;
        let v_buf = Tensor::zeros((b, h_kv, total_cap, d), v_cross.dtype(), v_cross.device())?;
        if enc_len > 0 {
            k_buf.slice_set(&k_cross.contiguous()?, 2, 0)?;
            v_buf.slice_set(&v_cross.contiguous()?, 2, 0)?;
        }
        self.k_buf = Some(k_buf);
        self.v_buf = Some(v_buf);
        self.enc_len = enc_len;
        self.self_len = 0;
        self.self_cap = self_cap;
        Ok(())
    }

    fn ensure_capacity(&mut self, new_len: usize) -> Result<()> {
        let required_self = self.self_len + new_len;
        if required_self > self.self_cap {
            let new_cap = (self.self_cap * 2).max(required_self + INITIAL_SELF_CAPACITY);
            let old_k = self.k_buf.as_ref().unwrap();
            let old_v = self.v_buf.as_ref().unwrap();
            let (b, h_kv, _, d) = old_k.dims4()?;
            let new_k_buf =
                Tensor::zeros((b, h_kv, self.enc_len + new_cap, d), old_k.dtype(), old_k.device())?;
            let new_v_buf =
                Tensor::zeros((b, h_kv, self.enc_len + new_cap, d), old_v.dtype(), old_v.device())?;
            let active = self.enc_len + self.self_len;
            if active > 0 {
                new_k_buf.slice_set(&old_k.narrow(2, 0, active)?.contiguous()?, 2, 0)?;
                new_v_buf.slice_set(&old_v.narrow(2, 0, active)?.contiguous()?, 2, 0)?;
            }
            self.k_buf = Some(new_k_buf);
            self.v_buf = Some(new_v_buf);
            self.self_cap = new_cap;
        }
        Ok(())
    }

    fn get_merged_after_write(
        &mut self,
        new_len: usize,
        unmasked: bool,
        sliding_window: Option<usize>,
    ) -> Result<(Tensor, Tensor)> {
        self.self_len += new_len;
        let k_buf = self.k_buf.as_ref().unwrap();
        let v_buf = self.v_buf.as_ref().unwrap();

        // Fast zero-copy path: unmasked single-token decode where all self tokens are in-window.
        // Attention is permutation-invariant over unmasked keys, so `[cross, self]` == `[self, cross]`.
        let all_self_in_window = sliding_window.map(|w| self.self_len <= w).unwrap_or(true);
        if unmasked && all_self_in_window {
            let total = self.enc_len + self.self_len;
            return Ok((k_buf.narrow(2, 0, total)?, v_buf.narrow(2, 0, total)?));
        }

        let k_cross = k_buf.narrow(2, 0, self.enc_len)?;
        let v_cross = v_buf.narrow(2, 0, self.enc_len)?;
        let (k_self, v_self) = if unmasked {
            if let Some(w) = sliding_window {
                let start = self.enc_len + self.self_len - w;
                (k_buf.narrow(2, start, w)?, v_buf.narrow(2, start, w)?)
            } else {
                (
                    k_buf.narrow(2, self.enc_len, self.self_len)?,
                    v_buf.narrow(2, self.enc_len, self.self_len)?,
                )
            }
        } else {
            // Masked path expects `[self, cross]` order matching `build_decoder_merged_masks`.
            (
                k_buf.narrow(2, self.enc_len, self.self_len)?,
                v_buf.narrow(2, self.enc_len, self.self_len)?,
            )
        };
        Ok((
            Tensor::cat(&[&k_self, &k_cross], 2)?,
            Tensor::cat(&[&v_self, &v_cross], 2)?,
        ))
    }

    fn append_self_and_get_merged(
        &mut self,
        new_k: &Tensor,
        new_v: &Tensor,
        unmasked: bool,
        sliding_window: Option<usize>,
    ) -> Result<(Tensor, Tensor)> {
        let new_len = new_k.dim(2)?;
        self.ensure_capacity(new_len)?;

        let k_buf = self.k_buf.as_ref().unwrap();
        let v_buf = self.v_buf.as_ref().unwrap();
        let write_off = self.enc_len + self.self_len;
        k_buf.slice_set(&new_k.contiguous()?, 2, write_off)?;
        v_buf.slice_set(&new_v.contiguous()?, 2, write_off)?;
        self.get_merged_after_write(new_len, unmasked, sliding_window)
    }

    fn clear(&mut self) {
        self.k_buf = None;
        self.v_buf = None;
        self.enc_len = 0;
        self.self_len = 0;
        self.self_cap = 0;
    }

    fn index_select(&mut self, indices: &Tensor) -> Result<()> {
        if let (Some(k), Some(v)) = (self.k_buf.take(), self.v_buf.take()) {
            self.k_buf = Some(k.contiguous()?.index_select(indices, 0)?);
            self.v_buf = Some(v.contiguous()?.index_select(indices, 0)?);
        }
        Ok(())
    }
}

/// Encoder-decoder cache matching `transformers.EncoderDecoderCache` for T5Gemma 2:
/// - Pre-allocates a merged `[cross | self]` KV buffer per layer for zero-copy unmasked decode.
/// - Cross KV is computed once from `encoder_hidden_states` and reused for all decode steps.
#[derive(Debug, Clone)]
pub struct EncoderDecoderCache {
    layers: Vec<MergedLayerKvCache>,
}

impl EncoderDecoderCache {
    pub fn new(num_layers: usize) -> Self {
        Self {
            layers: vec![MergedLayerKvCache::default(); num_layers],
        }
    }

    pub fn num_layers(&self) -> usize {
        self.layers.len()
    }

    pub fn get_seq_length(&self) -> usize {
        self.layers.first().map(|l| l.self_len).unwrap_or(0)
    }

    pub fn has_cross(&self, layer_idx: usize) -> bool {
        self.layers
            .get(layer_idx)
            .map(MergedLayerKvCache::has_cross)
            .unwrap_or(false)
    }

    pub fn set_cross(&mut self, layer_idx: usize, k: &Tensor, v: &Tensor) -> Result<()> {
        self.layers[layer_idx].init_cross(k, v)
    }

    pub fn update_self_and_get_merged(
        &mut self,
        layer_idx: usize,
        new_k: &Tensor,
        new_v: &Tensor,
        unmasked: bool,
        sliding_window: Option<usize>,
    ) -> Result<(Tensor, Tensor)> {
        self.layers[layer_idx].append_self_and_get_merged(new_k, new_v, unmasked, sliding_window)
    }

    /// Prepare buffer capacity for `new_len` self tokens and return `(k_buf, v_buf, write_offset)`
    /// for fused kernels that write K and V directly into the cache buffer.
    pub fn prepare_direct_write(
        &mut self,
        layer_idx: usize,
        new_len: usize,
    ) -> Result<(&Tensor, &Tensor, usize)> {
        let layer = &mut self.layers[layer_idx];
        layer.ensure_capacity(new_len)?;
        let write_off = layer.enc_len + layer.self_len;
        Ok((
            layer.k_buf.as_ref().unwrap(),
            layer.v_buf.as_ref().unwrap(),
            write_off,
        ))
    }

    /// Advance `self_len` by `new_len` after a direct KV write and return `(k_merged, v_merged)`.
    pub fn finish_direct_write(
        &mut self,
        layer_idx: usize,
        new_len: usize,
        unmasked: bool,
        sliding_window: Option<usize>,
    ) -> Result<(Tensor, Tensor)> {
        self.layers[layer_idx].get_merged_after_write(new_len, unmasked, sliding_window)
    }

    pub fn clear(&mut self) {
        for layer in &mut self.layers {
            layer.clear();
        }
    }

    /// Compact batch dimension (dim 0) across all layers.
    pub fn index_select(&mut self, indices: &Tensor) -> Result<()> {
        for layer in &mut self.layers {
            layer.index_select(indices)?;
        }
        Ok(())
    }
}
