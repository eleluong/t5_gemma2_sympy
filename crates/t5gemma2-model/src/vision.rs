use candle_core::{DType, Module, Result, Tensor};
use candle_nn::{
    conv2d, embedding, layer_norm, linear, Conv2d, Conv2dConfig, Embedding, LayerNorm, Linear,
    VarBuilder,
};

use crate::config::{SiglipVisionConfig, T5Gemma2EncoderConfig};
use crate::hooks::{trace_tensor_op, ModelHook, OpKind};
use crate::layers::{attention_forward, HiddenAct, T5Gemma2RmsNorm};

#[derive(Debug, Clone)]
pub struct SiglipVisionEmbeddings {
    patch_embedding: Conv2d,
    position_embedding: Embedding,
    position_ids: Tensor,
}

impl SiglipVisionEmbeddings {
    pub fn load(config: &SiglipVisionConfig, vb: VarBuilder) -> Result<Self> {
        let conv_cfg = Conv2dConfig {
            stride: config.patch_size,
            ..Default::default()
        };
        let patch_embedding = conv2d(
            config.num_channels,
            config.hidden_size,
            config.patch_size,
            conv_cfg,
            vb.pp("patch_embedding"),
        )?;
        let num_patches = config.num_patches();
        let position_embedding =
            embedding(num_patches, config.hidden_size, vb.pp("position_embedding"))?;
        let position_ids = Tensor::arange(0u32, num_patches as u32, vb.device())?.unsqueeze(0)?;
        Ok(Self {
            patch_embedding,
            position_embedding,
            position_ids,
        })
    }

    pub fn forward(&self, pixel_values: &Tensor) -> Result<Tensor> {
        let target_dtype = self.patch_embedding.weight().dtype();
        let x = if pixel_values.dtype() != target_dtype {
            pixel_values.to_dtype(target_dtype)?
        } else {
            pixel_values.clone()
        };
        // [B, C, H, W] -> [B, D, G, G] -> [B, D, G*G] -> [B, G*G, D]
        let patches = self.patch_embedding.forward(&x)?.flatten_from(2)?.transpose(1, 2)?;
        let pos_emb = self.position_embedding.forward(&self.position_ids)?;
        patches.broadcast_add(&pos_emb)
    }
}

#[derive(Debug, Clone)]
pub struct SiglipAttention {
    q_proj: Linear,
    k_proj: Linear,
    v_proj: Linear,
    out_proj: Linear,
    num_heads: usize,
    head_dim: usize,
    scale: f64,
}

impl SiglipAttention {
    pub fn load(config: &SiglipVisionConfig, vb: VarBuilder) -> Result<Self> {
        let embed_dim = config.hidden_size;
        let num_heads = config.num_attention_heads;
        let head_dim = embed_dim / num_heads;
        let q_proj = linear(embed_dim, embed_dim, vb.pp("q_proj"))?;
        let k_proj = linear(embed_dim, embed_dim, vb.pp("k_proj"))?;
        let v_proj = linear(embed_dim, embed_dim, vb.pp("v_proj"))?;
        let out_proj = linear(embed_dim, embed_dim, vb.pp("out_proj"))?;
        Ok(Self {
            q_proj,
            k_proj,
            v_proj,
            out_proj,
            num_heads,
            head_dim,
            scale: (head_dim as f64).powf(-0.5),
        })
    }

    pub fn forward(&self, xs: &Tensor) -> Result<Tensor> {
        let (b, l, _) = xs.dims3()?;
        let q = self
            .q_proj
            .forward(xs)?
            .reshape((b, l, self.num_heads, self.head_dim))?
            .transpose(1, 2)?
            .contiguous()?;
        let k = self
            .k_proj
            .forward(xs)?
            .reshape((b, l, self.num_heads, self.head_dim))?
            .transpose(1, 2)?
            .contiguous()?;
        let v = self
            .v_proj
            .forward(xs)?
            .reshape((b, l, self.num_heads, self.head_dim))?
            .transpose(1, 2)?
            .contiguous()?;
        let attn = attention_forward(&q, &k, &v, None, self.scale, None, 1)?;
        let out = attn
            .transpose(1, 2)?
            .contiguous()?
            .reshape((b, l, self.num_heads * self.head_dim))?;
        self.out_proj.forward(&out)
    }
}

#[derive(Debug, Clone)]
pub struct SiglipMlp {
    fc1: Linear,
    fc2: Linear,
    act: HiddenAct,
}

impl SiglipMlp {
    pub fn load(config: &SiglipVisionConfig, vb: VarBuilder) -> Result<Self> {
        let fc1 = linear(config.hidden_size, config.intermediate_size, vb.pp("fc1"))?;
        let fc2 = linear(config.intermediate_size, config.hidden_size, vb.pp("fc2"))?;
        Ok(Self {
            fc1,
            fc2,
            act: HiddenAct::parse(&config.hidden_act),
        })
    }
}

impl Module for SiglipMlp {
    fn forward(&self, xs: &Tensor) -> Result<Tensor> {
        self.fc2.forward(&self.act.apply(&self.fc1.forward(xs)?)?)
    }
}

#[derive(Debug, Clone)]
pub struct SiglipEncoderLayer {
    layer_norm1: LayerNorm,
    self_attn: SiglipAttention,
    layer_norm2: LayerNorm,
    mlp: SiglipMlp,
}

impl SiglipEncoderLayer {
    pub fn load(config: &SiglipVisionConfig, vb: VarBuilder) -> Result<Self> {
        let layer_norm1 = layer_norm(config.hidden_size, config.layer_norm_eps, vb.pp("layer_norm1"))?;
        let self_attn = SiglipAttention::load(config, vb.pp("self_attn"))?;
        let layer_norm2 = layer_norm(config.hidden_size, config.layer_norm_eps, vb.pp("layer_norm2"))?;
        let mlp = SiglipMlp::load(config, vb.pp("mlp"))?;
        Ok(Self {
            layer_norm1,
            self_attn,
            layer_norm2,
            mlp,
        })
    }

    pub fn forward(&self, xs: &Tensor) -> Result<Tensor> {
        let h = self.self_attn.forward(&self.layer_norm1.forward(xs)?)?;
        let xs = (xs + h)?;
        let h = self.mlp.forward(&self.layer_norm2.forward(&xs)?)?;
        xs + h
    }
}

/// SigLIP vision tower (matches HF `SiglipVisionModel` without pooling head).
#[derive(Debug, Clone)]
pub struct SiglipVisionModel {
    embeddings: SiglipVisionEmbeddings,
    layers: Vec<SiglipEncoderLayer>,
    post_layernorm: LayerNorm,
}

impl SiglipVisionModel {
    pub fn load(config: &SiglipVisionConfig, vb: VarBuilder) -> Result<Self> {
        // HF nests SiglipVisionTransformer under `vision_model.*` inside `SiglipVisionModel`.
        let root = if vb.contains_tensor("vision_model.embeddings.position_embedding.weight") {
            vb.pp("vision_model")
        } else {
            vb
        };
        let embeddings = SiglipVisionEmbeddings::load(config, root.pp("embeddings"))?;
        let mut layers = Vec::with_capacity(config.num_hidden_layers);
        for i in 0..config.num_hidden_layers {
            layers.push(SiglipEncoderLayer::load(
                config,
                root.pp(format!("encoder.layers.{i}")),
            )?);
        }
        let post_layernorm = layer_norm(
            config.hidden_size,
            config.layer_norm_eps,
            root.pp("post_layernorm"),
        )?;
        Ok(Self {
            embeddings,
            layers,
            post_layernorm,
        })
    }

    pub fn forward_with_hook<H: ModelHook>(
        &self,
        pixel_values: &Tensor,
        hook: &mut H,
    ) -> Result<Tensor> {
        let mut h = trace_tensor_op(
            hook,
            "vision",
            None,
            None,
            OpKind::VisionPatchEmbed,
            || self.embeddings.forward(pixel_values),
        )?;
        for (idx, layer) in self.layers.iter().enumerate() {
            h = trace_tensor_op(
                hook,
                "vision",
                Some(idx),
                None,
                OpKind::VisionLayer,
                || layer.forward(&h),
            )?;
        }
        trace_tensor_op(
            hook,
            "vision",
            None,
            None,
            OpKind::VisionPostNorm,
            || self.post_layernorm.forward(&h),
        )
    }

    pub fn forward(&self, pixel_values: &Tensor) -> Result<Tensor> {
        let mut hook = crate::hooks::NoopHook;
        self.forward_with_hook(pixel_values, &mut hook)
    }
}

/// Projects pooled SigLIP patch embeddings into the T5Gemma 2 text hidden space.
///
/// Mirrors `T5Gemma2MultiModalProjector` in HF `modeling_t5gemma2.py`.
#[derive(Debug, Clone)]
pub struct T5Gemma2MultiModalProjector {
    mm_input_projection_weight: Tensor, // [vision_hidden, text_hidden]
    mm_soft_emb_norm: T5Gemma2RmsNorm,
    patches_per_image: usize,
    kernel_size: usize,
}

impl T5Gemma2MultiModalProjector {
    pub fn load(config: &T5Gemma2EncoderConfig, vb: VarBuilder) -> Result<Self> {
        let vc = config
            .vision_config
            .as_ref()
            .ok_or_else(|| candle_core::Error::Msg("vision_config required for projector".into()))?;
        let mm_input_projection_weight = vb.get(
            (vc.hidden_size, config.text_config.hidden_size),
            "mm_input_projection_weight",
        )?;
        let mm_soft_emb_norm = T5Gemma2RmsNorm::load(
            vc.hidden_size,
            vc.layer_norm_eps,
            vb.device(),
            vb.pp("mm_soft_emb_norm"),
        )?;
        let patches_per_image = vc.patches_per_side();
        let tokens_per_side = (config.mm_tokens_per_image as f64).sqrt().round() as usize;
        if tokens_per_side == 0 || patches_per_image % tokens_per_side != 0 {
            candle_core::bail!(
                "patches_per_image ({patches_per_image}) must be divisible by tokens_per_side ({tokens_per_side})"
            );
        }
        let kernel_size = patches_per_image / tokens_per_side;
        Ok(Self {
            mm_input_projection_weight,
            mm_soft_emb_norm,
            patches_per_image,
            kernel_size,
        })
    }

    pub fn forward(&self, vision_outputs: &Tensor) -> Result<Tensor> {
        let (b, _, hidden) = vision_outputs.dims3()?;
        let orig_dtype = vision_outputs.dtype();
        let p = self.patches_per_image;
        // [B, P*P, D] -> [B, D, P, P]
        let reshaped = vision_outputs
            .transpose(1, 2)?
            .reshape((b, hidden, p, p))?
            .contiguous()?;
        // AvgPool2d(kernel_size, stride=kernel_size)
        let pooled = reshaped.avg_pool2d(self.kernel_size)?;
        // [B, D, T, T] -> [B, T*T, D]
        let pooled = pooled.flatten_from(2)?.transpose(1, 2)?.contiguous()?;
        let normed = self.mm_soft_emb_norm.forward(&pooled)?;
        let proj = if normed.dtype() != self.mm_input_projection_weight.dtype() {
            normed
                .to_dtype(self.mm_input_projection_weight.dtype())?
                .broadcast_matmul(&self.mm_input_projection_weight)?
        } else {
            normed.broadcast_matmul(&self.mm_input_projection_weight)?
        };
        if proj.dtype() != orig_dtype {
            proj.to_dtype(orig_dtype)
        } else {
            Ok(proj)
        }
    }

    pub fn output_dtype(&self) -> DType {
        self.mm_input_projection_weight.dtype()
    }
}
