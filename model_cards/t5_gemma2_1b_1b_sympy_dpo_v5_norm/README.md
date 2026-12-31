---
language:
- en
- vi
license: gemma
library_name: transformers
pipeline_tag: text-generation
base_model: convoicon/t5_gemma2_1b_1b_sympy
base_model_relation: finetune
tags:
- t5gemma2
- dpo
- length-normalized-dpo
- sympy
- math
- bilingual
- candle
- rust
---

# T5Gemma 2 1B-1B SymPy — DPO v5 (Variant M: Token-Mean LogP)

Bilingual (**EN/VI**) encoder-decoder math-to-SymPy model post-trained with **length-normalized offline Seq2Seq DPO + RPO/NLL** (`LENGTH_NORMALIZE=True`, `β=13.0`, `λ_NLL=0.1`, LoRA `r=16/α=32` merged) on [`convoicon/t5_gemma2_1b_1b_sympy`](https://huggingface.co/convoicon/t5_gemma2_1b_1b_sympy) using **Data v5** (858 verified pairs).

To match sum-logp preference pressure under token-mean log-probabilities (`avg_target_tokens = 126.28`), β is auto-rescaled:

$$\beta_{\text{norm}} = \operatorname{clamp}(\operatorname{round}(0.1 \times 126.28),\, 4,\, 20) = 13.0$$

- **A/B Note (`4307c957`):** Reaches **279/592 (`56.9%` mech)** in `q8_0_cal` / `bf16_lmq8` (+4 vs `1b_sft`) and `273/592` in `bf16_fused`, trailing Variant S ([`dpo_v5_sum`](https://huggingface.co/convoicon/t5_gemma2_1b_1b_sympy_dpo_v5_sum), `282/592`). Prefer Variant S for production; use Variant M for length-normalized DPO ablations.
- **Code & Notebooks:** [github.com/eleluong/t5_gemma2_sympy](https://github.com/eleluong/t5_gemma2_sympy)

## Benchmarks (`benchmark_v3.jsonl`, CUDA `bs=64`, `n=592` / `490` mechanical)

| Config | Pass@1 (`n=592`) | Mech (`n=490`) | Syntax / Exec | GPU Weights | TTFT | Decode |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `bf16_fused` | 273 (`46.1%`) | `55.7%` | `99.0%` / `83.5%` | 3.24 GB | **386 ms** | 818.5 tok/s |
| **`bf16_lmq8`** | **279 (`47.1%`)** | **56.9%** | `99.2%` / **84.5%** | 2.97 GB | 403 ms | 816.0 tok/s |
| **`q8_0_cal` (AWQ)** | **279 (`47.1%`)** | **56.9%** | `99.4%` / `84.1%` | **1.74 GB** | 834 ms | 625.8 tok/s |
| `mixed` (`Q4K`+`Q8_0`) | 275 (`46.5%`) | `56.1%` | **99.6%** / `81.8%` | **1.28 GB** | 873 ms | 655.7 tok/s |

## Git & Quickstart Walkthrough

```bash
# 1. Clone repo & download weights (Git LFS or huggingface-cli)
git clone https://github.com/eleluong/t5_gemma2_sympy.git && cd t5_gemma2_sympy
git lfs install && git clone https://huggingface.co/convoicon/t5_gemma2_1b_1b_sympy_dpo_v5_norm \
  checkpoints/t5_gemma2_1b_1b_sympy_dpo_v5_norm

# 2. Build Rust engine (use `--features cuda` on NVIDIA GPUs) & start HTTP server
cargo build --release -p t5gemma2-bench --features metal
./target/release/t5gemma2-serve --model-dir checkpoints/t5_gemma2_1b_1b_sympy_dpo_v5_norm --device metal --dtype mixed
```

### Inference in Rust (`t5gemma2-model`)

```rust
use std::path::Path;
use t5gemma2_model::{generate, parse_compute_type, select_device, GenerationConfig, LoadOptions, T5Gemma2ForConditionalGeneration};
use tokenizers::Tokenizer;

fn main() -> anyhow::Result<()> {
    let dir = Path::new("checkpoints/t5_gemma2_1b_1b_sympy_dpo_v5_norm");
    let device = select_device("auto")?;
    let tok = Tokenizer::from_file(dir.join("tokenizer.json")).map_err(|e| anyhow::anyhow!("{e}"))?;
    let model = T5Gemma2ForConditionalGeneration::from_dir_with_options(
        dir, &device, LoadOptions { compute_type: parse_compute_type("mixed")?, load_vision: false, lm_head_q8: false, calibration: None },
    )?;
    let enc = tok.encode("[task: sympy_solve | lang: en]\nFind the coefficient of x^2 in (2x + 3)^4.", true)
        .map_err(|e| anyhow::anyhow!("{e}"))?;
    let out = generate(&model, enc.get_ids(), None, &GenerationConfig { max_new_tokens: 384, temperature: 0.0, ..Default::default() })?;
    println!("{}", tok.decode(&out.token_ids, true).map_err(|e| anyhow::anyhow!("{e}"))?);
    Ok(())
}
```

### Inference in Python (`transformers`)

```python
import torch
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

id = "convoicon/t5_gemma2_1b_1b_sympy_dpo_v5_norm"
tok = AutoTokenizer.from_pretrained(id)
model = AutoModelForSeq2SeqLM.from_pretrained(id, torch_dtype=torch.bfloat16, device_map="auto").eval()
x = tok("[task: sympy_solve | lang: en]\nFind the coefficient of x^2 in (2x + 3)^4.", return_tensors="pt").to(model.device)
print(tok.decode(model.generate(**x, max_new_tokens=384, do_sample=False)[0], skip_special_tokens=True))
```

### Reproduce Training

```bash
python scripts/train_t5gemma2_dpo.py --model convoicon/t5_gemma2_1b_1b_sympy --train-file data/dpo_v5_1b/dpo_1b_train.jsonl --mode lora --length-normalize --beta 13.0 --nll-weight 0.1 --lr 1e-5 --epochs 1 --grad-checkpointing
```

> **Safety & License:** Always execute generated SymPy code in a timeout-isolated sandbox (`scripts/sympy_verifier.py`). Weights are subject to the [Gemma Terms of Use](https://ai.google.dev/gemma/terms).
