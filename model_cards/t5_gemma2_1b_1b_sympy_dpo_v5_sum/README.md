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
- sympy
- math
- bilingual
- candle
- rust
---

# T5Gemma 2 1B-1B SymPy — DPO v5 (Variant S: Sum-LogP)

Bilingual (**EN/VI**) encoder-decoder math-to-SymPy model post-trained with **offline Seq2Seq DPO + RPO/NLL** (`LENGTH_NORMALIZE=False`, `β=0.1`, `λ_NLL=0.1`, LoRA `r=16/α=32` merged) on [`convoicon/t5_gemma2_1b_1b_sympy`](https://huggingface.co/convoicon/t5_gemma2_1b_1b_sympy) using **Data v5** (858 verified preference pairs: 89.5% on-policy, 50.9% VI / 49.1% EN, 0 prompt overlap).

**DPO v5 A/B Winner (`686487cd`):** beats the `1b_sft` base (`275/592`) by **+7 problems** and Variant M (`4307c957`, `273/592`) by **+9 problems** in `bf16_fused` on `benchmark_v3.jsonl`.

- **Architecture:** `T5Gemma2ForConditionalGeneration` (26L+26L, `bf16` safetensors, text-only `--no-vision` serving)
- **Tasks (8 mechanical SymPy):** `sympy_solve`, `sympy_latex_to_sympy`, `sympy_translate`, `sympy_word_problem`, `sympy_fix`, `sympy_prove_identity`, `sympy_verify_solution`, `sympy_verify_step`
- **Training (`26` steps):** `val_reward_acc` `45.2% → 71.4%`, `val_dpo_loss` `0.6931 → 0.6698`, `val_sft_loss` `0.1025 → 0.1050`
- **Code & Notebooks:** [github.com/eleluong/t5_gemma2_sympy](https://github.com/eleluong/t5_gemma2_sympy)

## Benchmarks (`benchmark_v3.jsonl`, `n=592` / `490` mechanical)

| Config (CUDA `bs=64`) | Pass@1 (`n=592`) | Mech (`n=490`) | Syntax / Exec | GPU Weights | TTFT | Decode |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `1b_sft` (`870d6128`, base) | 275 (`46.5%`) | `56.1%` | `99.0%` / `84.3%` | 3.24 GB | — | — |
| **`bf16_fused` (this model)** | **282 (`47.6%`)** | **57.6%** | `99.4%` / `84.5%` | 3.24 GB | **388 ms** | **867.9 tok/s** |
| **`q8_0_cal` (AWQ)** | **281 (`47.5%`)** | **57.3%** | `99.0%` / `85.1%` | **1.74 GB** | 834 ms | 616.9 tok/s |
| `mixed` (`Q4K`+`Q8_0`) | 274 (`46.3%`) | `55.9%` | **99.8%** / `82.0%` | **1.28 GB** | 874 ms | 647.8 tok/s |

*Apple Metal (`bs=1`): `37.2 tok/s` (`BF16`), `57.8 tok/s` (`Q8_0`), **`77.1 tok/s`** (`Mixed`, `1.96 GB` live VRAM). Use `bf16` for CUDA `bs > 8`, and `q8_0 --calibrate` or `mixed` for Metal `bs=1` / low VRAM.*

## Git & Quickstart Walkthrough

```bash
# 1. Clone repo & download weights (Git LFS or huggingface-cli)
git clone https://github.com/eleluong/t5_gemma2_sympy.git && cd t5_gemma2_sympy
git lfs install && git clone https://huggingface.co/convoicon/t5_gemma2_1b_1b_sympy_dpo_v5_sum \
  checkpoints/t5_gemma2_1b_1b_sympy_dpo_v5_sum

# 2. Build Rust engine (use `--features cuda` on NVIDIA GPUs) & start HTTP server
cargo build --release -p t5gemma2-bench --features metal
./target/release/t5gemma2-serve --model-dir checkpoints/t5_gemma2_1b_1b_sympy_dpo_v5_sum --device metal --dtype mixed
```

### Inference in Rust (`t5gemma2-model`)

```rust
use std::path::Path;
use t5gemma2_model::{generate, parse_compute_type, select_device, GenerationConfig, LoadOptions, T5Gemma2ForConditionalGeneration};
use tokenizers::Tokenizer;

fn main() -> anyhow::Result<()> {
    let dir = Path::new("checkpoints/t5_gemma2_1b_1b_sympy_dpo_v5_sum");
    let device = select_device("auto")?;
    let tok = Tokenizer::from_file(dir.join("tokenizer.json")).map_err(|e| anyhow::anyhow!("{e}"))?;
    let model = T5Gemma2ForConditionalGeneration::from_dir_with_options(
        dir, &device, LoadOptions { compute_type: parse_compute_type("mixed")?, load_vision: false, lm_head_q8: false, calibration: None },
    )?;
    let enc = tok.encode("[task: sympy_solve | lang: en]\nFind the integral of x**2 * exp(x) from 0 to 1.", true)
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

id = "convoicon/t5_gemma2_1b_1b_sympy_dpo_v5_sum"
tok = AutoTokenizer.from_pretrained(id)
model = AutoModelForSeq2SeqLM.from_pretrained(id, torch_dtype=torch.bfloat16, device_map="auto").eval()
x = tok("[task: sympy_solve | lang: en]\nFind the integral of x**2 * exp(x) from 0 to 1.", return_tensors="pt").to(model.device)
print(tok.decode(model.generate(**x, max_new_tokens=384, do_sample=False)[0], skip_special_tokens=True))
```

### Evaluate & Reproduce

```bash
./target/release/t5gemma2-bench --model-dir checkpoints/t5_gemma2_1b_1b_sympy_dpo_v5_sum --tasks data/benchmark_v3.jsonl --device metal --dtype mixed --calibrate
python scripts/eval_multitask.py --tasks data/benchmark_v3.jsonl --preds results/sympy_preds.jsonl --out results/eval.json
python scripts/train_t5gemma2_dpo.py --model convoicon/t5_gemma2_1b_1b_sympy --train-file data/dpo_v5_1b/dpo_1b_train.jsonl --mode lora --beta 0.1 --nll-weight 0.1 --lr 1e-5 --epochs 1 --grad-checkpointing
```

> **Safety & License:** Always execute generated SymPy code in a timeout-isolated sandbox (`scripts/sympy_verifier.py`). Weights are subject to the [Gemma Terms of Use](https://ai.google.dev/gemma/terms).
