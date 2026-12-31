# T5Gemma 2 SymPy — Rust/Candle Serving & Verifiable DPO

Fast, text-only **Rust/Candle** inference engine (custom Metal & CUDA fused kernels, zero-copy KV cache, AWQ calibration, mixed precision) and **SFT → Distillation → Verifiable DPO** pipeline for bilingual (**EN/VI**) **T5Gemma 2** (`270M` & `1B`) math-to-SymPy models.

## Models & Results (`benchmark_v3.jsonl`, `n=592` / `490` mechanical)

| Model | Hub Repo | Pass@1 (`n=592`) | Mech (`n=490`) | Decode / Weights | Card |
| :--- | :--- | ---: | ---: | :--- | :--- |
| **1B DPO v5 (Sum — Winner)** | [`convoicon/t5_gemma2_1b_1b_sympy_dpo_v5_sum`](https://huggingface.co/convoicon/t5_gemma2_1b_1b_sympy_dpo_v5_sum) | **282 (`47.6%`)** | **57.6%** | CUDA `bf16` **867.9 tok/s** (`3.24 GB`) · Metal `mixed` **77.1 tok/s** (`1.28 GB`) | [Card](model_cards/t5_gemma2_1b_1b_sympy_dpo_v5_sum/README.md) |
| **1B DPO v5 (Norm)** | [`convoicon/t5_gemma2_1b_1b_sympy_dpo_v5_norm`](https://huggingface.co/convoicon/t5_gemma2_1b_1b_sympy_dpo_v5_norm) | 279 (`q8_0_cal`) | `56.9%` | `q8_0_cal` `1.74 GB` · `bf16_fused` `273/592` | [Card](model_cards/t5_gemma2_1b_1b_sympy_dpo_v5_norm/README.md) |
| **1B SFT (Base)** | [`convoicon/t5_gemma2_1b_1b_sympy`](https://huggingface.co/convoicon/t5_gemma2_1b_1b_sympy) | 275 (`46.5%`) | `56.1%` | `94.2%` Sanity-120 | [Index](model_cards/README.md) |
| **270M Distill (Edge)** | [`convoicon/t5_gemma2_270m_270m_sympy`](https://huggingface.co/convoicon/t5_gemma2_270m_270m_sympy) | 227 (`38.3%`) | `46.3%` | Metal `bf16` **125 tok/s** · `mixed` **183 tok/s** (`327 MB`) · `q4k` **197 tok/s** | — |

*Precision tip: use `--dtype bf16` for CUDA `bs > 8`, and `--dtype q8_0 --calibrate` (`281/592`, `1.74 GB`) or `--dtype mixed` (`1.28 GB`, `2.07×` on Metal) for `bs=1` / low VRAM.*

## Layout

- `crates/t5gemma2-model` — Candle engine (`metal_fused.rs`, `cuda_fused.rs`, `kv_cache.rs`, `quant.rs`, `calibrate.rs`)
- `crates/t5gemma2-bench` — `t5gemma2-bench` (batched eval/rollouts) & `t5gemma2-serve` (HTTP API + web UI)
- `scripts/` — `train_t5gemma2.py`, `train_t5gemma2_dpo.py`, `sympy_verifier.py`, `eval_multitask.py`, `generate_dpo_seed_prompts.py`
- `notebooks/` — Cloud DPO (`sum`/`norm`), rollout mining, single/multi-model eval, and distillation notebooks
- `model_cards/` — Hugging Face model cards for DPO models

## Quickstart

```bash
# 1. Clone, install Python env, and build Rust binaries (`--features cuda` on NVIDIA)
git clone https://github.com/eleluong/t5_gemma2_sympy.git && cd t5_gemma2_sympy
uv sync && source .venv/bin/activate
cargo build --release -p t5gemma2-bench --features metal

# 2. Download winning 1B DPO checkpoint (Git LFS or huggingface-cli)
git lfs install && git clone https://huggingface.co/convoicon/t5_gemma2_1b_1b_sympy_dpo_v5_sum \
  checkpoints/t5_gemma2_1b_1b_sympy_dpo_v5_sum

# 3. Serve HTTP + web UI (or benchmark)
./target/release/t5gemma2-serve --model-dir checkpoints/t5_gemma2_1b_1b_sympy_dpo_v5_sum --device metal --dtype mixed
./target/release/t5gemma2-bench --model-dir checkpoints/t5_gemma2_1b_1b_sympy_dpo_v5_sum --tasks data/sympy_tasks.jsonl --device metal --dtype mixed --calibrate
python scripts/eval_multitask.py --tasks data/sympy_tasks.jsonl --preds results/sympy_preds.jsonl --out results/eval.json
```

### Direct Rust Inference (`t5gemma2-model`)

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

## Tests & Kill Switches

```bash
cargo test -p t5gemma2-model --features metal        # 25 Rust unit & GPU kernel parity tests
python -m unittest scripts/test_sympy_verifier.py    # SymPy anti-shortcut verifier tests
T5GEMMA2_DISABLE_METAL_FUSED=1 ./target/release/t5gemma2-bench ...  # or T5GEMMA2_DISABLE_CUDA_FUSED=1
```

**License:** Apache-2.0 (code) · [Gemma Terms of Use](https://ai.google.dev/gemma/terms) (T5Gemma 2 weights).
