# T5Gemma 2 1B-1B SymPy — DPO Model Cards

Hugging Face-ready model cards for the Data v5 DPO A/B checkpoints built on [`convoicon/t5_gemma2_1b_1b_sympy`](https://huggingface.co/convoicon/t5_gemma2_1b_1b_sympy) (`870d6128`).

| Model | Hub Repo | Objective | `benchmark_v3` (`n=592` / `490` mech) | Status | Card |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Variant S (Sum-LogP)** | `convoicon/t5_gemma2_1b_1b_sympy_dpo_v5_sum` (`686487cd`) | `LENGTH_NORMALIZE=False`, `β=0.1` | **282/592 (`57.6%`)** · `q8_0_cal` **281/592** | **Winner** (+7 vs SFT) | [README](t5_gemma2_1b_1b_sympy_dpo_v5_sum/README.md) |
| **Variant M (Mean-LogP)** | `convoicon/t5_gemma2_1b_1b_sympy_dpo_v5_norm` (`4307c957`) | `LENGTH_NORMALIZE=True`, `β=13.0` | `273/592` (`55.7%`) · `q8_0_cal` **279/592** | A/B ablation | [README](t5_gemma2_1b_1b_sympy_dpo_v5_norm/README.md) |
| **1B SFT Base** | `convoicon/t5_gemma2_1b_1b_sympy` (`870d6128`) | Seq2Seq SFT (Train v4) | `275/592` (`56.1%`) | Base checkpoint | — |

```bash
# Upload card to HF Hub
huggingface-cli upload convoicon/t5_gemma2_1b_1b_sympy_dpo_v5_sum \
  model_cards/t5_gemma2_1b_1b_sympy_dpo_v5_sum/README.md README.md
```
