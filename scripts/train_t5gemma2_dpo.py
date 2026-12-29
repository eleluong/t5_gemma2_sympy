#!/usr/bin/env python3
"""Offline Seq2Seq DPO (+ NLL/RPO anchor) trainer for T5Gemma 2 (270M / 1B).

Features:
- Purpose-built for `AutoModelForSeq2SeqLM` (T5Gemma 2) — avoids decoder-only TRL quirks.
- Freezes the SigLIP vision tower & multimodal projector (matches text-only Rust serving).
- Precomputes reference log-probs (`ref_chosen_logp`, `ref_rejected_logp`) once before
  training so ZERO extra reference model stays in VRAM (works for both LoRA and full FT).
- Uses fused `F.cross_entropy(..., reduction="none")` to avoid materializing extra
  `[B, T, 262144]` log-softmax tensors on the 262k vocab.
- Optimizes `L_DPO(beta) + nll_weight * L_NLL(chosen)` (RPO-style anchor) to prevent
  likelihood displacement and preserve SymPy syntax hygiene.
- Logs `dpo_loss`, `sft_loss`, `reward_acc`, `reward_margin`, `chosen_reward`, `rejected_reward`.
- Auto-merges LoRA adapters into a clean Rust-ready Hugging Face safetensors checkpoint.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import time
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from transformers import (
    AutoModelForSeq2SeqLM,
    AutoTokenizer,
    get_cosine_schedule_with_warmup,
)


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def select_device(pref: str) -> torch.device:
    if pref != "auto":
        return torch.device(pref)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def select_dtype(pref: str, device: torch.device) -> torch.dtype:
    if pref == "fp32":
        return torch.float32
    if pref == "bf16":
        return torch.bfloat16
    if pref == "fp16":
        return torch.float16
    if device.type == "cuda":
        return torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    if device.type == "mps":
        return torch.bfloat16
    return torch.float32


def freeze_vision_modules(model: Any) -> int:
    frozen = 0
    for name, param in model.named_parameters():
        if "vision_tower" in name or "multi_modal_projector" in name or "vision_model" in name:
            param.requires_grad = False
            frozen += param.numel()
    return frozen


def offload_vision_to_cpu(model: Any) -> int:
    """Move unused SigLIP vision modules off GPU to CPU (0 MB GPU VRAM for text-only)."""
    moved = 0
    for name, mod in model.named_modules():
        if name.split(".")[-1] in ("vision_tower", "multi_modal_projector", "vision_model"):
            mod.to("cpu")
            moved += sum(p.numel() for p in mod.parameters())
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return moved


def find_lora_targets(model: Any) -> list[str]:
    candidates = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
    present: set[str] = set()
    for name, module in model.named_modules():
        if "vision_tower" in name or "multi_modal_projector" in name or "vision_model" in name:
            continue
        if isinstance(module, torch.nn.Linear):
            leaf = name.split(".")[-1]
            if leaf in candidates:
                present.add(leaf)
    return sorted(present) if present else candidates


def count_params(model: Any) -> tuple[int, int]:
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return trainable, total


class Seq2SeqDPODataset(Dataset):
    def __init__(
        self,
        rows: list[dict[str, Any]],
        tokenizer: Any,
        max_input_len: int = 768,
        max_target_len: int = 512,
    ) -> None:
        self.samples: list[dict[str, Any]] = []
        eos_id = tokenizer.eos_token_id
        for row in rows:
            prompt = row["prompt"]
            chosen = row["chosen"]
            rejected = row["rejected"]
            enc = tokenizer(
                prompt,
                truncation=True,
                max_length=max_input_len,
                add_special_tokens=True,
            )
            ch = tokenizer(
                chosen,
                truncation=True,
                max_length=max_target_len - 1,
                add_special_tokens=False,
            )
            rj = tokenizer(
                rejected,
                truncation=True,
                max_length=max_target_len - 1,
                add_special_tokens=False,
            )
            ch_ids = list(ch["input_ids"])
            rj_ids = list(rj["input_ids"])
            if eos_id is not None:
                if not ch_ids or ch_ids[-1] != eos_id:
                    ch_ids.append(eos_id)
                if not rj_ids or rj_ids[-1] != eos_id:
                    rj_ids.append(eos_id)
            if not ch_ids or not rj_ids:
                continue
            self.samples.append(
                {
                    "input_ids": enc["input_ids"],
                    "attention_mask": enc["attention_mask"],
                    "chosen_labels": ch_ids,
                    "rejected_labels": rj_ids,
                    "ref_chosen_logp": 0.0,
                    "ref_rejected_logp": 0.0,
                }
            )

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        return self.samples[idx]


def make_dpo_collate_fn(pad_token_id: int):
    def collate(batch: list[dict[str, Any]]) -> dict[str, torch.Tensor]:
        max_in = max(len(x["input_ids"]) for x in batch)
        max_ch = max(len(x["chosen_labels"]) for x in batch)
        max_rj = max(len(x["rejected_labels"]) for x in batch)

        input_ids, attention_mask = [], []
        chosen_labels, rejected_labels = [], []
        ref_ch, ref_rj = [], []
        for x in batch:
            pad_in = max_in - len(x["input_ids"])
            input_ids.append(x["input_ids"] + [pad_token_id] * pad_in)
            attention_mask.append(x["attention_mask"] + [0] * pad_in)
            chosen_labels.append(x["chosen_labels"] + [-100] * (max_ch - len(x["chosen_labels"])))
            rejected_labels.append(x["rejected_labels"] + [-100] * (max_rj - len(x["rejected_labels"])))
            ref_ch.append(float(x["ref_chosen_logp"]))
            ref_rj.append(float(x["ref_rejected_logp"]))

        return {
            "input_ids": torch.tensor(input_ids, dtype=torch.long),
            "attention_mask": torch.tensor(attention_mask, dtype=torch.long),
            "chosen_labels": torch.tensor(chosen_labels, dtype=torch.long),
            "rejected_labels": torch.tensor(rejected_labels, dtype=torch.long),
            "ref_chosen_logp": torch.tensor(ref_ch, dtype=torch.float32),
            "ref_rejected_logp": torch.tensor(ref_rj, dtype=torch.float32),
        }

    return collate


def seq_logps_and_nll(
    model: Any,
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor,
    labels: torch.Tensor,
    length_normalize: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute per-sequence log-prob and token-averaged NLL via fused cross_entropy."""
    out = model(
        input_ids=input_ids,
        attention_mask=attention_mask,
        labels=labels,
        use_cache=False,
    )
    logits = out.logits  # [B, T, V]
    per_tok_nll = F.cross_entropy(
        logits.float().view(-1, logits.size(-1)),
        labels.view(-1),
        ignore_index=-100,
        reduction="none",
    ).view(labels.shape)
    mask = (labels != -100).float()
    tok_counts = mask.sum(dim=-1).clamp(min=1.0)
    sum_nll = (per_tok_nll * mask).sum(dim=-1)
    mean_nll = sum_nll / tok_counts
    logps = -mean_nll if length_normalize else -sum_nll
    return logps, mean_nll


def _bar(cur: int, tot: int, width: int = 20) -> str:
    frac = min(1.0, max(0.0, cur / max(1, tot)))
    filled = int(round(frac * width))
    return "[" + "█" * filled + "░" * (width - filled) + "]"


def _fmt_dur(seconds: float) -> str:
    s = max(0, int(round(seconds)))
    m, s = divmod(s, 60)
    h, m = divmod(m, 60)
    return f"{h:d}:{m:02d}:{s:02d}" if h else f"{m:02d}:{s:02d}"


def _vram_str(device: torch.device) -> str:
    if device.type != "cuda" or not torch.cuda.is_available():
        return ""
    alloc = torch.cuda.memory_allocated(device) / (1024 ** 3)
    peak = torch.cuda.max_memory_allocated(device) / (1024 ** 3)
    return f" | vram={alloc:.1f}/{peak:.1f}GB"


def precompute_ref_logps(
    model: Any,
    dataset: Seq2SeqDPODataset,
    pad_token_id: int,
    batch_size: int,
    device: torch.device,
    length_normalize: bool = False,
    label: str = "train",
) -> None:
    """Run one frozen reference pass to cache ref_chosen_logp & ref_rejected_logp."""
    model.eval()
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        collate_fn=make_dpo_collate_fn(pad_token_id),
        pin_memory=(device.type == "cuda"),
    )
    total = len(dataset)
    log_interval = max(1, len(loader) // 10)
    offset = 0
    t0 = time.time()
    print(f"[Ref {label}] Starting reference log-prob pass ({total} pairs, {len(loader)} batches)...", flush=True)
    with torch.inference_mode():
        for b_idx, batch in enumerate(loader, start=1):
            inp = batch["input_ids"].to(device)
            mask = batch["attention_mask"].to(device)
            ch = batch["chosen_labels"].to(device)
            rj = batch["rejected_labels"].to(device)
            ch_lp, _ = seq_logps_and_nll(model, inp, mask, ch, length_normalize=length_normalize)
            rj_lp, _ = seq_logps_and_nll(model, inp, mask, rj, length_normalize=length_normalize)
            ch_vals = ch_lp.detach().cpu().tolist()
            rj_vals = rj_lp.detach().cpu().tolist()
            for i in range(len(ch_vals)):
                dataset.samples[offset + i]["ref_chosen_logp"] = ch_vals[i]
                dataset.samples[offset + i]["ref_rejected_logp"] = rj_vals[i]
            offset += len(ch_vals)
            if b_idx == 1 or b_idx % log_interval == 0 or b_idx == len(loader):
                dt = time.time() - t0
                rate = offset / max(dt, 1e-6)
                eta = (total - offset) / max(rate, 1e-6)
                print(
                    f"[Ref {label}] {_bar(offset, total)} {offset:>5}/{total} ({100.0 * offset / max(1, total):5.1f}%) | "
                    f"{rate:5.1f} pairs/s | elapsed={_fmt_dur(dt)} | eta={_fmt_dur(eta)}{_vram_str(device)}",
                    flush=True,
                )


def compute_dpo_batch_loss(
    model: Any,
    batch: dict[str, torch.Tensor],
    beta: float,
    nll_weight: float,
    length_normalize: bool,
    device: torch.device,
) -> tuple[torch.Tensor, dict[str, float]]:
    inp = batch["input_ids"].to(device)
    mask = batch["attention_mask"].to(device)
    ch = batch["chosen_labels"].to(device)
    rj = batch["rejected_labels"].to(device)
    ref_ch = batch["ref_chosen_logp"].to(device)
    ref_rj = batch["ref_rejected_logp"].to(device)

    ch_mask = (ch != -100).float()
    rj_mask = (rj != -100).float()
    avg_target_tokens = 0.5 * (ch_mask.sum(dim=-1).clamp(min=1.0) + rj_mask.sum(dim=-1).clamp(min=1.0))

    pi_ch, ch_nll = seq_logps_and_nll(model, inp, mask, ch, length_normalize=length_normalize)
    pi_rj, _ = seq_logps_and_nll(model, inp, mask, rj, length_normalize=length_normalize)

    ch_diff = pi_ch - ref_ch
    rj_diff = pi_rj - ref_rj
    chosen_rewards = beta * ch_diff
    rejected_rewards = beta * rj_diff
    reward_margins = chosen_rewards - rejected_rewards

    beta_safe = max(abs(beta), 1e-12)
    if length_normalize:
        margin_per_token = reward_margins / beta_safe
    else:
        margin_per_token = (reward_margins / beta_safe) / avg_target_tokens

    dpo_loss = -F.logsigmoid(reward_margins).mean()
    sft_loss = ch_nll.mean()
    total_loss = dpo_loss + nll_weight * sft_loss

    metrics = {
        "loss": float(total_loss.detach().item()),
        "dpo_loss": float(dpo_loss.detach().item()),
        "sft_loss": float(sft_loss.detach().item()),
        "reward_acc": float((reward_margins > 0).float().mean().detach().item()),
        "reward_margin": float(reward_margins.mean().detach().item()),
        "margin_per_token": float(margin_per_token.mean().detach().item()),
        "chosen_reward": float(chosen_rewards.mean().detach().item()),
        "rejected_reward": float(rejected_rewards.mean().detach().item()),
        "abs_pi_ref_ch": float(ch_diff.abs().mean().detach().item()),
        "abs_pi_ref_rj": float(rj_diff.abs().mean().detach().item()),
    }
    return total_loss, metrics


def evaluate_dpo(
    model: Any,
    loader: DataLoader,
    beta: float,
    nll_weight: float,
    length_normalize: bool,
    device: torch.device,
) -> dict[str, float]:
    model.eval()
    sums: dict[str, float] = {}
    steps = 0
    with torch.inference_mode():
        for batch in loader:
            _, m = compute_dpo_batch_loss(model, batch, beta, nll_weight, length_normalize, device)
            for k, v in m.items():
                sums[k] = sums.get(k, 0.0) + v
            steps += 1
    model.train()
    return {k: v / max(1, steps) for k, v in sums.items()}


def save_merged_checkpoint(model: Any, tokenizer: Any, out_dir: Path, is_lora: bool) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    if is_lora:
        print(f"Merging LoRA adapters and saving to {out_dir}...")
        merged = model.merge_and_unload()
    else:
        print(f"Saving full model checkpoint to {out_dir}...")
        merged = model
    merged.save_pretrained(out_dir)
    tokenizer.save_pretrained(out_dir)
    has_st = any(out_dir.glob("*.safetensors"))
    print(f"Saved DPO checkpoint to {out_dir} (safetensors_present={has_st}).")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=str, required=True, help="SFT checkpoint path or HF repo (e.g. convoicon/t5_gemma2_1b_1b_sympy)")
    parser.add_argument("--train-file", type=Path, required=True, help="DPO pairs JSONL with prompt, chosen, rejected")
    parser.add_argument("--val-file", type=Path, default=None, help="Optional DPO val pairs JSONL (else holds out --val-ratio)")
    parser.add_argument("--val-ratio", type=float, default=0.05)
    parser.add_argument("--out-dir", type=Path, default=Path("checkpoints/t5gemma2-1b-sympy-dpo-merged"))
    parser.add_argument("--adapter-dir", type=Path, default=None)
    parser.add_argument("--mode", choices=["lora", "full"], default="lora")
    parser.add_argument("--lora-r", type=int, default=16)
    parser.add_argument("--lora-alpha", type=int, default=32)
    parser.add_argument("--lora-dropout", type=float, default=0.05)
    parser.add_argument("--beta", type=float, default=0.1, help="DPO KL temperature beta")
    parser.add_argument("--nll-weight", type=float, default=0.1, help="RPO/SFT NLL anchor weight on chosen")
    parser.add_argument("--length-normalize", action="store_true", help="Use token-averaged logps instead of sum logps")
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--max-steps", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--ref-batch-size", type=int, default=4)
    parser.add_argument("--grad-accum", type=int, default=16)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--warmup-ratio", type=float, default=0.10)
    parser.add_argument("--max-input-len", type=int, default=768)
    parser.add_argument("--max-target-len", type=int, default=512)
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--dtype", type=str, default="auto")
    parser.add_argument("--grad-checkpointing", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--log-every", type=int, default=5)
    parser.add_argument("--eval-every", type=int, default=0, help="Evaluate every N opt steps (0 = end of epoch only)")
    parser.add_argument("--skip-merge", action="store_true")
    args = parser.parse_args()

    random.seed(args.seed)
    torch.manual_seed(args.seed)

    device = select_device(args.device)
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    dtype = select_dtype(args.dtype, device)
    lr = args.lr if args.lr is not None else (1e-5 if args.mode == "lora" else 3e-6)

    print(
        f"=== T5Gemma 2 Offline Seq2Seq DPO ===\n"
        f"Model:      {args.model}\n"
        f"Train file: {args.train_file}\n"
        f"Mode:       {args.mode} | lr={lr} | beta={args.beta} | nll_weight={args.nll_weight} | len_norm={args.length_normalize}\n"
        f"Batch:      {args.batch_size} x grad_accum={args.grad_accum} (eff={args.batch_size * args.grad_accum}) | epochs={args.epochs}\n"
        f"Device:     {device} | dtype={dtype}\n"
    )

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id

    all_train = load_jsonl(args.train_file)
    if args.val_file and args.val_file.exists():
        train_rows = all_train
        val_rows = load_jsonl(args.val_file)
    elif args.val_ratio > 0 and len(all_train) >= 10:
        # Group by source_id (or prompt) so multi-pair prompts never leak across train/val
        rng = random.Random(args.seed)
        groups: dict[str, list[dict[str, Any]]] = {}
        for row in all_train:
            gid = str(row.get("source_id") or row.get("prompt", ""))
            groups.setdefault(gid, []).append(row)
        group_ids = list(groups.keys())
        rng.shuffle(group_ids)
        n_val_groups = max(1, int(round(len(group_ids) * args.val_ratio)))
        val_gids = set(group_ids[:n_val_groups])
        val_rows = [r for gid in group_ids[:n_val_groups] for r in groups[gid]]
        train_rows = [r for gid in group_ids[n_val_groups:] for r in groups[gid]]
        rng.shuffle(train_rows)
        print(
            f"Grouped train/val split by source_id: "
            f"train={len(train_rows)} ({len(group_ids) - len(val_gids)} prompts) | "
            f"val={len(val_rows)} ({len(val_gids)} prompts) | prompt_overlap=0"
        )
    else:
        train_rows = all_train
        val_rows = []

    train_ds = Seq2SeqDPODataset(train_rows, tokenizer, args.max_input_len, args.max_target_len)
    val_ds = Seq2SeqDPODataset(val_rows, tokenizer, args.max_input_len, args.max_target_len) if val_rows else None
    avg_ch_tokens = 0.0
    avg_rj_tokens = 0.0
    if train_ds.samples:
        avg_ch_tokens = sum(len(s["chosen_labels"]) for s in train_ds.samples) / len(train_ds.samples)
        avg_rj_tokens = sum(len(s["rejected_labels"]) for s in train_ds.samples) / len(train_ds.samples)
        ch_gt = 100.0 * sum(1 for s in train_ds.samples if len(s["chosen_labels"]) > len(s["rejected_labels"])) / len(train_ds.samples)
        print(
            f"Loaded DPO pairs: train={len(train_ds)} | val={len(val_ds) if val_ds else 0} | "
            f"tok_len chosen={avg_ch_tokens:.1f} vs rejected={avg_rj_tokens:.1f} (chosen>rej={ch_gt:.1f}%)"
        )
    else:
        print(f"Loaded DPO pairs: train={len(train_ds)} | val={len(val_ds) if val_ds else 0}")

    load_kwargs: dict[str, Any] = {"dtype": dtype}
    if device.type == "cuda":
        load_kwargs["attn_implementation"] = "sdpa"
    model = AutoModelForSeq2SeqLM.from_pretrained(args.model, **load_kwargs)
    model = model.to(device=device, dtype=dtype)
    if getattr(model.config, "decoder_start_token_id", None) is None:
        model.config.decoder_start_token_id = (
            getattr(model.config, "bos_token_id", None)
            or tokenizer.bos_token_id
            or tokenizer.pad_token_id
        )

    frozen_vis = freeze_vision_modules(model)
    offloaded_vis = offload_vision_to_cpu(model)
    print(f"Frozen vision params: {frozen_vis:,} | Offloaded to CPU: {offloaded_vis:,} (text-only GPU)")

    # 1) Precompute reference logps ONCE before attaching LoRA / updating weights
    precompute_ref_logps(
        model,
        train_ds,
        tokenizer.pad_token_id,
        args.ref_batch_size,
        device,
        length_normalize=args.length_normalize,
        label="train",
    )
    if val_ds is not None:
        precompute_ref_logps(
            model,
            val_ds,
            tokenizer.pad_token_id,
            args.ref_batch_size,
            device,
            length_normalize=args.length_normalize,
            label="val",
        )

    # 2) Attach LoRA (if mode == lora)
    is_lora = args.mode == "lora"
    if is_lora:
        from peft import LoraConfig, TaskType, get_peft_model

        targets = find_lora_targets(model)
        print(f"Applying LoRA (r={args.lora_r}, alpha={args.lora_alpha}) to: {targets}")
        lora_cfg = LoraConfig(
            task_type=TaskType.SEQ_2_SEQ_LM,
            r=args.lora_r,
            lora_alpha=args.lora_alpha,
            lora_dropout=args.lora_dropout,
            target_modules=targets,
        )
        model = get_peft_model(model, lora_cfg)
        freeze_vision_modules(model)

    if args.grad_checkpointing and hasattr(model, "gradient_checkpointing_enable"):
        model.gradient_checkpointing_enable()

    trainable, total = count_params(model)
    print(f"Params: trainable={trainable:,} / total={total:,} ({100.0 * trainable / max(1, total):.2f}%)")

    collate = make_dpo_collate_fn(tokenizer.pad_token_id)
    pin = device.type == "cuda"
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, collate_fn=collate, pin_memory=pin)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, collate_fn=collate, pin_memory=pin) if val_ds else None

    steps_per_epoch = max(1, math.ceil(len(train_loader) / args.grad_accum))
    total_opt_steps = args.max_steps if args.max_steps is not None else (steps_per_epoch * args.epochs)
    warmup_steps = max(0, int(total_opt_steps * args.warmup_ratio))

    opt_kwargs: dict[str, Any] = {"lr": lr, "weight_decay": args.weight_decay}
    if device.type == "cuda":
        opt_kwargs["fused"] = True
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], **opt_kwargs)
    scheduler = get_cosine_schedule_with_warmup(optimizer, num_warmup_steps=warmup_steps, num_training_steps=total_opt_steps)

    if device.type == "cuda" and torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats(device)

    print(
        f"\n[Train] Starting DPO: {total_opt_steps} opt steps "
        f"({len(train_loader)} micro-batches/epoch x {args.epochs} epochs, grad_accum={args.grad_accum}, warmup={warmup_steps})",
        flush=True,
    )

    history: list[dict[str, Any]] = []
    step0_sanity: dict[str, float] | None = None
    if val_loader is not None:
        val_m0 = evaluate_dpo(model, val_loader, args.beta, args.nll_weight, args.length_normalize, device)
        print(
            f"[Val step=   0] loss={val_m0['loss']:.4f} dpo={val_m0['dpo_loss']:.4f} sft={val_m0['sft_loss']:.4f} "
            f"acc={val_m0['reward_acc']*100:5.1f}% margin={val_m0['reward_margin']:+.3f} "
            f"mpt={val_m0['margin_per_token']:+.5f} "
            f"(r+={val_m0['chosen_reward']:+.3f} r-={val_m0['rejected_reward']:+.3f}) | "
            f"mean|pi_ch-ref_ch|={val_m0['abs_pi_ref_ch']:.6f} mean|pi_rj-ref_rj|={val_m0['abs_pi_ref_rj']:.6f}",
            flush=True,
        )
        history.append({"epoch": 0, "step": 0, **{f"val_{k}": v for k, v in val_m0.items()}})

    model.train()
    opt_step = 0
    acc_metrics: dict[str, float] = {}
    micro_count = 0
    t0 = time.time()
    step_t0 = time.time()
    stop_training = False

    for epoch in range(1, args.epochs + 1):
        if stop_training:
            break
        optimizer.zero_grad(set_to_none=True)
        for step_idx, batch in enumerate(train_loader, start=1):
            loss, m = compute_dpo_batch_loss(
                model,
                batch,
                beta=args.beta,
                nll_weight=args.nll_weight,
                length_normalize=args.length_normalize,
                device=device,
            )
            (loss / args.grad_accum).backward()
            for k, v in m.items():
                acc_metrics[k] = acc_metrics.get(k, 0.0) + v
            micro_count += 1

            is_boundary = (step_idx % args.grad_accum == 0) or (step_idx == len(train_loader))
            if is_boundary:
                if opt_step == 0:
                    ch_drift = acc_metrics.get("abs_pi_ref_ch", 0.0) / max(1, micro_count)
                    rj_drift = acc_metrics.get("abs_pi_ref_rj", 0.0) / max(1, micro_count)
                    step0_sanity = {
                        "mean_abs_pi_ch_minus_ref_ch": ch_drift,
                        "mean_abs_pi_rj_minus_ref_rj": rj_drift,
                    }
                    warn = "  <-- WARNING: expected ~0!" if max(ch_drift, rj_drift) > 1e-2 else " (OK)"
                    print(
                        f"[Sanity step=0] mean|pi_ch - ref_ch|={ch_drift:.6f} | "
                        f"mean|pi_rj - ref_rj|={rj_drift:.6f}{warn}",
                        flush=True,
                    )
                grad_norm = float(torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0))
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                opt_step += 1

                if opt_step % args.log_every == 0 or opt_step == 1 or opt_step == total_opt_steps:
                    avg = {k: v / max(1, micro_count) for k, v in acc_metrics.items()}
                    cur_lr = scheduler.get_last_lr()[0]
                    elapsed = time.time() - t0
                    sec_per_step = elapsed / max(1, opt_step)
                    eta = sec_per_step * max(0, total_opt_steps - opt_step)
                    pct = 100.0 * opt_step / max(1, total_opt_steps)
                    print(
                        f"[Step {opt_step:>4}/{total_opt_steps}] {_bar(opt_step, total_opt_steps)} {pct:5.1f}% | Ep {epoch}/{args.epochs} | "
                        f"loss={avg['loss']:.4f} dpo={avg['dpo_loss']:.4f} sft={avg['sft_loss']:.4f} | "
                        f"acc={avg['reward_acc']*100:5.1f}% margin={avg['reward_margin']:+.3f} "
                        f"mpt={avg['margin_per_token']:+.5f} "
                        f"(r+={avg['chosen_reward']:+.3f} r-={avg['rejected_reward']:+.3f}) | "
                        f"gn={grad_norm:.2f} lr={cur_lr:.2e} | "
                        f"{sec_per_step:.1f}s/st elapsed={_fmt_dur(elapsed)} eta={_fmt_dur(eta)}{_vram_str(device)}",
                        flush=True,
                    )
                    history.append({"epoch": epoch, "step": opt_step, "lr": cur_lr, "grad_norm": grad_norm, **avg})
                    acc_metrics = {}
                    micro_count = 0

                if val_loader is not None and args.eval_every > 0 and (opt_step % args.eval_every == 0):
                    t_val = time.time()
                    val_m = evaluate_dpo(model, val_loader, args.beta, args.nll_weight, args.length_normalize, device)
                    print(
                        f"[Val step={opt_step:>4}] loss={val_m['loss']:.4f} dpo={val_m['dpo_loss']:.4f} sft={val_m['sft_loss']:.4f} "
                        f"acc={val_m['reward_acc']*100:5.1f}% margin={val_m['reward_margin']:+.3f} "
                        f"mpt={val_m['margin_per_token']:+.5f} "
                        f"(r+={val_m['chosen_reward']:+.3f} r-={val_m['rejected_reward']:+.3f}) | {time.time() - t_val:.1f}s",
                        flush=True,
                    )
                    history.append({"epoch": epoch, "step": opt_step, **{f"val_{k}": v for k, v in val_m.items()}})

                if args.max_steps is not None and opt_step >= args.max_steps:
                    stop_training = True
                    break

        if val_loader is not None and not stop_training:
            t_val = time.time()
            val_m = evaluate_dpo(model, val_loader, args.beta, args.nll_weight, args.length_normalize, device)
            print(
                f"[Val epoch={epoch:>3}] loss={val_m['loss']:.4f} dpo={val_m['dpo_loss']:.4f} sft={val_m['sft_loss']:.4f} "
                f"acc={val_m['reward_acc']*100:5.1f}% margin={val_m['reward_margin']:+.3f} "
                f"mpt={val_m['margin_per_token']:+.5f} "
                f"(r+={val_m['chosen_reward']:+.3f} r-={val_m['rejected_reward']:+.3f}) | {time.time() - t_val:.1f}s",
                flush=True,
            )
            history.append({"epoch": epoch, "step": opt_step, **{f"val_{k}": v for k, v in val_m.items()}})

    if is_lora and args.adapter_dir is not None:
        args.adapter_dir.mkdir(parents=True, exist_ok=True)
        model.save_pretrained(args.adapter_dir)
        tokenizer.save_pretrained(args.adapter_dir)
        print(f"LoRA DPO adapter saved to {args.adapter_dir}")

    if not args.skip_merge:
        save_merged_checkpoint(model, tokenizer, args.out_dir, is_lora=is_lora)
        (args.out_dir / "dpo_train_summary.json").write_text(
            json.dumps(
                {
                    "base_sft_model": args.model,
                    "mode": args.mode,
                    "beta": args.beta,
                    "nll_weight": args.nll_weight,
                    "length_normalize": args.length_normalize,
                    "avg_chosen_tokens": avg_ch_tokens,
                    "avg_rejected_tokens": avg_rj_tokens,
                    "avg_target_tokens": 0.5 * (avg_ch_tokens + avg_rj_tokens),
                    "step0_sanity": step0_sanity,
                    "train_pairs": len(train_ds),
                    "val_pairs": len(val_ds) if val_ds else 0,
                    "opt_steps": opt_step,
                    "lr": lr,
                    "device": str(device),
                    "dtype": str(dtype),
                    "history": history,
                },
                indent=2,
            ),
            encoding="utf-8",
        )


if __name__ == "__main__":
    main()
