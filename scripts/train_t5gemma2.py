#!/usr/bin/env python3
"""Fine-tune google/t5gemma-2-270m-270m on bilingual (EN/VI) multi-task SymPy JSONL data.

Features:
- Freezes the SigLIP vision tower + multimodal projector (saves memory and matches
  text-only Rust serving with `--no-vision`).
- Supports `--mode lora` (default, fast & low memory on 16 GB Apple Silicon MPS) and
  `--mode full` (full text encoder + decoder fine-tuning).
- Seq2Seq cross-entropy loss with `-100` padding masking and automatic EOS token.
- Auto-merges LoRA adapters (`merge_and_unload()`) into a clean HuggingFace checkpoint
  (`config.json`, `model.safetensors`, `tokenizer.json`) ready for `t5gemma2-bench`.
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
    # auto
    if device.type == "cuda":
        return torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    if device.type == "mps":
        return torch.bfloat16
    return torch.float32


class SymPySeq2SeqDataset(Dataset):
    def __init__(
        self,
        rows: list[dict[str, Any]],
        tokenizer: Any,
        max_input_len: int = 512,
        max_target_len: int = 256,
    ) -> None:
        self.samples: list[dict[str, list[int]]] = []
        eos_id = tokenizer.eos_token_id
        for row in rows:
            prompt = row["prompt"]
            target = row.get("target") or row.get("sympy_code", "")
            enc = tokenizer(
                prompt,
                truncation=True,
                max_length=max_input_len,
                add_special_tokens=True,
            )
            tgt = tokenizer(
                target,
                truncation=True,
                max_length=max_target_len - 1,
                add_special_tokens=False,
            )
            labels = list(tgt["input_ids"])
            if eos_id is not None and (not labels or labels[-1] != eos_id):
                labels.append(eos_id)
            self.samples.append(
                {
                    "input_ids": enc["input_ids"],
                    "attention_mask": enc["attention_mask"],
                    "labels": labels,
                }
            )

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> dict[str, list[int]]:
        return self.samples[idx]


def make_collate_fn(pad_token_id: int):
    def collate(batch: list[dict[str, list[int]]]) -> dict[str, torch.Tensor]:
        max_in = max(len(x["input_ids"]) for x in batch)
        max_lb = max(len(x["labels"]) for x in batch)
        input_ids, attention_mask, labels = [], [], []
        for x in batch:
            pad_in = max_in - len(x["input_ids"])
            pad_lb = max_lb - len(x["labels"])
            input_ids.append(x["input_ids"] + [pad_token_id] * pad_in)
            attention_mask.append(x["attention_mask"] + [0] * pad_in)
            labels.append(x["labels"] + [-100] * pad_lb)
        return {
            "input_ids": torch.tensor(input_ids, dtype=torch.long),
            "attention_mask": torch.tensor(attention_mask, dtype=torch.long),
            "labels": torch.tensor(labels, dtype=torch.long),
        }

    return collate


def freeze_vision_modules(model: Any) -> int:
    frozen = 0
    for name, param in model.named_parameters():
        if "vision_tower" in name or "multi_modal_projector" in name or "vision_model" in name:
            param.requires_grad = False
            frozen += param.numel()
    return frozen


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
    # Verify expected files for Rust t5gemma2-bench
    for fname in ["config.json", "tokenizer.json"]:
        p = out_dir / fname
        if not p.exists():
            print(f"[WARN] Expected file missing in {out_dir}: {fname}")
    has_st = any(out_dir.glob("*.safetensors"))
    print(f"Checkpoint saved to {out_dir} (safetensors_present={has_st}).")


def evaluate_loss(model: Any, loader: DataLoader, device: torch.device) -> float:
    model.eval()
    total_loss = 0.0
    total_steps = 0
    with torch.no_grad():
        for batch in loader:
            batch = {k: v.to(device) for k, v in batch.items()}
            out = model(**batch)
            total_loss += float(out.loss.item())
            total_steps += 1
    model.train()
    return total_loss / max(1, total_steps)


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


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=str, default="google/t5gemma-2-270m-270m")
    parser.add_argument("--train-file", type=Path, required=True)
    parser.add_argument("--val-file", type=Path, default=None)
    parser.add_argument("--stage2-file", type=Path, default=None, help="Optional Stage-2 hard-focus annealing JSONL (runs after Stage 1)")
    parser.add_argument("--stage2-epochs", type=int, default=1)
    parser.add_argument("--stage2-lr", type=float, default=3e-5)
    parser.add_argument("--out-dir", type=Path, default=Path("checkpoints/t5gemma2-sympy-en-vi-merged"))
    parser.add_argument("--adapter-dir", type=Path, default=None, help="Optional dir to save raw LoRA adapter")
    parser.add_argument("--mode", choices=["lora", "full"], default="lora")
    parser.add_argument("--lora-r", type=int, default=16)
    parser.add_argument("--lora-alpha", type=int, default=32)
    parser.add_argument("--lora-dropout", type=float, default=0.05)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--max-steps", type=int, default=None, help="Optional cap on optimizer steps (smoke test)")
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--grad-accum", type=int, default=8)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--warmup-ratio", type=float, default=0.05)
    parser.add_argument("--max-input-len", type=int, default=768)
    parser.add_argument("--max-target-len", type=int, default=512)
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--dtype", type=str, default="auto")
    parser.add_argument("--grad-checkpointing", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--log-every", type=int, default=10)
    parser.add_argument("--skip-merge", action="store_true")
    args = parser.parse_args()

    random.seed(args.seed)
    torch.manual_seed(args.seed)

    device = select_device(args.device)
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    dtype = select_dtype(args.dtype, device)
    lr = args.lr if args.lr is not None else (2e-4 if args.mode == "lora" else 5e-5)

    print(
        f"=== T5Gemma 2 Training ===\n"
        f"Model:       {args.model}\n"
        f"Train file:  {args.train_file}\n"
        f"Val file:    {args.val_file}\n"
        f"Mode:        {args.mode} | lr={lr} | epochs={args.epochs}\n"
        f"Batch:       {args.batch_size} x grad_accum={args.grad_accum} (eff={args.batch_size * args.grad_accum})\n"
        f"Device:      {device} | dtype={dtype}\n"
    )

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id

    train_rows = load_jsonl(args.train_file)
    val_rows = load_jsonl(args.val_file) if args.val_file and args.val_file.exists() else []

    train_ds = SymPySeq2SeqDataset(train_rows, tokenizer, args.max_input_len, args.max_target_len)
    val_ds = SymPySeq2SeqDataset(val_rows, tokenizer, args.max_input_len, args.max_target_len) if val_rows else None

    collate = make_collate_fn(tokenizer.pad_token_id)
    pin = device.type == "cuda"
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, collate_fn=collate, pin_memory=pin)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, collate_fn=collate, pin_memory=pin) if val_ds else None

    model = AutoModelForSeq2SeqLM.from_pretrained(args.model, dtype=dtype)
    model = model.to(dtype=dtype)
    if getattr(model.config, "decoder_start_token_id", None) is None:
        model.config.decoder_start_token_id = getattr(model.config, "bos_token_id", None) or tokenizer.bos_token_id or tokenizer.pad_token_id

    frozen_vis = freeze_vision_modules(model)
    print(f"Frozen vision params: {frozen_vis:,}")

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
        # Re-freeze vision modules in case any linear names matched
        freeze_vision_modules(model)

    if args.grad_checkpointing and hasattr(model, "gradient_checkpointing_enable"):
        model.gradient_checkpointing_enable()

    trainable, total = count_params(model)
    print(f"Params: trainable={trainable:,} / total={total:,} ({100.0 * trainable / max(1, total):.2f}%)")

    model.to(device=device, dtype=dtype)
    offloaded_vis = offload_vision_to_cpu(model)
    if offloaded_vis:
        print(f"[Text-Only] Offloaded {offloaded_vis:,} vision params to CPU (0 MB GPU VRAM).")
    model.train()

    steps_per_epoch = max(1, math.ceil(len(train_loader) / args.grad_accum))
    total_opt_steps = args.max_steps if args.max_steps is not None else (steps_per_epoch * args.epochs)
    warmup_steps = max(0, int(total_opt_steps * args.warmup_ratio))

    opt_kwargs: dict[str, Any] = {"lr": lr, "weight_decay": args.weight_decay}
    if device.type == "cuda":
        opt_kwargs["fused"] = True
    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        **opt_kwargs,
    )
    scheduler = get_cosine_schedule_with_warmup(optimizer, num_warmup_steps=warmup_steps, num_training_steps=total_opt_steps)

    opt_step = 0
    running_loss = 0.0
    micro_count = 0
    t0 = time.time()
    history: list[dict[str, Any]] = []

    stop_training = False
    for epoch in range(1, args.epochs + 1):
        if stop_training:
            break
        optimizer.zero_grad(set_to_none=True)
        for step_idx, batch in enumerate(train_loader, start=1):
            batch = {k: v.to(device) for k, v in batch.items()}
            out = model(**batch)
            loss = out.loss / args.grad_accum
            loss.backward()
            running_loss += float(out.loss.item())
            micro_count += 1

            is_boundary = (step_idx % args.grad_accum == 0) or (step_idx == len(train_loader))
            if is_boundary:
                torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                opt_step += 1

                if opt_step % args.log_every == 0 or opt_step == 1 or opt_step == total_opt_steps:
                    avg_loss = running_loss / max(1, micro_count)
                    cur_lr = scheduler.get_last_lr()[0]
                    elapsed = time.time() - t0
                    print(
                        f"epoch={epoch}/{args.epochs} step={opt_step}/{total_opt_steps} "
                        f"loss={avg_loss:.4f} lr={cur_lr:.2e} elapsed={elapsed:.1f}s"
                    )
                    history.append({"epoch": epoch, "step": opt_step, "train_loss": avg_loss, "lr": cur_lr})
                    running_loss = 0.0
                    micro_count = 0

                if args.max_steps is not None and opt_step >= args.max_steps:
                    stop_training = True
                    break

        if val_loader is not None and not stop_training:
            val_loss = evaluate_loss(model, val_loader, device)
            print(f"[Val] epoch={epoch} val_loss={val_loss:.4f}")
            history.append({"epoch": epoch, "step": opt_step, "val_loss": val_loss})

    # Optional Stage 2: Hard-focus annealing on the same LoRA adapter at lower LR
    if args.stage2_file is not None and args.stage2_file.exists() and not stop_training:
        s2_rows = load_jsonl(args.stage2_file)
        s2_ds = SymPySeq2SeqDataset(s2_rows, tokenizer, args.max_input_len, args.max_target_len)
        s2_loader = DataLoader(s2_ds, batch_size=args.batch_size, shuffle=True, collate_fn=collate, pin_memory=pin)
        s2_steps = max(1, math.ceil(len(s2_loader) / args.grad_accum)) * args.stage2_epochs
        s2_warmup = max(0, int(s2_steps * args.warmup_ratio))
        s2_opt_kwargs: dict[str, Any] = {"lr": args.stage2_lr, "weight_decay": args.weight_decay}
        if device.type == "cuda":
            s2_opt_kwargs["fused"] = True
        s2_opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], **s2_opt_kwargs)
        s2_sched = get_cosine_schedule_with_warmup(s2_opt, num_warmup_steps=s2_warmup, num_training_steps=s2_steps)
        print(f"\n=== Stage 2 Hard-Focus Annealing ({len(s2_rows)} rows, epochs={args.stage2_epochs}, lr={args.stage2_lr}) ===")
        s2_step = 0
        s2_loss_acc = 0.0
        s2_micro = 0
        model.train()
        for s2_ep in range(1, args.stage2_epochs + 1):
            s2_opt.zero_grad(set_to_none=True)
            for step_idx, batch in enumerate(s2_loader, start=1):
                batch = {k: v.to(device) for k, v in batch.items()}
                out = model(**batch)
                (out.loss / args.grad_accum).backward()
                s2_loss_acc += float(out.loss.item())
                s2_micro += 1
                if (step_idx % args.grad_accum == 0) or (step_idx == len(s2_loader)):
                    torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0)
                    s2_opt.step()
                    s2_sched.step()
                    s2_opt.zero_grad(set_to_none=True)
                    s2_step += 1
                    opt_step += 1
                    if s2_step % args.log_every == 0 or s2_step == 1 or s2_step == s2_steps:
                        avg_l = s2_loss_acc / max(1, s2_micro)
                        print(f"[Stage2] epoch={s2_ep}/{args.stage2_epochs} step={s2_step}/{s2_steps} loss={avg_l:.4f} lr={s2_sched.get_last_lr()[0]:.2e}")
                        history.append({"stage": 2, "epoch": s2_ep, "step": opt_step, "train_loss": avg_l})
                        s2_loss_acc = 0.0
                        s2_micro = 0
            if val_loader is not None:
                val_loss = evaluate_loss(model, val_loader, device)
                print(f"[Stage2 Val] epoch={s2_ep} val_loss={val_loss:.4f}")
                history.append({"stage": 2, "epoch": s2_ep, "step": opt_step, "val_loss": val_loss})

    if is_lora and args.adapter_dir is not None:
        args.adapter_dir.mkdir(parents=True, exist_ok=True)
        model.save_pretrained(args.adapter_dir)
        tokenizer.save_pretrained(args.adapter_dir)
        print(f"LoRA adapter saved to {args.adapter_dir}")

    if not args.skip_merge:
        save_merged_checkpoint(model, tokenizer, args.out_dir, is_lora=is_lora)
        (args.out_dir / "train_summary.json").write_text(
            json.dumps(
                {
                    "base_model": args.model,
                    "mode": args.mode,
                    "train_samples": len(train_rows),
                    "val_samples": len(val_rows),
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
