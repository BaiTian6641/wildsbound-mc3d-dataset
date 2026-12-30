#!/usr/bin/env python3
"""Stage 1 High-Capacity Multimodal BF16 LoRA SFT for Colab RTX PRO 6000 Blackwell (96GB).

v2.0 Frozen Configuration (max 3D capability toward GPT-6.3-Astra):
  - Base: nerkyor/Muse-Glimmer-1.5-30B-Coder393-EfficientThink (subfolder="BF16")
  - Precision: Native BF16 (no 4-bit QLoRA quantization noise on 96GB VRAM)
  - Trainable modules: Frozen 50-layer Vision Tower + trainable Multimodal Projector
    + all Language Backbone linear layers (LoRA r=64, lora_alpha=128, lr=3e-5, 3 epochs)
  - Sequence length: 16,384 (zero truncation across all 6 tracks, max ~14,847 est tokens)
  - Exports BOTH PEFT adapter (`final_adapter/`) AND optional merged BF16 (`merged_bf16/`)
    ready for `.basalt` re-quantization or downstream DFlash-2 re-tuning.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Any

import torch
from huggingface_hub import snapshot_download
from peft import LoraConfig, get_peft_model
from PIL import Image
from torch.utils.data import Dataset
from transformers import (
    AutoModelForImageTextToText,
    AutoProcessor,
    Trainer,
    TrainingArguments,
)

DEFAULT_BASE_REPO = "nerkyor/Muse-Glimmer-1.5-30B-Coder393-EfficientThink"
DEFAULT_SUBFOLDER = "BF16"


def ensure_local_bf16_model(repo_id: str, subfolder: str, cache_dir: Path) -> Path:
    local_root = cache_dir / repo_id.replace("/", "__")
    bf16_dir = local_root / subfolder
    if (bf16_dir / "config.json").is_file():
        print(f"[Model] Reusing cached BF16 model at {bf16_dir}")
        return bf16_dir
    os.environ.setdefault("HF_HUB_ENABLE_HF_TRANSFER", "1")
    print(f"[Model] Downloading {repo_id}/{subfolder} -> {local_root} ...")
    snapshot_download(
        repo_id=repo_id,
        allow_patterns=[f"{subfolder}/*"],
        local_dir=str(local_root),
    )
    return bf16_dir


class WildsboundMultimodalDataset(Dataset):
    def __init__(self, jsonl_path: Path, data_root: Path, max_samples: int | None = None) -> None:
        self.data_root = data_root
        self.records: list[dict[str, Any]] = []
        with jsonl_path.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    self.records.append(json.loads(line))
        if max_samples is not None and max_samples > 0:
            self.records = self.records[:max_samples]

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        return self.records[idx]


def _normalize_messages_for_processor(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    norm: list[dict[str, Any]] = []
    for m in messages:
        role = m["role"]
        content = m["content"]
        if isinstance(content, str):
            norm.append({"role": role, "content": [{"type": "text", "text": content}]})
        else:
            norm.append({"role": role, "content": content})
    return norm


class AssistantOnlyMultimodalCollator:
    """Tokenize multimodal chats and mask non-assistant + padding + image tokens to -100."""

    def __init__(self, processor: Any, data_root: Path, max_seq_len: int = 16384) -> None:
        self.processor = processor
        self.tokenizer = processor.tokenizer if hasattr(processor, "tokenizer") else processor
        self.data_root = data_root
        self.max_seq_len = max_seq_len
        self.pad_id = self.tokenizer.pad_token_id
        if self.pad_id is None:
            self.pad_id = self.tokenizer.eos_token_id

        self.special_img_ids: set[int] = set()
        for tok in ("<image>", "<|image|>", "<image_soft_token>", "<|image_pad|>", "<start_of_image>", "<end_of_image>"):
            tid = self.tokenizer.convert_tokens_to_ids(tok)
            if isinstance(tid, int) and tid >= 0 and tid != self.tokenizer.unk_token_id:
                self.special_img_ids.add(tid)

    def _load_images(self, rel_paths: list[str]) -> list[Image.Image]:
        imgs: list[Image.Image] = []
        for rel in rel_paths:
            with Image.open(self.data_root / rel) as im:
                imgs.append(im.convert("RGB"))
        return imgs

    def __call__(self, batch: list[dict[str, Any]]) -> dict[str, torch.Tensor]:
        full_texts: list[str] = []
        prompt_texts: list[str] = []
        batch_images: list[Image.Image] = []
        has_any_image = False

        for rec in batch:
            msgs = _normalize_messages_for_processor(rec["messages"])
            prompt_msgs = msgs[:-1]
            full_text = self.processor.apply_chat_template(msgs, tokenize=False, add_generation_prompt=False)
            prompt_text = self.processor.apply_chat_template(prompt_msgs, tokenize=False, add_generation_prompt=True)
            full_texts.append(full_text)
            prompt_texts.append(prompt_text)

            rel_imgs = rec.get("images") or []
            if rel_imgs:
                has_any_image = True
                batch_images.extend(self._load_images(rel_imgs))

        proc_kwargs: dict[str, Any] = {
            "text": full_texts,
            "return_tensors": "pt",
            "padding": True,
            "truncation": True,
            "max_length": self.max_seq_len,
        }
        prompt_kwargs: dict[str, Any] = {
            "text": prompt_texts,
            "return_tensors": "pt",
            "padding": True,
            "truncation": True,
            "max_length": self.max_seq_len,
        }
        if has_any_image:
            proc_kwargs["images"] = batch_images
            prompt_kwargs["images"] = batch_images

        model_inputs = self.processor(**proc_kwargs)
        prompt_inputs = self.processor(**prompt_kwargs)

        labels = model_inputs["input_ids"].clone()
        for i in range(labels.size(0)):
            prompt_len = int((prompt_inputs["attention_mask"][i] == 1).sum().item())
            if prompt_len < labels.size(1):
                labels[i, :prompt_len] = -100
            else:
                labels[i, :] = -100

        labels[model_inputs["attention_mask"] == 0] = -100
        if self.pad_id is not None:
            labels[labels == self.pad_id] = -100
        for tid in self.special_img_ids:
            labels[labels == tid] = -100

        model_inputs["labels"] = labels
        return model_inputs


def collect_target_linear_names(model: torch.nn.Module, include_projector: bool = True) -> list[str]:
    """Return exact module names for language-model linear projections (+ multimodal projector by default)."""
    candidate_leafs = {"q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"}
    matched: list[str] = []
    proj_count = 0
    for name, module in model.named_modules():
        if not isinstance(module, torch.nn.Linear):
            continue
        low = name.lower()
        is_proj = any(k in low for k in ("projector", "mm_proj", "multi_modal"))
        if is_proj:
            if include_projector:
                matched.append(name)
                proj_count += 1
            continue
        if any(k in low for k in ("vision", "visual", "vit", "siglip", "perception")):
            continue
        leaf = name.rsplit(".", 1)[-1]
        if leaf in candidate_leafs:
            matched.append(name)
    print(f"[LoRA Targets] matched={len(matched)} linear modules (multimodal_projector_layers={proj_count})")
    return sorted(set(matched))


def main() -> None:
    ap = argparse.ArgumentParser(description="Stage 1 High-Capacity BF16 LoRA SFT on Colab RTX PRO 6000 (96GB).")
    ap.add_argument("--data-dir", type=Path, required=True, help="Path to wildsbound_mc3d/data directory")
    ap.add_argument("--output-dir", type=Path, default=Path("/content/outputs/mc3d-sft-r64"))
    ap.add_argument("--model-repo", type=str, default=DEFAULT_BASE_REPO)
    ap.add_argument("--subfolder", type=str, default=DEFAULT_SUBFOLDER)
    ap.add_argument("--model-cache", type=Path, default=Path("/content/hf_models"))
    ap.add_argument("--max-seq-len", type=int, default=16384)
    ap.add_argument("--epochs", type=float, default=3.0)
    ap.add_argument("--lr", type=float, default=3e-5)
    ap.add_argument("--lora-r", type=int, default=64)
    ap.add_argument("--lora-alpha", type=int, default=128)
    ap.add_argument("--lora-dropout", type=float, default=0.05)
    ap.add_argument("--grad-accum", type=int, default=16)
    ap.add_argument("--freeze-projector", action="store_true", help="Freeze multimodal projector (default: trainable LoRA)")
    ap.add_argument("--save-merged-bf16", action="store_true", help="Also export merge_and_unload() BF16 checkpoint for .basalt repacking")
    ap.add_argument("--max-train-samples", type=int, default=0)
    ap.add_argument("--seed", type=int, default=20261230)
    args = ap.parse_args()

    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    bf16_path = ensure_local_bf16_model(args.model_repo, args.subfolder, args.model_cache)
    print(f"[Load] Loading processor & BF16 model from {bf16_path} ...")
    processor = AutoProcessor.from_pretrained(str(bf16_path), trust_remote_code=True)
    model = AutoModelForImageTextToText.from_pretrained(
        str(bf16_path),
        torch_dtype=torch.bfloat16,
        device_map={"": 0},
        attn_implementation="sdpa",
        trust_remote_code=True,
    )
    model.config.use_cache = False

    for p in model.parameters():
        p.requires_grad = False

    target_modules = collect_target_linear_names(model, include_projector=not args.freeze_projector)
    if not target_modules:
        raise RuntimeError("No target linear modules matched for LoRA.")

    lora_cfg = LoraConfig(
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=target_modules,
    )
    model = get_peft_model(model, lora_cfg)
    model.enable_input_require_grads()
    model.print_trainable_parameters()

    train_ds = WildsboundMultimodalDataset(
        args.data_dir / "train_sft.jsonl",
        args.data_dir,
        max_samples=args.max_train_samples or None,
    )
    val_ds = WildsboundMultimodalDataset(args.data_dir / "val_sft.jsonl", args.data_dir)
    print(f"[Data] train={len(train_ds)} val={len(val_ds)} max_seq_len={args.max_seq_len}")

    collator = AssistantOnlyMultimodalCollator(processor, args.data_dir, max_seq_len=args.max_seq_len)

    training_args = TrainingArguments(
        output_dir=str(args.output_dir),
        num_train_epochs=args.epochs,
        per_device_train_batch_size=1,
        per_device_eval_batch_size=1,
        gradient_accumulation_steps=args.grad_accum,
        learning_rate=args.lr,
        lr_scheduler_type="cosine",
        warmup_ratio=0.05,
        weight_decay=0.01,
        max_grad_norm=1.0,
        bf16=True,
        fp16=False,
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        optim="adamw_torch_fused",
        logging_steps=5,
        eval_strategy="epoch",
        save_strategy="epoch",
        save_total_limit=4,
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        greater_is_better=False,
        remove_unused_columns=False,
        dataloader_num_workers=2,
        report_to="none",
        seed=args.seed,
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        data_collator=collator,
    )

    trainer.train()

    final_dir = args.output_dir / "final_adapter"
    final_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(final_dir), safe_serialization=True)
    processor.save_pretrained(str(final_dir))
    print(f"[Done] Saved Stage 1 PEFT adapter -> {final_dir}")

    if args.save_merged_bf16:
        merged_dir = args.output_dir / "merged_bf16"
        merged_dir.mkdir(parents=True, exist_ok=True)
        print(f"[Merge] Merging LoRA into BF16 weights -> {merged_dir} ...")
        merged = model.merge_and_unload()
        merged.save_pretrained(str(merged_dir), safe_serialization=True, max_shard_size="5GB")
        processor.save_pretrained(str(merged_dir))
        print(f"[Done] Saved merged BF16 model -> {merged_dir}")


if __name__ == "__main__":
    main()
