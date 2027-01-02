#!/usr/bin/env python3
"""Stage 1 High-Capacity Multimodal BF16 LoRA SFT for Colab RTX PRO 6000 Blackwell (96GB).

v4.1 Q6 Specialized Art Model Configuration (toward GPT-6.3-Astra x Opus 5.5):
  - Base: nerkyor/Muse-Glimmer-1.5-30B-Coder393-EfficientThink (subfolder="BF16")
  - Precision: Native BF16 (no 4-bit QLoRA quantization noise on 96GB VRAM)
  - Trainable modules: Top-6 Vision Tower blocks (LoRA r=16, alpha=32) + trainable Multimodal
    Projector + all Language Backbone linear layers (LoRA r=64, lora_alpha=128, lr=2e-5, 2 epochs)
  - Sequence length: 20,480 with per-turn token alignment checks
  - Exports BOTH PEFT adapter (`final_adapter/`) AND optional merged BF16 (`merged_bf16/`)
    ready for `.basalt` re-quantization or downstream DFlash-2 re-tuning.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import random
import re
from collections import defaultdict
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint as grad_checkpoint
from huggingface_hub import snapshot_download
from peft import LoraConfig, get_peft_model
from PIL import Image
from torch.utils.data import DataLoader, Dataset, Sampler
from transformers import (
    AutoModelForImageTextToText,
    AutoProcessor,
    Trainer,
    TrainingArguments,
)

DEFAULT_BASE_REPO = "nerkyor/Muse-Glimmer-1.5-30B-Coder393-EfficientThink"
DEFAULT_SUBFOLDER = "BF16"


def verify_manifest(data_dir: Path, manifest_path: Path) -> None:
    """Verify files.<filename>.{sha256,count} or parallel sha256/counts maps.

    Paths are relative to data/ (an optional data/ prefix is accepted).
    Both SFT splits are mandatory. Verify every other declared file as well.
    """
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    versions = [manifest[k] for k in ("version", "version_tag") if k in manifest]
    allowed_versions = ("v4_1", "v4.1", "4.1", "4_1", "v4_2", "v4.2", "4.2", "4_2", "v4_3", "v4.3", "4.3", "4_3", "v4_4", "v4.4", "4.4", "4_4")
    if not versions or any(v not in allowed_versions for v in versions):
        raise ValueError(f"{manifest_path}: expected v4.1..v4.4, found {versions}")
    files = manifest.get("files", {})
    hashes = manifest.get("sha256", {})
    counts = manifest.get("counts", {})
    if not all(isinstance(m, dict) for m in (files, hashes, counts)):
        raise ValueError(f"{manifest_path}: expected files, sha256 and counts to be mappings")
    verified = set()
    for name in sorted(set(files) | set(hashes)):
        rel = name.removeprefix("data/")
        path = (data_dir / rel).resolve()
        if not path.is_relative_to(data_dir.resolve()) or rel in verified:
            raise ValueError(f"Invalid or duplicate manifest path: {name}")
        entry = files.get(name, {})
        if not isinstance(entry, dict):
            raise ValueError(f"{name}: expected a manifest object with sha256 and count")
        expected_hash = entry.get("sha256", hashes.get(name))
        digest = hashlib.sha256()
        count = 0
        with path.open("rb") as stream:
            for line in stream:
                digest.update(line)
                if path.suffix == ".jsonl" and line.strip():
                    count += 1
        if digest.hexdigest() != expected_hash:
            raise ValueError(f"{name}: missing or incorrect manifest SHA-256")
        if path.suffix == ".jsonl":
            expected = counts.get(name, counts.get(path.stem))
            for field in ("count", "rows", "records"):
                if field in entry:
                    expected = entry[field]
                    break
            if type(expected) is not int or count != expected:
                raise ValueError(f"{name}: expected {expected!r} records, found {count}")
        verified.add(rel)
    missing = {"train_sft.jsonl", "val_sft.jsonl"} - verified
    if missing:
        raise ValueError(f"{manifest_path}: missing manifest entries for {sorted(missing)}")
    print(f"[Manifest] Verified {versions[0]} SHA-256 and JSONL counts for {len(verified)} files")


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
    """Normalize content blocks while strictly preserving Muse-Glimmer native fields
    such as `reasoning_content`, `recipient`, `tool_calls`, `name`, and `tool_call_id`."""
    norm: list[dict[str, Any]] = []
    for m in messages:
        nm: dict[str, Any] = {}
        for k, v in m.items():
            if k == "content":
                if isinstance(v, str):
                    nm["content"] = [{"type": "text", "text": v}]
                else:
                    nm["content"] = v
            else:
                nm[k] = v
        norm.append(nm)
    return norm


def _count_image_placeholders(messages: list[dict[str, Any]]) -> int:
    cnt = 0
    for m in messages:
        c = m.get("content")
        if isinstance(c, list):
            cnt += sum(1 for blk in c if isinstance(blk, dict) and blk.get("type") in ("image", "input_image", "image_url"))
    return cnt


def _apply_chat_template_safe(
    processor: Any,
    msgs: list[dict[str, Any]],
    *,
    add_generation_prompt: bool,
    reasoning_effort: str = "medium",
) -> str:
    try:
        return processor.apply_chat_template(
            msgs,
            tokenize=False,
            add_generation_prompt=add_generation_prompt,
            reasoning_effort=reasoning_effort,
        )
    except TypeError:
        return processor.apply_chat_template(
            msgs,
            tokenize=False,
            add_generation_prompt=add_generation_prompt,
        )


def aligned_prefix_length(
    prefix_ids: list[int], full_ids: list[int], tokenizer: Any, *, context: str,
) -> int:
    """Return the exact shared token count. A token straddling the boundary
    belongs to the following span. Never search for a later repeated prompt."""
    n = min(len(prefix_ids), len(full_ids))
    if n == 0:
        raise ValueError(f"{context}: empty prefix or full sequence")
    if prefix_ids[:n] == full_ids[:n]:
        return n  # Includes right truncation inside the prefix (empty response).
    if n == len(prefix_ids) and n > 1 and prefix_ids[:-1] == full_ids[:n - 1]:
        # Require positive evidence of a one-token BPE merge, not arbitrary drift.
        edge = tokenizer.decode(prefix_ids[-1:], clean_up_tokenization_spaces=False)
        merged = tokenizer.decode(full_ids[n - 1:n], clean_up_tokenization_spaces=False)
        if edge and "\ufffd" not in edge and merged.startswith(edge) and len(merged) > len(edge):
            return n - 1
    raise ValueError(f"{context}: prefix token mismatch (prefix={len(prefix_ids)}, full={len(full_ids)})")


class AssistantOnlyMultimodalCollator:
    """Tokenize single- or multi-turn multimodal chats with native Muse-Glimmer `reasoning_content`,
    masking ALL non-assistant turns, padding, and vision tokens to -100 while supervising every
    assistant turn (`to=self` reasoning + `to=user` response)."""

    def __init__(
        self,
        processor: Any,
        data_root: Path,
        max_seq_len: int = 20480,
        reasoning_effort: str = "medium",
    ) -> None:
        self.processor = processor
        self.tokenizer = processor.tokenizer if hasattr(processor, "tokenizer") else processor
        self.data_root = data_root
        self.max_seq_len = max_seq_len
        self.reasoning_effort = reasoning_effort
        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token_id = self.tokenizer.eos_token_id

        self.special_img_ids: set[int] = set()
        for tok in (
            "<image>", "<|image|>", "<|patch|>", "<|image_start|>", "<|image_end|>",
            "<|video|>", "<|vid_start|>", "<|vid_end|>", "<|vid_frame_separator|>",
            "<image_soft_token>", "<|image_pad|>", "<start_of_image>", "<end_of_image>",
        ):
            tid = self.tokenizer.convert_tokens_to_ids(tok)
            if isinstance(tid, int) and tid >= 0 and tid not in (self.tokenizer.unk_token_id, self.tokenizer.eos_token_id):
                self.special_img_ids.add(tid)

    def _load_images(self, rel_paths: list[str], max_side: int = 1600) -> list[Image.Image]:
        imgs: list[Image.Image] = []
        for rel in rel_paths:
            with Image.open(self.data_root / rel) as im:
                rgb = im.convert("RGB")
                if max_side > 0 and max(rgb.size) > max_side:
                    scale = max_side / float(max(rgb.size))
                    nw = max(1, int(round(rgb.size[0] * scale)))
                    nh = max(1, int(round(rgb.size[1] * scale)))
                    rgb = rgb.resize((nw, nh), Image.Resampling.LANCZOS)
                imgs.append(rgb)
        return imgs

    def _encoded_ids(self, text: str, imgs: list[Image.Image]) -> list[int]:
        kw: dict[str, Any] = {
            "text": [text],
            "return_tensors": "pt",
            "padding": False,
            "truncation": False,
        }
        if imgs:
            kw["images"] = imgs
        enc = self.processor(**kw)
        return enc["input_ids"][0].tolist()

    def _count_special_img_tokens(self, ids: torch.Tensor) -> int:
        if not self.special_img_ids:
            return 0
        mask = torch.zeros_like(ids, dtype=torch.bool)
        for tid in self.special_img_ids:
            mask |= (ids == tid)
        return int(mask.sum().item())

    def _encode_sample_safely(
        self, msgs: list[dict[str, Any]], loaded: list[Image.Image], rec_id: Any
    ) -> tuple[dict[str, torch.Tensor], list[dict[str, Any]], list[Image.Image], str]:
        """Encode a single sample without ever slicing through an image placeholder.

        If a multi-turn sample exceeds `max_seq_len` and has image placeholders after
        `max_seq_len`, drop trailing turns (keeping at least the first assistant turn)
        until all remaining images fit strictly before `max_seq_len`, then right-slice
        only sequence-dimension tensors while keeping `pixel_values`/`image_grid_thw`
        1-to-1 aligned with the surviving image tokens.
        """
        cur_msgs = list(msgs)
        cur_imgs = list(loaded)

        while True:
            full_text = _apply_chat_template_safe(
                self.processor, cur_msgs, add_generation_prompt=False, reasoning_effort=self.reasoning_effort
            )
            kw: dict[str, Any] = {
                "text": [full_text],
                "return_tensors": "pt",
                "padding": False,
                "truncation": False,
            }
            if cur_imgs:
                kw["images"] = cur_imgs
            enc = dict(self.processor(**kw))
            seq_len = int(enc["input_ids"].shape[1])
            if seq_len <= self.max_seq_len:
                return enc, cur_msgs, cur_imgs, full_text

            if cur_imgs:
                total_img_toks = self._count_special_img_tokens(enc["input_ids"][0])
                kept_img_toks = self._count_special_img_tokens(enc["input_ids"][0, :self.max_seq_len])
                if kept_img_toks < total_img_toks:
                    # Drop the trailing turn(s) back to the previous assistant turn so no image is split
                    asst_positions = [j for j, m in enumerate(cur_msgs) if m.get("role") == "assistant"]
                    if len(asst_positions) >= 2:
                        cut_to = asst_positions[-2] + 1
                        cur_msgs = cur_msgs[:cut_to]
                        cur_imgs = cur_imgs[:_count_image_placeholders(cur_msgs)]
                        continue
                    raise ValueError(
                        f"{rec_id}: image tokens ({kept_img_toks}/{total_img_toks}) cannot fit in max_seq_len={self.max_seq_len}"
                    )

            # All image tokens (if any) lie strictly within [:max_seq_len]; safe to right-slice sequence tensors.
            for k, v in list(enc.items()):
                if isinstance(v, torch.Tensor) and v.ndim >= 2 and v.shape[1] == seq_len and k not in ("pixel_values", "image_grid_thw"):
                    enc[k] = v[:, :self.max_seq_len]
            return enc, cur_msgs, cur_imgs, full_text

    def __call__(self, batch: list[dict[str, Any]]) -> dict[str, torch.Tensor]:
        encoded_samples: list[dict[str, torch.Tensor]] = []
        full_texts: list[str] = []
        per_sample_msgs: list[list[dict[str, Any]]] = []
        per_sample_imgs: list[list[Image.Image]] = []

        for idx, rec in enumerate(batch):
            rec_id = rec.get("id", idx)
            msgs = _normalize_messages_for_processor(rec["messages"])
            rel_imgs = rec.get("images") or []
            loaded = self._load_images(rel_imgs) if rel_imgs else []
            enc, cur_msgs, cur_imgs, full_text = self._encode_sample_safely(msgs, loaded, rec_id)
            encoded_samples.append(enc)
            full_texts.append(full_text)
            per_sample_msgs.append(cur_msgs)
            per_sample_imgs.append(cur_imgs)

        if len(encoded_samples) == 1:
            model_inputs = dict(encoded_samples[0])
        else:
            max_len = max(int(e["input_ids"].shape[1]) for e in encoded_samples)
            pad_id = int(self.tokenizer.pad_token_id)
            padded_ids = []
            padded_mask = []
            pv_list = []
            grid_list = []
            for e in encoded_samples:
                cur_len = int(e["input_ids"].shape[1])
                pad_n = max_len - cur_len
                if pad_n > 0:
                    padded_ids.append(F.pad(e["input_ids"], (0, pad_n), value=pad_id))
                    padded_mask.append(F.pad(e["attention_mask"], (0, pad_n), value=0))
                else:
                    padded_ids.append(e["input_ids"])
                    padded_mask.append(e["attention_mask"])
                if "pixel_values" in e:
                    pv_list.append(e["pixel_values"])
                if "image_grid_thw" in e:
                    grid_list.append(e["image_grid_thw"])
            model_inputs = {
                "input_ids": torch.cat(padded_ids, dim=0),
                "attention_mask": torch.cat(padded_mask, dim=0),
            }
            if pv_list:
                model_inputs["pixel_values"] = torch.cat(pv_list, dim=0)
            if grid_list:
                model_inputs["image_grid_thw"] = torch.cat(grid_list, dim=0)

        input_ids = model_inputs["input_ids"]
        attn_mask = model_inputs["attention_mask"]
        labels = torch.full_like(input_ids, -100)

        # Supervise EVERY assistant turn (including native `to=self` reasoning_content + `to=user` content)
        for i, msgs in enumerate(per_sample_msgs):
            sample_imgs = per_sample_imgs[i]
            seq_len = int(attn_mask[i].sum().item())
            rec_id = batch[i].get("id", i)
            if not seq_len:
                raise ValueError(f"{rec_id}: empty sequence, zero supervised tokens")
            # Handle left-padding or right-padding gracefully
            if attn_mask[i, 0].item() == 0:
                offset = int((attn_mask[i] == 0).sum().item())
            else:
                offset = 0

            full_ids = input_ids[i, offset:offset + seq_len].tolist()
            asst_indices = [j for j, m in enumerate(msgs) if m.get("role") == "assistant"]
            if not asst_indices:
                raise ValueError(f"{rec_id}: no assistant turns to supervise")
            supervised_turns = 0
            for j in asst_indices:
                prefix_msgs = msgs[:j]
                through_msgs = msgs[: j + 1]
                n_img_prefix = _count_image_placeholders(prefix_msgs)
                n_img_through = _count_image_placeholders(through_msgs)
                p_text = _apply_chat_template_safe(
                    self.processor, prefix_msgs, add_generation_prompt=True, reasoning_effort=self.reasoning_effort
                )
                t_text = _apply_chat_template_safe(
                    self.processor, through_msgs, add_generation_prompt=False, reasoning_effort=self.reasoning_effort
                )
                context = f"{rec_id} assistant turn {j}"
                if not t_text.startswith(p_text) or not full_texts[i].startswith(t_text):
                    raise ValueError(f"{context}: chat template prefix mismatch")
                start_rel = aligned_prefix_length(
                    self._encoded_ids(p_text, sample_imgs[:n_img_prefix]), full_ids,
                    self.tokenizer, context=context,
                )
                if start_rel >= seq_len:
                    continue
                end_rel = seq_len if t_text == full_texts[i] else aligned_prefix_length(
                    self._encoded_ids(t_text, sample_imgs[:n_img_through]), full_ids,
                    self.tokenizer, context=f"{context} end",
                )
                start_rel = max(1, start_rel)  # Causal shift needs a preceding token.
                if not any(t not in self.special_img_ids for t in full_ids[start_rel:end_rel]):
                    continue
                span = slice(offset + start_rel, offset + end_rel)
                labels[i, span] = input_ids[i, span]
                supervised_turns += 1
            if supervised_turns == 0:
                raise ValueError(f"{rec_id}: zero supervised tokens (max_seq_len={self.max_seq_len})")

        # A real assistant EOS may have the same ID as padding.
        labels[attn_mask == 0] = -100
        for tid in self.special_img_ids:
            labels[labels == tid] = -100

        model_inputs["labels"] = labels
        return model_inputs


def _unwrap_causal_vlm(model: torch.nn.Module) -> torch.nn.Module:
    """Unwrap DDP/Accelerate/PEFT wrappers to reach MuseGlimmerForConditionalGeneration
    while keeping in-place LoRA adapters active (and honoring `disable_adapter()`)."""
    m = model
    while hasattr(m, "module"):
        m = m.module
    if hasattr(m, "get_base_model"):
        m = m.get_base_model()
    return m


def _get_logit_caps(base: torch.nn.Module) -> tuple[float | None, float | None]:
    text_cfg = getattr(base.config, "text_config", base.config)
    return (
        getattr(text_cfg, "output_multiplier", None),
        getattr(text_cfg, "final_logit_softcapping", None),
    )


def chunked_lm_nll_sum(
    model: torch.nn.Module,
    backbone_inputs: dict[str, Any],
    labels: torch.Tensor,
    *,
    chunk_size: int = 512,
) -> tuple[torch.Tensor, int]:
    """Exact Muse-Glimmer `lm_head` + `output_multiplier`/`final_logit_softcapping` + FP32 NLL
    computed in checkpointed 512-token chunks strictly over supervised (`labels != -100`) tokens.
    Cuts 262K-vocab logits VRAM from ~48 GB to <1.5 GB at 16K context with zero approximation."""
    base = _unwrap_causal_vlm(model)
    out_mult, softcap = _get_logit_caps(base)
    clean_inputs = {k: v for k, v in backbone_inputs.items() if k not in ("labels", "num_items_in_batch", "logits_to_keep")}
    outputs = base.model(**clean_inputs, use_cache=False)
    hidden = outputs.last_hidden_state

    shift_hidden = hidden[:, :-1, :].reshape(-1, hidden.size(-1))
    shift_labels = labels[:, 1:].reshape(-1)
    valid_mask = shift_labels != -100
    valid_h = shift_hidden[valid_mask]
    valid_t = shift_labels[valid_mask]
    n_valid = int(valid_t.numel())
    if n_valid == 0:
        return hidden.sum() * 0.0, 0

    def _chunk_nll(h_c: torch.Tensor, t_c: torch.Tensor) -> torch.Tensor:
        logits = base.lm_head(h_c)
        if out_mult is not None:
            logits = logits * out_mult
        if softcap is not None:
            logits = torch.tanh(logits / softcap) * softcap
        return F.cross_entropy(logits.float(), t_c, reduction="sum")

    use_ckpt = torch.is_grad_enabled() and valid_h.requires_grad
    nll_sum: torch.Tensor | None = None
    for s in range(0, n_valid, chunk_size):
        hc = valid_h[s : s + chunk_size]
        tc = valid_t[s : s + chunk_size]
        c_loss = grad_checkpoint(_chunk_nll, hc, tc, use_reentrant=False) if use_ckpt else _chunk_nll(hc, tc)
        nll_sum = c_loss if nll_sum is None else (nll_sum + c_loss)
    assert nll_sum is not None
    return nll_sum, n_valid


def chunked_completion_logprobs(
    model: torch.nn.Module,
    full_ids: torch.Tensor,
    prompt_len: int,
    *,
    chunk_size: int = 512,
) -> torch.Tensor:
    """Exact per-token log-probabilities for completion span `[prompt_len:]` in checkpointed chunks."""
    base = _unwrap_causal_vlm(model)
    out_mult, softcap = _get_logit_caps(base)
    outputs = base.model(input_ids=full_ids.unsqueeze(0), use_cache=False)
    comp_h = outputs.last_hidden_state[0, prompt_len - 1 : -1, :]
    comp_t = full_ids[prompt_len:]
    n_tok = int(comp_t.numel())
    if n_tok == 0:
        return torch.empty(0, device=full_ids.device, dtype=torch.float32)

    def _chunk_logp(h_c: torch.Tensor, t_c: torch.Tensor) -> torch.Tensor:
        logits = base.lm_head(h_c)
        if out_mult is not None:
            logits = logits * out_mult
        if softcap is not None:
            logits = torch.tanh(logits / softcap) * softcap
        return -F.cross_entropy(logits.float(), t_c, reduction="none")

    use_ckpt = torch.is_grad_enabled() and comp_h.requires_grad
    parts: list[torch.Tensor] = []
    for s in range(0, n_tok, chunk_size):
        hc = comp_h[s : s + chunk_size]
        tc = comp_t[s : s + chunk_size]
        parts.append(grad_checkpoint(_chunk_logp, hc, tc, use_reentrant=False) if use_ckpt else _chunk_logp(hc, tc))
    return torch.cat(parts, dim=0)


class EpochSampler(Sampler):
    """Draw a full epoch with replacement or interleave shuffled tracks once each."""

    def __init__(self, records: list[dict[str, Any]], mode: str, seed: int, use_weights: bool) -> None:
        self.mode = mode
        self.seed = seed
        self.epoch = 0
        use_weights = use_weights and mode == "weighted_replace"
        self.weights = [float(r.get("sample_weight", 1.0)) if use_weights else 1.0 for r in records]
        if not any(self.weights) or any(w < 0 or not math.isfinite(w) for w in self.weights):
            raise ValueError("Need finite nonnegative sample weights with a positive total")
        self.tracks: dict[str, list[int]] = defaultdict(list)
        for idx, rec in enumerate(records):
            self.tracks[rec.get("track", "other")].append(idx)

    def __len__(self) -> int:
        return len(self.weights)

    def set_epoch(self, epoch: int) -> None:
        self.epoch = epoch

    def __iter__(self):
        rng = random.Random(self.seed + self.epoch)
        if self.mode == "weighted_replace":
            order = rng.choices(range(len(self)), weights=self.weights, k=len(self))
        else:
            # One draw per record, with a random offset per stratum to avoid fixed ties.
            slots = []
            for indices in self.tracks.values():
                shuffled = rng.sample(indices, len(indices))
                phase = rng.random()
                slots.extend(((i + phase) / len(indices), idx) for i, idx in enumerate(shuffled))
            order = [idx for _, idx in sorted(slots)]
        unique = len(set(order))
        print(f"[Sampling] epoch={self.epoch + 1} mode={self.mode} draws={len(order)} "
              f"unique={unique}/{len(self)} coverage={unique / len(self):.2%} repeats={len(order) - unique}")
        self.epoch += 1
        return iter(order)


class WeightedMultimodalTrainer(Trainer):
    """Use chunked exact cross-entropy and a reproducible per-epoch sampler."""

    def __init__(self, *args: Any, epoch_sampler: EpochSampler, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.epoch_sampler = epoch_sampler

    def compute_loss(
        self,
        model: torch.nn.Module,
        inputs: dict[str, Any],
        return_outputs: bool = False,
        num_items_in_batch: torch.Tensor | int | None = None,
    ) -> torch.Tensor | tuple[torch.Tensor, Any]:
        labels = inputs["labels"]
        nll_sum, n_valid = chunked_lm_nll_sum(model, inputs, labels, chunk_size=512)
        if n_valid == 0:
            raise ValueError("SFT batch has zero supervised tokens after causal shift. Check alignment and truncation.")
        if num_items_in_batch is not None:
            self.loss_is_scaled_for_ga = True
            denom = (
                num_items_in_batch.to(device=nll_sum.device, dtype=nll_sum.dtype)
                if isinstance(num_items_in_batch, torch.Tensor)
                else float(num_items_in_batch)
            )
            loss = nll_sum / denom
        else:
            self.loss_is_scaled_for_ga = False
            loss = nll_sum / float(n_valid)
        return (loss, {"loss": loss}) if return_outputs else loss

    def get_train_dataloader(self) -> DataLoader:
        return self.accelerator.prepare(
            DataLoader(
                self.train_dataset,
                batch_size=self.args.per_device_train_batch_size,
                sampler=self.epoch_sampler,
                collate_fn=self.data_collator,
                num_workers=self.args.dataloader_num_workers,
                pin_memory=self.args.dataloader_pin_memory,
            )
        )


def collect_target_linear_names(
    model: torch.nn.Module,
    include_projector: bool = True,
    vision_lora_top_k: int = 6,
) -> tuple[list[str], list[str]]:
    """Return (all_target_linear_names, vision_top_k_linear_names).

    Why top-K Vision Tower LoRA matters for MC pixel-art & 3D render forensics:
      Pretrained ViTs blur 1px pixel-art cluster edges, Z-fighting diamonds, UV seams,
      and LabPBR metallic/roughness artifacts. Unfreezing ONLY the top K vision blocks
      (default: top-6 with r=16) alongside r=64 on the Multimodal Projector & LLM
      backbone targets high-level visual discrimination.
    """
    candidate_leafs = {"q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj", "fc1", "fc2", "out_proj", "qkv", "proj"}
    lm_leafs = {"q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"}
    matched: list[str] = []
    proj_count = 0
    vision_by_layer: dict[int, list[str]] = {}
    layer_idx_re = re.compile(r"\.(?:layers|blocks|encoder\.layers)\.(\d+)\.")

    for name, module in model.named_modules():
        if not isinstance(module, torch.nn.Linear):
            continue
        low = name.lower()
        is_proj = any(k in low for k in ("vision_adapter", "vision_projection", "projector", "mm_proj", "multi_modal"))
        if is_proj:
            if include_projector:
                matched.append(name)
                proj_count += 1
            continue
        if any(k in low for k in ("vision", "visual", "vit", "siglip", "perception")):
            leaf = name.rsplit(".", 1)[-1]
            m = layer_idx_re.search(name)
            if vision_lora_top_k > 0 and m and leaf in candidate_leafs:
                vision_by_layer.setdefault(int(m.group(1)), []).append(name)
            continue
        leaf = name.rsplit(".", 1)[-1]
        if leaf in lm_leafs:
            matched.append(name)

    vision_targets: list[str] = []
    if vision_lora_top_k > 0 and vision_by_layer:
        top_layers = sorted(vision_by_layer.keys())[-vision_lora_top_k:]
        for idx in top_layers:
            vision_targets.extend(vision_by_layer[idx])
        matched.extend(vision_targets)

    print(
        f"[LoRA Targets] total={len(set(matched))} "
        f"(multimodal_projector={proj_count}, vision_top_{vision_lora_top_k}={len(vision_targets)})"
    )
    return sorted(set(matched)), sorted(set(vision_targets))


def _estimate_record_tokens(rec: dict[str, Any]) -> int:
    """Conservative CPU-only token length estimate before loading the 60GB BF16 checkpoint.
    Combines ASCII/code density (~0.29 tok/char), CJK/non-ASCII density (~0.68 tok/char),
    vision soft-token budget (~264 tok/image), and per-turn chat template framing."""
    ascii_chars = 0
    non_ascii_chars = 0
    msgs = rec.get("messages") or []
    for m in msgs:
        parts: list[str] = []
        rc = m.get("reasoning_content")
        if isinstance(rc, str) and rc:
            parts.append(rc)
        content = m.get("content")
        if isinstance(content, str):
            parts.append(content)
        elif isinstance(content, list):
            for blk in content:
                if isinstance(blk, dict) and isinstance(blk.get("text"), str):
                    parts.append(blk["text"])
        tc = m.get("tool_calls")
        if tc:
            parts.append(json.dumps(tc, ensure_ascii=False))
        for txt in parts:
            n_ascii = sum(1 for ch in txt if ord(ch) < 128)
            ascii_chars += n_ascii
            non_ascii_chars += len(txt) - n_ascii
    n_imgs = len([rel for rel in (rec.get("images") or []) if rel])
    return int(ascii_chars * 0.29 + non_ascii_chars * 0.68 + n_imgs * 264 + len(msgs) * 18 + 32)


def main() -> None:
    ap = argparse.ArgumentParser(description="Stage 1 High-Capacity BF16 LoRA SFT on Colab RTX PRO 6000 (96GB).")
    ap.add_argument("--data-dir", type=Path, required=True, help="Path to wildsbound_mc3d/data directory")
    ap.add_argument("--manifest-json", type=Path, help="Require this manifest (default: auto-check dataset_manifest_v4_2.json then v4_1 in data-dir)")
    ap.add_argument("--output-dir", type=Path, default=Path("/content/outputs/mc3d-sft-r64"))
    ap.add_argument("--model-repo", type=str, default=DEFAULT_BASE_REPO)
    ap.add_argument("--subfolder", type=str, default=DEFAULT_SUBFOLDER)
    ap.add_argument("--model-cache", type=Path, default=Path("/content/hf_models"))
    ap.add_argument("--max-seq-len", type=int, default=20480)
    ap.add_argument("--epochs", type=float, default=2.0)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--lora-r", type=int, default=64)
    ap.add_argument("--lora-alpha", type=int, default=128)
    ap.add_argument("--lora-dropout", type=float, default=0.05)
    ap.add_argument("--vision-lora-top-k", type=int, default=6, help="Unfreeze top-K Vision Tower blocks via lightweight LoRA (0 to freeze all)")
    ap.add_argument("--vision-lora-r", type=int, default=16, help="LoRA rank for top-K Vision Tower blocks")
    ap.add_argument("--grad-accum", type=int, default=16)
    ap.add_argument("--freeze-projector", action="store_true", help="Freeze multimodal projector (default: trainable LoRA)")
    ap.add_argument("--save-merged-bf16", action="store_true", help="Also export merge_and_unload() BF16 checkpoint for .basalt repacking")
    ap.add_argument("--max-train-samples", type=int, default=0)
    ap.add_argument("--reasoning-effort", type=str, default="medium", choices=["low", "medium", "high", "xhigh"])
    ap.add_argument("--sampling-mode", choices=["stratified_no_replace", "weighted_replace"], default="weighted_replace",
                    help="Interleave tracks once per record, or sample with replacement using sample_weight")
    ap.add_argument("--disable-sample-weights", action="store_true", help="Use uniform weights in weighted_replace mode")
    ap.add_argument("--seed", type=int, default=20261230)
    args = ap.parse_args()

    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    # Fail-fast dataset & image pre-flight BEFORE downloading 60GB BF16 weights
    if args.manifest_json is not None:
        manifest = args.manifest_json
    elif (args.data_dir / "dataset_manifest_v4_2.json").exists():
        manifest = args.data_dir / "dataset_manifest_v4_2.json"
    else:
        manifest = args.data_dir / "dataset_manifest_v4_1.json"
    if args.manifest_json is not None or manifest.exists():
        verify_manifest(args.data_dir, manifest)
    else:
        print(f"[PreFlight][WARN] No {manifest}, dataset version and hashes unverified")
    train_ds = WildsboundMultimodalDataset(
        args.data_dir / "train_sft.jsonl",
        args.data_dir,
        max_samples=args.max_train_samples or None,
    )
    val_ds = WildsboundMultimodalDataset(args.data_dir / "val_sft.jsonl", args.data_dir)
    missing_imgs = 0
    train_mm_cnt = 0
    val_mm_cnt = 0
    rc_cnt = 0
    max_est_toks = 0
    risk_warn_threshold = int(args.max_seq_len * 0.92)
    risk_records: list[tuple[int, str, str]] = []
    over_limit_records: list[tuple[int, str, str]] = []

    for split_name, records in (("train", train_ds.records), ("val", val_ds.records)):
        for rec in records:
            imgs = [rel for rel in (rec.get("images") or []) if rel]
            if imgs:
                if split_name == "train":
                    train_mm_cnt += 1
                else:
                    val_mm_cnt += 1
            for rel in imgs:
                if not (args.data_dir / rel).is_file():
                    missing_imgs += 1
            if any(m.get("role") == "assistant" and m.get("reasoning_content") for m in rec.get("messages", [])):
                rc_cnt += 1
            est_toks = _estimate_record_tokens(rec)
            if est_toks > max_est_toks:
                max_est_toks = est_toks
            rec_id = str(rec.get("id", "<unknown>"))
            if est_toks > args.max_seq_len:
                over_limit_records.append((est_toks, split_name, rec_id))
            elif est_toks >= risk_warn_threshold:
                risk_records.append((est_toks, split_name, rec_id))

    if missing_imgs > 0:
        raise FileNotFoundError(f"Pre-flight FAILED: {missing_imgs} referenced PNGs missing under {args.data_dir}")

    mm_cnt = train_mm_cnt + val_mm_cnt
    n_train = len(train_ds)
    n_val = len(val_ds)
    if not n_train or not n_val or args.grad_accum < 1 or args.epochs <= 0:
        raise ValueError("Nonempty SFT splits, positive grad_accum and positive epochs are required")
    total_steps = math.ceil(math.ceil(n_train / args.grad_accum) * args.epochs)
    warmup_steps = math.ceil(0.05 * total_steps)
    sampler = EpochSampler(train_ds.records, args.sampling_mode, args.seed, not args.disable_sample_weights)
    tot_n = max(1, n_train + n_val)
    print(
        f"[PreFlight] train={n_train} ({train_mm_cnt} mm, {100.0*train_mm_cnt/max(1,n_train):.1f}%) | "
        f"val={n_val} ({val_mm_cnt} mm, {100.0*val_mm_cnt/max(1,n_val):.1f}%) | "
        f"total_multimodal={mm_cnt}/{n_train + n_val} ({100.0*mm_cnt/tot_n:.1f}%) | "
        f"reasoning_content={rc_cnt}/{n_train + n_val} ({100.0*rc_cnt/tot_n:.1f}%) | "
        f"max_est_tokens={max_est_toks} vs max_seq_len={args.max_seq_len}"
    )
    if over_limit_records or risk_records:
        flagged = sorted(over_limit_records + risk_records, reverse=True)
        preview = ", ".join(f"{sp}:{rid}(~{est} tok)" for est, sp, rid in flagged[:5])
        print(
            f"[PreFlight][WARN] {len(over_limit_records)} record(s) estimated > max_seq_len ({args.max_seq_len}) "
            f"and {len(risk_records)} record(s) within 8% headroom (>= {risk_warn_threshold} est tok). "
            f"Top candidates: {preview}"
        )

    bf16_path = ensure_local_bf16_model(args.model_repo, args.subfolder, args.model_cache)
    print(f"[Load] Loading processor & BF16 model from {bf16_path} ...")
    processor = AutoProcessor.from_pretrained(str(bf16_path), trust_remote_code=True)
    model = AutoModelForImageTextToText.from_pretrained(
        str(bf16_path),
        dtype=torch.bfloat16,
        device_map={"": 0},
        attn_implementation="sdpa",
        trust_remote_code=True,
    )
    model.config.use_cache = False

    for p in model.parameters():
        p.requires_grad = False

    target_modules, vision_targets = collect_target_linear_names(
        model,
        include_projector=not args.freeze_projector,
        vision_lora_top_k=args.vision_lora_top_k,
    )
    if not target_modules:
        raise RuntimeError("No target linear modules matched for LoRA.")

    rank_pattern = {m: args.vision_lora_r for m in vision_targets} if vision_targets else None
    alpha_pattern = {m: args.vision_lora_r * 2 for m in vision_targets} if vision_targets else None
    lora_cfg = LoraConfig(
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=target_modules,
        rank_pattern=rank_pattern,
        alpha_pattern=alpha_pattern,
    )
    model = get_peft_model(model, lora_cfg)
    model.enable_input_require_grads()
    model.print_trainable_parameters()

    collator = AssistantOnlyMultimodalCollator(
        processor,
        args.data_dir,
        max_seq_len=args.max_seq_len,
        reasoning_effort=args.reasoning_effort,
    )

    training_args = TrainingArguments(
        output_dir=str(args.output_dir),
        num_train_epochs=args.epochs,
        per_device_train_batch_size=1,
        per_device_eval_batch_size=1,
        gradient_accumulation_steps=args.grad_accum,
        learning_rate=args.lr,
        lr_scheduler_type="cosine",
        warmup_steps=warmup_steps,
        weight_decay=0.01,
        max_grad_norm=1.0,
        bf16=True,
        fp16=False,
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        optim="adamw_torch_fused",
        logging_steps=5,
        eval_strategy="epoch",
        prediction_loss_only=True,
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

    trainer = WeightedMultimodalTrainer(
        model=model,
        args=training_args,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        data_collator=collator,
        epoch_sampler=sampler,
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
