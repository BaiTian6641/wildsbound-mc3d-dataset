#!/usr/bin/env python3
"""Stage 1.5 Mixed Multimodal + Hardcase Visual/Craft DPO (RPO-Stabilized) on RTX PRO 6000 (96GB).

Starts directly from the Stage 1 SFT PEFT LoRA checkpoint on top of:
  nerkyor/Muse-Glimmer-1.5-30B-Coder393-EfficientThink (subfolder="BF16")

Why Stage 1.5 v4.1 Mixed Multimodal + Hardcase DPO is essential before Stage 2 GRPO:
  - SFT teaches target format & craft vocabulary, but does NOT strongly suppress visual
    sycophancy ("looks fine / Goodhart pass" on Z-fighting, `_ihash` digital-camo noise,
    protruding eye boxes, cement-pillar inflation, broken membranes, or plastic metallic mud).
  - Trains seamlessly on v4.1 mixed multimodal + text-only hardcase preference pairs
    (`data/train_dpo.jsonl` & `data/val_dpo.jsonl`):
      * Track G (dual-image native scene/optics/kinematics/membrane comparisons, A/B 50/50)
      * Track D & Wave-2 Anti-Camo (single/multi-view forensic visual critiques & length-debiased
        rework strategies against realistic plausible-but-flawed TA responses)
      * Track D Hardcase (`images: []` text-only geometric/UV/pivot/cutout/360-loop/Z-fighting
        engineering & `mc3d_craft` preference pairs, tokenized cleanly without empty image lists)
  - Exact Reference Policy with ZERO extra VRAM:
      Pre-computes `ref_chosen_logp` & `ref_rejected_logp` once in `eval()+no_grad()` using
      the exact Stage-1 SFT policy (`pi_ref == pi_sft`) before starting optimizer updates
      (saving ~60 GB VRAM vs a second reference copy).
  - RPO-stabilized loss:
      L = -log sigmoid(beta * ((logp_c - ref_c) - (logp_r - ref_r))) + sft_alpha * NLL_avg(chosen)
    which sharpens visual & structural discrimination while preventing chosen probability collapse.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import sys
import time
from pathlib import Path
from typing import Any

from PIL import Image

try:
    import torch
    import torch.nn.functional as F
    from train_stage1_sft_pro6000 import (
        DEFAULT_BASE_REPO,
        DEFAULT_SUBFOLDER,
        _apply_chat_template_safe,
        _normalize_messages_for_processor,
        aligned_prefix_length,
        chunked_lm_nll_sum,
        ensure_local_bf16_model,
    )
except ModuleNotFoundError:
    torch = None  # type: ignore[assignment]
    F = None  # type: ignore[assignment]
    DEFAULT_BASE_REPO = "nerkyor/Muse-Glimmer-1.5-30B-Coder393-EfficientThink"
    DEFAULT_SUBFOLDER = "BF16"


def _no_grad_decorator() -> Any:
    if torch is not None:
        return torch.no_grad()
    return lambda fn: fn


def load_dpo_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            s = line.strip()
            if s:
                rows.append(json.loads(s))
    return rows


def load_rgb_images(data_root: Path, rel_paths: list[str] | None, max_side: int = 1600) -> list[Image.Image]:
    """Load RGB PIL images for multimodal pairs; returns `[]` cleanly for text-only (`images: []`) pairs."""
    imgs: list[Image.Image] = []
    for rel in rel_paths or []:
        if not rel or not str(rel).strip():
            raise ValueError(f"Blank image path entry in DPO record: {rel_paths!r}")
        p = data_root / rel
        if not p.is_file():
            raise FileNotFoundError(f"Missing DPO image: {p}")
        with Image.open(p) as im:
            rgb = im.convert("RGB")
            if max_side > 0 and max(rgb.size) > max_side:
                scale = max_side / float(max(rgb.size))
                nw = max(1, int(round(rgb.size[0] * scale)))
                nh = max(1, int(round(rgb.size[1] * scale)))
                rgb = rgb.resize((nw, nh), Image.Resampling.LANCZOS)
            imgs.append(rgb)
    return imgs


def build_pair_inputs(
    processor: Any,
    prompt_msgs: list[dict[str, Any]],
    response_msgs: list[dict[str, Any]],
    images: list[Image.Image] | None,
    *,
    max_seq_len: int,
    reasoning_effort: str,
) -> tuple[dict[str, torch.Tensor], int]:
    """Tokenize prompt+response (with multimodal `pixel_values` when `images` is non-empty,
    or pure text when `images` is empty/None — never passing `images=[]` to processor)."""
    norm_prompt = _normalize_messages_for_processor(prompt_msgs)
    norm_full = _normalize_messages_for_processor(prompt_msgs + response_msgs)

    p_text = _apply_chat_template_safe(
        processor, norm_prompt, add_generation_prompt=True, reasoning_effort=reasoning_effort
    )
    f_text = _apply_chat_template_safe(
        processor, norm_full, add_generation_prompt=False, reasoning_effort=reasoning_effort
    )

    if not response_msgs or not f_text.startswith(p_text):
        raise ValueError("DPO: missing response or chat template prompt prefix mismatch")
    p_kw: dict[str, Any] = {
        "text": [p_text],
        "return_tensors": "pt",
        "padding": False,
        "truncation": False,
    }
    f_kw: dict[str, Any] = {
        "text": [f_text],
        "return_tensors": "pt",
        "padding": False,
        "truncation": True,
        "max_length": max_seq_len,
    }
    if images:
        p_kw["images"] = images
        f_kw["images"] = images

    p_enc = processor(**p_kw)
    f_enc = processor(**f_kw)
    full_ids = f_enc["input_ids"][0].tolist()
    prompt_len = aligned_prefix_length(
        p_enc["input_ids"][0].tolist(), full_ids, getattr(processor, "tokenizer", processor),
        context="DPO response",
    )
    if not 0 < prompt_len < len(full_ids):
        raise ValueError(f"DPO: empty prompt or zero response tokens after truncation (max_seq_len={max_seq_len})")
    return dict(f_enc), prompt_len


def completion_logp_stats(
    model: torch.nn.Module,
    model_inputs: dict[str, torch.Tensor],
    prompt_len: int,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, int]:
    """Compute (sum_logp, mean_logp, n_tokens) strictly over response tokens [prompt_len:]
    using chunked exact Muse-Glimmer `lm_head` + softcap to prevent 262K-vocab OOM."""
    moved = {
        k: (v.to(device) if isinstance(v, torch.Tensor) else v)
        for k, v in model_inputs.items()
    }
    input_ids = moved["input_ids"]
    seq_len = int(input_ids.shape[1])
    if not 0 < prompt_len < seq_len:
        raise ValueError(f"DPO: no scoreable response (prompt_len={prompt_len}, seq_len={seq_len})")

    labels = torch.full_like(input_ids, -100)
    labels[:, prompt_len:seq_len] = input_ids[:, prompt_len:seq_len]
    nll_sum, n_tok = chunked_lm_nll_sum(model, moved, labels, chunk_size=512)
    if n_tok == 0:
        raise ValueError("DPO: zero supervised response tokens after causal shift")
    sum_logp = -nll_sum
    return sum_logp, sum_logp / float(n_tok), n_tok


def rpo_dpo_loss(
    pi_c: torch.Tensor,
    pi_r: torch.Tensor,
    ref_c: torch.Tensor,
    ref_r: torch.Tensor,
    pi_c_mean: torch.Tensor,
    *,
    beta: float = 0.10,
    sft_alpha: float = 0.15,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute RPO-stabilized DPO loss and implicit reward margin."""
    margin = beta * ((pi_c - ref_c) - (pi_r - ref_r))
    dpo_term = -F.logsigmoid(margin)
    nll_term = -pi_c_mean
    return dpo_term + sft_alpha * nll_term, margin


@_no_grad_decorator()
def precompute_ref_logps(
    model: torch.nn.Module,
    processor: Any,
    records: list[dict[str, Any]],
    data_dir: Path,
    device: torch.device,
    *,
    max_seq_len: int,
    reasoning_effort: str,
    label: str,
) -> dict[str, tuple[float, float]]:
    """Cache exact Stage-1 SFT reference log-probs once before any gradient step."""
    model.eval()
    ref_map: dict[str, tuple[float, float]] = {}
    t0 = time.time()
    for idx, rec in enumerate(records, 1):
        imgs = load_rgb_images(data_dir, rec.get("images") or [])
        c_in, c_plen = build_pair_inputs(
            processor, rec["prompt"], rec["chosen"], imgs,
            max_seq_len=max_seq_len, reasoning_effort=reasoning_effort,
        )
        r_in, r_plen = build_pair_inputs(
            processor, rec["prompt"], rec["rejected"], imgs,
            max_seq_len=max_seq_len, reasoning_effort=reasoning_effort,
        )
        ref_c, _, _ = completion_logp_stats(model, c_in, c_plen, device)
        ref_r, _, _ = completion_logp_stats(model, r_in, r_plen, device)
        ref_map[rec["id"]] = (float(ref_c.item()), float(ref_r.item()))
        if idx % 25 == 0 or idx == len(records):
            print(f"[RefCache:{label}] {idx}/{len(records)} cached ({time.time() - t0:.1f}s)", flush=True)
    return ref_map


@_no_grad_decorator()
def evaluate_val_dpo(
    model: torch.nn.Module,
    processor: Any,
    val_records: list[dict[str, Any]],
    val_refs: dict[str, tuple[float, float]],
    data_dir: Path,
    device: torch.device,
    *,
    beta: float,
    sft_alpha: float,
    max_seq_len: int,
    reasoning_effort: str,
) -> dict[str, Any]:
    model.eval()
    wins = 0
    raw_wins = 0
    margins: list[float] = []
    losses: list[float] = []
    by_track: dict[str, list[int]] = {}

    for rec in val_records:
        imgs = load_rgb_images(data_dir, rec.get("images") or [])
        c_in, c_plen = build_pair_inputs(
            processor, rec["prompt"], rec["chosen"], imgs,
            max_seq_len=max_seq_len, reasoning_effort=reasoning_effort,
        )
        r_in, r_plen = build_pair_inputs(
            processor, rec["prompt"], rec["rejected"], imgs,
            max_seq_len=max_seq_len, reasoning_effort=reasoning_effort,
        )
        pi_c, pi_c_mean, _ = completion_logp_stats(model, c_in, c_plen, device)
        pi_r, pi_r_mean, _ = completion_logp_stats(model, r_in, r_plen, device)
        ref_c_val, ref_r_val = val_refs[rec["id"]]
        ref_c = torch.tensor(ref_c_val, device=device, dtype=torch.float32)
        ref_r = torch.tensor(ref_r_val, device=device, dtype=torch.float32)

        loss, margin = rpo_dpo_loss(pi_c, pi_r, ref_c, ref_r, pi_c_mean, beta=beta, sft_alpha=sft_alpha)
        m_val = float(margin.item())
        raw_ok = int(float(pi_c_mean.item()) > float(pi_r_mean.item()))
        dpo_ok = int(m_val > 0.0)
        wins += dpo_ok
        raw_wins += raw_ok
        margins.append(m_val)
        losses.append(float(loss.item()))

        tk = rec.get("track", "other")
        by_track.setdefault(tk, []).append(raw_ok)

    n = max(1, len(val_records))
    return {
        "val_pairs": len(val_records),
        "val_loss": round(sum(losses) / n, 4),
        "val_dpo_win_rate": round(wins / n, 4),
        "val_raw_norm_logp_win_rate": round(raw_wins / n, 4),
        "val_mean_margin": round(sum(margins) / n, 4),
        "by_track_raw_win_rate": {
            k: round(sum(v) / max(1, len(v)), 4) for k, v in sorted(by_track.items())
        },
    }


def response_length(messages: list[dict[str, Any]]) -> int:
    """Count answer characters in string and multimodal text blocks alike."""
    length = 0
    for message in messages:
        content = message.get("content") or ""
        if isinstance(content, str):
            length += len(content)
        else:
            length += sum(len(block.get("text", "")) for block in content if isinstance(block, dict))
    return length


def length_baseline(records: list[dict[str, Any]]) -> dict[str, Any]:
    # A tie is not a win for the strictly longer chosen answer.
    wins = sum(response_length(r["chosen"]) > response_length(r["rejected"]) for r in records)
    return {"wins": wins, "total": len(records), "accuracy": wins / len(records)}


def run_selftest(data_dir: Path, strict_length_gate: bool = False) -> None:
    """Fast CPU-only verification of v4.1 mixed multimodal + text-only DPO data, images, and RPO math."""
    train_p = data_dir / "train_dpo.jsonl"
    val_p = data_dir / "val_dpo.jsonl"
    tr = load_dpo_jsonl(train_p)
    va = load_dpo_jsonl(val_p)
    assert tr and va, f"Empty DPO files under {data_dir}"
    img_count = 0
    multimodal_pairs = 0
    text_only_pairs = 0
    for rec in tr + va:
        raw_imgs = rec.get("images") or []
        assert isinstance(raw_imgs, list), f"Expected list for images in DPO record {rec.get('id')}"
        for rel in raw_imgs:
            assert isinstance(rel, str) and rel.strip(), f"Empty image path in DPO record: {rec.get('id')}"
            assert (data_dir / rel).is_file(), f"Missing DPO image: {data_dir / rel}"
            img_count += 1
        if raw_imgs:
            multimodal_pairs += 1
        else:
            text_only_pairs += 1
        assert rec.get("prompt") and rec.get("chosen") and rec.get("rejected"), (
            f"Incomplete DPO fields in record: {rec.get('id')}"
        )
    # Verify RPO-DPO gradient direction (PyTorch autograd on GPU/CPU hosts, exact finite-diff fallback on torch-less packaging hosts)
    if torch is not None:
        pi_c = torch.tensor(-10.0, requires_grad=True)
        pi_r = torch.tensor(-10.0, requires_grad=True)
        ref_c = torch.tensor(-10.0)
        ref_r = torch.tensor(-10.0)
        loss_t, margin_t = rpo_dpo_loss(pi_c, pi_r, ref_c, ref_r, pi_c / 100.0, beta=0.1, sft_alpha=0.15)
        loss_t.backward()
        assert pi_c.grad is not None and pi_c.grad.item() < 0.0, "Chosen logp grad must increase logp_c"
        assert pi_r.grad is not None and pi_r.grad.item() > 0.0, "Rejected logp grad must decrease logp_r"
        loss_val = float(loss_t.item())
        margin_val = float(margin_t.item())
    else:
        def _scalar_rpo(pc: float, pr: float, rc: float = -10.0, rr: float = -10.0, beta: float = 0.1, sft_alpha: float = 0.15) -> tuple[float, float]:
            m = beta * ((pc - rc) - (pr - rr))
            dpo_term = math.log1p(math.exp(-m)) if m >= -40.0 else -m
            return dpo_term + sft_alpha * (-(pc / 100.0)), m

        loss_val, margin_val = _scalar_rpo(-10.0, -10.0)
        eps = 1e-5
        grad_c = (_scalar_rpo(-10.0 + eps, -10.0)[0] - _scalar_rpo(-10.0 - eps, -10.0)[0]) / (2.0 * eps)
        grad_r = (_scalar_rpo(-10.0, -10.0 + eps)[0] - _scalar_rpo(-10.0, -10.0 - eps)[0]) / (2.0 * eps)
        assert grad_c < 0.0, "Chosen logp grad must increase logp_c"
        assert grad_r > 0.0, "Rejected logp grad must decrease logp_r"
    baseline = {"train": length_baseline(tr), "val": length_baseline(va)}
    high = [split for split, result in baseline.items() if result["accuracy"] > 0.70]
    if high:
        print(f"[WARN] longer_response_wins > 0.70 on {', '.join(high)}", file=sys.stderr)
    failed = bool(high and strict_length_gate)
    print(
        json.dumps(
            {
                "selftest": "FAIL" if failed else "PASS",
                "train_pairs": len(tr),
                "val_pairs": len(va),
                "multimodal_pairs": multimodal_pairs,
                "text_only_pairs": text_only_pairs,
                "longer_response_wins": baseline,
                "verified_image_refs": img_count,
                "rpo_loss_init": round(loss_val, 4),
                "margin_init": round(margin_val, 4),
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    if failed:
        raise SystemExit("--strict-length-gate: length shortcut accuracy exceeded 0.70")


def main() -> None:
    ap = argparse.ArgumentParser(description="Stage 1.5 Multimodal Visual DPO on Colab RTX PRO 6000 (96GB).")
    ap.add_argument("--data-dir", type=Path, required=True, help="Path to wildsbound_mc3d/data directory")
    ap.add_argument("--sft-adapter", type=Path, default=None, help="Path to Stage 1 final_adapter dir")
    ap.add_argument("--output-dir", type=Path, default=Path("/content/outputs/mc3d-stage1_5-dpo"))
    ap.add_argument("--model-repo", type=str, default=DEFAULT_BASE_REPO)
    ap.add_argument("--subfolder", type=str, default=DEFAULT_SUBFOLDER)
    ap.add_argument("--model-cache", type=Path, default=Path("/content/hf_models"))
    ap.add_argument("--epochs", type=int, default=1)
    ap.add_argument("--lr", type=float, default=4e-6)
    ap.add_argument("--beta", type=float, default=0.10)
    ap.add_argument("--sft-alpha", type=float, default=0.15, help="RPO NLL stabilizer weight on chosen")
    ap.add_argument("--grad-accum", type=int, default=8)
    ap.add_argument("--max-seq-len", type=int, default=8192)
    ap.add_argument("--reasoning-effort", type=str, default="medium", choices=["low", "medium", "high", "xhigh"])
    ap.add_argument("--save-merged-bf16", action="store_true")
    ap.add_argument("--seed", type=int, default=20261230)
    ap.add_argument("--selftest", action="store_true", help="Run fast CPU data & math self-test without loading model")
    ap.add_argument("--strict-length-gate", action="store_true", help="Fail if longer_response_wins exceeds 70% on either split")
    args = ap.parse_args()

    if args.selftest or args.strict_length_gate:
        run_selftest(args.data_dir, strict_length_gate=args.strict_length_gate)
    if args.selftest:
        return
    if args.epochs < 1 or args.grad_accum < 1:
        ap.error("--epochs and --grad-accum must be positive")

    if torch is None:
        raise ModuleNotFoundError("PyTorch (`torch`), `transformers`, and `peft` are required for Stage 1.5 GPU DPO training.")

    if args.sft_adapter is None:
        raise SystemExit("--sft-adapter is required when not running --selftest")

    from peft import PeftModel
    from transformers import AutoModelForImageTextToText, AutoProcessor

    rng = random.Random(args.seed)
    torch.manual_seed(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    train_records = load_dpo_jsonl(args.data_dir / "train_dpo.jsonl")
    val_records = load_dpo_jsonl(args.data_dir / "val_dpo.jsonl")
    if not train_records or not val_records:
        raise RuntimeError(f"Empty DPO split under {args.data_dir}")

    # Fail-fast image check before downloading 60GB BF16 weights
    mm_train = 0
    mm_val = 0
    for split_name, records in (("train", train_records), ("val", val_records)):
        for rec in records:
            imgs = rec.get("images") or []
            if imgs:
                if split_name == "train":
                    mm_train += 1
                else:
                    mm_val += 1
            for rel in imgs:
                if not rel or not (args.data_dir / rel).is_file():
                    raise FileNotFoundError(f"Pre-flight failed: missing {args.data_dir / str(rel)} for {rec['id']}")
    print(
        f"[PreFlight] Verified {len(train_records)} train ({mm_train} multimodal, {len(train_records) - mm_train} text-only) "
        f"+ {len(val_records)} val ({mm_val} multimodal, {len(val_records) - mm_val} text-only) DPO pairs."
    )

    bf16_path = ensure_local_bf16_model(args.model_repo, args.subfolder, args.model_cache)
    processor = AutoProcessor.from_pretrained(str(bf16_path), trust_remote_code=True)
    base_model = AutoModelForImageTextToText.from_pretrained(
        str(bf16_path),
        dtype=torch.bfloat16,
        device_map={"": 0},
        attn_implementation="sdpa",
        trust_remote_code=True,
    )
    model = PeftModel.from_pretrained(base_model, str(args.sft_adapter), is_trainable=True)
    model.config.use_cache = False
    model.enable_input_require_grads()
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    device = next(model.parameters()).device

    # 1. Pre-compute exact Stage-1 SFT reference log-probs once (zero extra VRAM!)
    train_refs = precompute_ref_logps(
        model, processor, train_records, args.data_dir, device,
        max_seq_len=args.max_seq_len, reasoning_effort=args.reasoning_effort, label="train",
    )
    val_refs = precompute_ref_logps(
        model, processor, val_records, args.data_dir, device,
        max_seq_len=args.max_seq_len, reasoning_effort=args.reasoning_effort, label="val",
    )

    # Epoch-0 baseline before DPO updates
    args.output_dir.mkdir(parents=True, exist_ok=True)
    log_path = args.output_dir / "dpo_metrics.jsonl"
    eval0 = evaluate_val_dpo(
        model, processor, val_records, val_refs, args.data_dir, device,
        beta=args.beta, sft_alpha=args.sft_alpha, max_seq_len=args.max_seq_len,
        reasoning_effort=args.reasoning_effort,
    )
    print(f"[Epoch 0 Pre-DPO] {json.dumps(eval0, ensure_ascii=False)}")
    with log_path.open("a", encoding="utf-8") as lf:
        lf.write(json.dumps({"epoch": 0, **eval0}, ensure_ascii=False) + "\n")

    trainable_params = [p for p in model.parameters() if p.requires_grad]
    total_opt_steps = max(1, math.ceil(len(train_records) / args.grad_accum) * args.epochs)
    optimizer = torch.optim.AdamW(trainable_params, lr=args.lr, weight_decay=0.01)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=total_opt_steps, eta_min=args.lr * 0.1)

    best_score = -1e9
    best_dir = args.output_dir / "final_adapter"

    for epoch in range(1, args.epochs + 1):
        model.train()
        order = list(train_records)
        rng.shuffle(order)
        optimizer.zero_grad(set_to_none=True)
        ep_losses: list[float] = []
        ep_margins: list[float] = []
        ep_wins = 0
        t0 = time.time()

        for step_idx, rec in enumerate(order, 1):
            imgs = load_rgb_images(args.data_dir, rec.get("images") or [])
            c_in, c_plen = build_pair_inputs(
                processor, rec["prompt"], rec["chosen"], imgs,
                max_seq_len=args.max_seq_len, reasoning_effort=args.reasoning_effort,
            )
            r_in, r_plen = build_pair_inputs(
                processor, rec["prompt"], rec["rejected"], imgs,
                max_seq_len=args.max_seq_len, reasoning_effort=args.reasoning_effort,
            )
            pi_c, pi_c_mean, _ = completion_logp_stats(model, c_in, c_plen, device)
            pi_r, _, _ = completion_logp_stats(model, r_in, r_plen, device)
            ref_c_val, ref_r_val = train_refs[rec["id"]]
            ref_c = torch.tensor(ref_c_val, device=device, dtype=torch.float32)
            ref_r = torch.tensor(ref_r_val, device=device, dtype=torch.float32)

            loss, margin = rpo_dpo_loss(
                pi_c, pi_r, ref_c, ref_r, pi_c_mean,
                beta=args.beta, sft_alpha=args.sft_alpha,
            )
            window_start = ((step_idx - 1) // args.grad_accum) * args.grad_accum
            actual_window_size = min(args.grad_accum, len(order) - window_start)
            (loss / actual_window_size).backward()

            ep_losses.append(float(loss.item()))
            m_val = float(margin.item())
            ep_margins.append(m_val)
            ep_wins += int(m_val > 0.0)

            if step_idx % args.grad_accum == 0 or step_idx == len(order):
                torch.nn.utils.clip_grad_norm_(trainable_params, 1.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)

        ev = evaluate_val_dpo(
            model, processor, val_records, val_refs, args.data_dir, device,
            beta=args.beta, sft_alpha=args.sft_alpha, max_seq_len=args.max_seq_len,
            reasoning_effort=args.reasoning_effort,
        )
        ep_row = {
            "epoch": epoch,
            "train_loss": round(sum(ep_losses) / max(1, len(ep_losses)), 4),
            "train_win_rate": round(ep_wins / max(1, len(order)), 4),
            "train_mean_margin": round(sum(ep_margins) / max(1, len(ep_margins)), 4),
            "elapsed_s": round(time.time() - t0, 1),
            **ev,
        }
        print(f"[Epoch {epoch}/{args.epochs}] {json.dumps(ep_row, ensure_ascii=False)}")
        with log_path.open("a", encoding="utf-8") as lf:
            lf.write(json.dumps(ep_row, ensure_ascii=False) + "\n")

        # Save epoch checkpoint and track best by (val_raw_norm_logp_win_rate, val_mean_margin)
        ep_ckpt = args.output_dir / f"epoch_{epoch}"
        ep_ckpt.mkdir(parents=True, exist_ok=True)
        model.save_pretrained(str(ep_ckpt), safe_serialization=True)
        processor.save_pretrained(str(ep_ckpt))

        score = ev["val_raw_norm_logp_win_rate"] * 10.0 + ev["val_dpo_win_rate"] * 2.0 + ev["val_mean_margin"] * 0.1
        if not math.isfinite(score):
            raise ValueError(f"Non-finite DPO validation score at epoch {epoch}")
        if score >= best_score:
            best_score = score
            best_dir.mkdir(parents=True, exist_ok=True)
            model.save_pretrained(str(best_dir), safe_serialization=True)
            processor.save_pretrained(str(best_dir))
            print(f"[Best] Updated Stage 1.5 DPO final_adapter -> {best_dir}")

    if args.save_merged_bf16:
        merged_dir = args.output_dir / "merged_bf16"
        merged_dir.mkdir(parents=True, exist_ok=True)
        # Detach the last epoch without merging it. Reuse the original BF16 base.
        del optimizer, scheduler, trainable_params
        model = PeftModel.from_pretrained(model.unload(), str(best_dir), is_trainable=False)
        merged = model.merge_and_unload()
        merged.save_pretrained(str(merged_dir), safe_serialization=True, max_shard_size="5GB")
        processor.save_pretrained(str(merged_dir))
        print(f"[Done] Saved merged Stage 1.5 BF16 -> {merged_dir}")


if __name__ == "__main__":
    main()
