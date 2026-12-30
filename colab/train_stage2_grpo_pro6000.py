#!/usr/bin/env python3
"""Stage 2 On-Policy RLVR / GRPO on Colab RTX PRO 6000 Blackwell (96GB).

Starts from the Stage 1 PEFT LoRA checkpoint on top of
  nerkyor/Muse-Glimmer-1.5-30B-Coder393-EfficientThink (BF16/)

Key properties:
  1. Zero second reference model in VRAM: uses `with model.disable_adapter():` to
     compute exact reference log-probabilities (`beta_kl=0.008`), fitting comfortably
     on a single 96GB RTX PRO 6000 Blackwell while keeping DFlash-2 acceptance intact.
  2. Deterministic verifier reward: executes each rollout's generated Python script in
     an isolated temp sandbox and runs Wildsbound's real `compile_bbmodel.py`,
     `verify_compiler.py`, `audit_ecology_asset.py --stage a1`, and connectivity gates.
  3. Zero TRL version fragility: pure PyTorch + Transformers + PEFT GRPO loop.
"""

from __future__ import annotations

import argparse
import json
import random
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from peft import PeftModel
from transformers import AutoModelForImageTextToText, AutoProcessor

from rlvr_reward import evaluate_rollout
from train_stage1_sft_pro6000 import DEFAULT_BASE_REPO, DEFAULT_SUBFOLDER, ensure_local_bf16_model

SYSTEM_RLVR = (
    "你是 Wildsbound 3D 资产工程专家（MC Dungeons × Cobblemon 风格，Blockbench free DSL，"
    "LabPBR 1.3 六通道贴图，纯旋转 FK 动画）。严格按契约输出唯一一个可直接运行的完整 Python 脚本。"
)


def compute_completion_logprobs(
    model: torch.nn.Module,
    full_ids: torch.Tensor,
    prompt_len: int,
) -> torch.Tensor:
    """Return per-token log-probabilities for the completion span [prompt_len:]."""
    out = model(input_ids=full_ids.unsqueeze(0), use_cache=False)
    logits = out.logits[0, prompt_len - 1 : -1, :].float()
    target = full_ids[prompt_len:]
    log_probs = F.log_softmax(logits, dim=-1)
    return log_probs.gather(dim=-1, index=target.unsqueeze(-1)).squeeze(-1)


def main() -> None:
    ap = argparse.ArgumentParser(description="Stage 2 RLVR/GRPO on Colab RTX PRO 6000 (96GB).")
    ap.add_argument("--prompts-jsonl", type=Path, required=True, help="Path to data/rlvr_prompts.jsonl")
    ap.add_argument("--sft-adapter", type=Path, required=True, help="Path to Stage 1 final_adapter dir")
    ap.add_argument("--output-dir", type=Path, default=Path("/content/outputs/wildsbound-mc3d-lora"))
    ap.add_argument("--model-repo", type=str, default=DEFAULT_BASE_REPO)
    ap.add_argument("--subfolder", type=str, default=DEFAULT_SUBFOLDER)
    ap.add_argument("--model-cache", type=Path, default=Path("/content/hf_models"))
    ap.add_argument("--steps", type=int, default=80)
    ap.add_argument("--group-size", type=int, default=4, help="Rollouts per prompt (G=4..6)")
    ap.add_argument("--max-new-tokens", type=int, default=5120)
    ap.add_argument("--temperature", type=float, default=0.75)
    ap.add_argument("--top-p", type=float, default=0.95)
    ap.add_argument("--lr", type=float, default=5e-6)
    ap.add_argument("--beta-kl", type=float, default=0.008, help="KL penalty against base Coder393 to protect DFlash-2")
    ap.add_argument("--clip-eps", type=float, default=0.2)
    ap.add_argument("--save-every", type=int, default=20)
    ap.add_argument("--seed", type=int, default=20261230)
    args = ap.parse_args()

    rng = random.Random(args.seed)
    torch.manual_seed(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = True

    prompts: list[dict[str, Any]] = []
    with args.prompts_jsonl.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                prompts.append(json.loads(line))
    if not prompts:
        raise RuntimeError(f"Empty prompt pool: {args.prompts_jsonl}")

    bf16_path = ensure_local_bf16_model(args.model_repo, args.subfolder, args.model_cache)
    processor = AutoProcessor.from_pretrained(str(bf16_path), trust_remote_code=True)
    tokenizer = processor.tokenizer if hasattr(processor, "tokenizer") else processor
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id

    print(f"[Load] Loading BF16 base + Stage 1 LoRA {args.sft_adapter} ...")
    base_model = AutoModelForImageTextToText.from_pretrained(
        str(bf16_path),
        torch_dtype=torch.bfloat16,
        device_map={"": 0},
        attn_implementation="sdpa",
        trust_remote_code=True,
    )
    model = PeftModel.from_pretrained(base_model, str(args.sft_adapter), is_trainable=True)
    model.enable_input_require_grads()
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})

    trainable_params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable_params, lr=args.lr, weight_decay=0.01)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    log_path = args.output_dir / "grpo_metrics.jsonl"
    pool = ThreadPoolExecutor(max_workers=min(args.group_size, 4))

    print(f"[GRPO] Starting {args.steps} steps | G={args.group_size} | lr={args.lr} | beta_kl={args.beta_kl}")
    for step in range(1, args.steps + 1):
        t0 = time.time()
        item = prompts[(step - 1) % len(prompts)]
        if (step - 1) % len(prompts) == 0:
            rng.shuffle(prompts)

        msgs = [
            {"role": "system", "content": [{"type": "text", "text": SYSTEM_RLVR}]},
            {"role": "user", "content": [{"type": "text", "text": item["prompt"]}]},
        ]
        prompt_str = processor.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        enc = tokenizer(prompt_str, return_tensors="pt").to(model.device)
        prompt_len = enc["input_ids"].shape[1]

        # 1. Sample G rollouts on-policy
        model.eval()
        model.config.use_cache = True
        with torch.no_grad():
            gen_ids = model.generate(
                **enc,
                do_sample=True,
                temperature=args.temperature,
                top_p=args.top_p,
                max_new_tokens=args.max_new_tokens,
                num_return_sequences=args.group_size,
                pad_token_id=tokenizer.pad_token_id,
                eos_token_id=tokenizer.eos_token_id,
            )

        completions_text: list[str] = []
        seq_tensors: list[torch.Tensor] = []
        for g in range(args.group_size):
            seq = gen_ids[g]
            # Strip trailing pad tokens
            non_pad = (seq != tokenizer.pad_token_id).nonzero(as_tuple=False)
            end = int(non_pad[-1].item()) + 1 if non_pad.numel() > 0 else seq.shape[0]
            seq = seq[:end]
            seq_tensors.append(seq)
            completions_text.append(tokenizer.decode(seq[prompt_len:], skip_special_tokens=True))

        # 2. Score all G rollouts in parallel with deterministic dual-mode verifiers
        futs = [
            pool.submit(
                evaluate_rollout,
                txt,
                item["asset_id"],
                item["category"],
                item.get("texture_mode", "labpbr_6ch"),
            )
            for txt in completions_text
        ]
        results = [f.result() for f in futs]
        rewards = torch.tensor([r["reward"] for r in results], dtype=torch.float32, device=model.device)
        r_mean = float(rewards.mean().item())
        r_std = float(rewards.std(unbiased=False).item())

        metric = {
            "step": step,
            "asset_id": item["asset_id"],
            "reward_mean": round(r_mean, 4),
            "reward_max": round(float(rewards.max().item()), 4),
            "reward_std": round(r_std, 4),
            "exec_pass": sum(1 for r in results if r["r_exec"] >= 0.20),
            "compile_pass": sum(1 for r in results if r["r_compile"] >= 0.30),
            "audit_avg": round(sum(r["r_audit"] for r in results) / len(results), 4),
            "skipped_zero_var": r_std < 1e-4,
            "elapsed_s": round(time.time() - t0, 1),
        }

        if r_std < 1e-4:
            print(f"[Step {step:03d}] {item['asset_id']} | mean_r={r_mean:.3f} (zero variance -> skip update)")
            with log_path.open("a", encoding="utf-8") as lf:
                lf.write(json.dumps(metric, ensure_ascii=False) + "\n")
            continue

        advantages = (rewards - rewards.mean()) / (r_std + 1e-4)

        # 3. Compute policy update with exact KL against base model (via disable_adapter)
        model.train()
        model.config.use_cache = False
        optimizer.zero_grad(set_to_none=True)
        total_kl = 0.0
        total_loss = 0.0

        for g in range(args.group_size):
            seq = seq_tensors[g]
            if seq.shape[0] <= prompt_len + 2:
                continue
            with torch.no_grad():
                old_logp = compute_completion_logprobs(model, seq, prompt_len)
                with model.disable_adapter():
                    ref_logp = compute_completion_logprobs(model, seq, prompt_len)

            cur_logp = compute_completion_logprobs(model, seq, prompt_len)
            ratio = torch.exp((cur_logp - old_logp).clamp(-5.0, 5.0))
            adv = advantages[g]
            pg1 = ratio * adv
            pg2 = torch.clamp(ratio, 1.0 - args.clip_eps, 1.0 + args.clip_eps) * adv
            pg_loss = -torch.minimum(pg1, pg2).mean()

            # Unbiased Schulman KL estimator: exp(ref - cur) - (ref - cur) - 1
            log_r = (ref_logp - cur_logp).clamp(-10.0, 10.0)
            kl = (torch.exp(log_r) - log_r - 1.0).mean()
            loss = (pg_loss + args.beta_kl * kl) / args.group_size
            loss.backward()

            total_kl += float(kl.item()) / args.group_size
            total_loss += float(loss.item())

        torch.nn.utils.clip_grad_norm_(trainable_params, 1.0)
        optimizer.step()

        metric["kl"] = round(total_kl, 5)
        metric["loss"] = round(total_loss, 5)
        metric["elapsed_s"] = round(time.time() - t0, 1)
        with log_path.open("a", encoding="utf-8") as lf:
            lf.write(json.dumps(metric, ensure_ascii=False) + "\n")
        print(
            f"[Step {step:03d}] {item['asset_id']} | mean_r={r_mean:.3f} max_r={metric['reward_max']:.3f} "
            f"compile={metric['compile_pass']}/{args.group_size} kl={total_kl:.4f} ({metric['elapsed_s']}s)"
        )

        if step % args.save_every == 0 or step == args.steps:
            ckpt = args.output_dir / (f"step_{step:04d}" if step < args.steps else "final_adapter")
            ckpt.mkdir(parents=True, exist_ok=True)
            model.save_pretrained(str(ckpt), safe_serialization=True)
            processor.save_pretrained(str(ckpt))
            print(f"[Save] Wrote PEFT adapter -> {ckpt}")

    pool.shutdown(wait=True)
    print(f"[Done] Stage 2 GRPO finished. Final adapter: {args.output_dir / 'final_adapter'}")


if __name__ == "__main__":
    main()
