#!/usr/bin/env python3
"""Stage 2 On-Policy RLVR / GRPO on Colab RTX PRO 6000 Blackwell (96GB).

Starts from a Stage 1.5 or Stage 1 PEFT LoRA checkpoint on top of
  nerkyor/Muse-Glimmer-1.5-30B-Coder393-EfficientThink (BF16/)

Key properties:
  1. KL reference shares the base model. Choose the adapter-disabled BF16 base
     (default) or a frozen copy of the initial adapter.
  2. Deterministic verifier reward: executes each rollout's generated Python script in
     a temporary working directory and runs Wildsbound's real `compile_bbmodel.py`,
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

from rlvr_reward import evaluate_prompt_rollout

try:
    import torch
    import torch.nn.functional as F
    from peft import PeftModel
    from transformers import AutoModelForImageTextToText, AutoProcessor
    from train_stage1_sft_pro6000 import (
        DEFAULT_BASE_REPO,
        DEFAULT_SUBFOLDER,
        chunked_completion_logprobs,
        ensure_local_bf16_model,
    )
except ModuleNotFoundError:
    torch = None  # type: ignore[assignment]
    F = None  # type: ignore[assignment]
    PeftModel = None  # type: ignore[assignment]
    AutoModelForImageTextToText = None  # type: ignore[assignment]
    AutoProcessor = None  # type: ignore[assignment]
    DEFAULT_BASE_REPO = "nerkyor/Muse-Glimmer-1.5-30B-Coder393-EfficientThink"
    DEFAULT_SUBFOLDER = "BF16"

SYSTEM_RLVR_DEFAULT = (
    "你是专精 Minecraft Dungeons × Cobblemon × Wildsbound 美术管线的资深 3D 方块雕塑主美与像素贴图 TA（Blockbench free `box_uv: false`，"
    "严格按题目契约输出单图 `albedo_only` 或 6 通道 `labpbr_6ch`，纯旋转 FK 循环动画）。"
    "大面保留 60%–85% 宁静手绘中间色与模型空间受光（零 `_ihash` 数字迷彩、零四边暗/亮框笼、零重复斜杠、零 `y % k` 周期条纹），"
    "生物眼睛 100% 贴面手绘且保留左上角 2×1 角膜高光，怪物/头盔眼窝向内凹陷 >=0.5 BB（严禁外凸眼盒），"
    "`slope()` 先内收核心再外露桥接（0 埋没斜面、0 共面 Z-fighting、零容差 15 轴 SAT OBB 全连通），薄件保持真实 0.30–0.80 BB。"
    "严格按契约输出唯一一个可直接运行的完整 `/usr/bin/python3` 脚本（单个 ```python ... ``` 块）。"
)

SYSTEM_RLVR_ROUTE_B = (
    "你是 MC Dungeons × Cobblemon × Wildsbound 3D 技术美术专家（Route-B `mc3d_craft` v3.6 Artist Engine + Blockbench free `box_uv: false` + `albedo_only` / LabPBR 1.3 双模式）。"
    "请使用 `from mc3d_craft import ModelBuilder, CraftBrush`（或 `from mc3d_craft import ModelBuilder`）编写确定性 `/usr/bin/python3` 脚本（`--out-dir <DIR>`）："
    "采用 `tex_w=512, tex_h=512, ppu=2.0..2.2`、`auto_balance_edges=False`，自定义安静材质用 `style=\"quiet\"`，`mb.brush` 默认 `base=\"quiet\"`；"
    "善用 v3.6 造型与对称原语 `mb.group/cube/slope/seg/plane/mirror_x/sculpt_cranium/sculpt_helm_shell`、"
    "解耦 `(mat, tone, height_or_None)` 的 `CraftBrush`、焦点保护原语 `paint_flush_eyes`/`paint_eye_pair`/`recessed_eye_cavity`/`recessed_rune_socket`、`set_stencil`、`set_chart`、`add_anim`；"
    "斜切 `slope` 先内收核心再外露桥接，跨轴内缩 0.06–0.10 BB 保证 0 埋没斜面与 0 共面 Z-fighting，父子实叠嵌合 >=0.20 BB 保证零容差 15 轴 SAT OBB 全连通；"
    "大面保持 60%–85% 静谧手绘体积受光（零 `_ihash` 数字迷彩、零四边框笼、零重复斜杠、零周期模纹），"
    "严格按题目 `texture_mode` 输出单图 `albedo_only` 或 6 图 `labpbr_6ch`，严禁 `try/except: pass`、严禁 `finalize_patch`、严禁 `ink=\"+\"` 或 `br.heights`。输出唯一 ```python ... ``` 块。"
)

SYSTEM_RLVR_TRACK_G = (
    "你是资深 Blender 5.3+ Cycles 光学/体积着色、连续四权重蒙皮、亚帧生物力学与 Clean-Room 审计管线架构师。"
    "严格按题目不变量输出完整、无占位符、零静默吞错的 Python 脚本（单个 ```python ... ``` 块）。"
)

SYSTEM_RLVR_SPATIAL = (
    "你是 Wildsbound 3D 空间几何专家（右手系 +X东/+Y上/+Z南，正面朝北 -Z，屏幕右 -X）。"
    "严格按题面格式在最后输出单行合法 JSON：{\"id\": \"...\", \"answer\": ...}；信息不足返回 \"unknown\"。"
)

SYSTEM_RLVR_KINEMATICS = (
    "你是 Wildsbound 大型复杂 Boss 生物力学与运动学动画专家。"
    "优先调用洁净室 `mc_kinematics.py` 原语（`traveling_wave` 严格头向尾负相移、`euler_unwrap_keyframes` 最短弧 `<85°`、"
    "`solve_planted_root_y` 指定承重脚骨接地、`stagger_chain_timestamps` 链式帧错峰、`check_wing_quad_ratios`、"
    "`build_tapered_spike_cluster`），保证 24fps 稀疏可编辑曲线（`<5%` linear）与零非根位移轨。"
    "输出唯一一个可直接运行的完整 Python 脚本（单个 ```python ... ``` 块）。"
)

SYSTEM_RLVR_PIXEL_GRID = (
    "你是 Minecraft JAPPA × MC Dungeons × Cobblemon 首席 2D 像素画师。"
    "严禁调用 `PIL.ImageDraw` 椭圆/矩形/多边形或 `sin/cos` 程序化噪点函数画糊成一团的图标！"
    "直接在 16×16 像素网格中规划清晰剪影与暖亮冷暗 OKLab 色板（`'.'` 透明，零死黑死白、零 1px 孤立飞点），"
    "严格输出一个包含 `palette` 与 `rows` 的 JSON 代码块（单个 ```json ... ``` 块）。"
)


def select_system_prompt(item: dict[str, Any]) -> str:
    verifier = item.get("verifier") or "bbmodel_labpbr_single_asset"
    route = item.get("route") or ""
    if verifier == "mc_spatial_exact":
        return SYSTEM_RLVR_SPATIAL
    if verifier == "mc_kinematics_code_gate":
        return SYSTEM_RLVR_KINEMATICS
    if verifier == "mc_pixel_grid_matrix":
        return SYSTEM_RLVR_PIXEL_GRID
    if verifier.startswith("verify_") or route == "track_g_code_gate":
        return SYSTEM_RLVR_TRACK_G
    if route in ("route_b_mc3d_craft", "route_b_mc3d_craft_v3", "route_b_mc3d_craft_v35", "route_b_mc3d_craft_v36"):
        return SYSTEM_RLVR_ROUTE_B
    return SYSTEM_RLVR_DEFAULT


def compute_completion_logprobs(
    model: torch.nn.Module,
    full_ids: torch.Tensor,
    prompt_len: int,
) -> torch.Tensor:
    """Return per-token log-probabilities for the completion span [prompt_len:] using chunked exact lm_head."""
    return chunked_completion_logprobs(model, full_ids, prompt_len, chunk_size=512)


def rollout_limit(item: dict[str, Any], args: argparse.Namespace) -> int:
    verifier = item.get("verifier") or ""
    route = item.get("route") or ""
    if verifier == "mc_pixel_grid_matrix":
        return min(args.max_new_tokens, 2048)
    if verifier == "mc_kinematics_code_gate":
        return min(args.max_new_tokens, 3072)
    if verifier == "mc_spatial_exact":
        return min(args.max_new_tokens, 1536)
    if route == "route_a_astra_opus_standalone":
        return max(args.max_new_tokens, args.max_new_tokens_route_a)
    if route.startswith("route_b_"):
        return args.max_new_tokens_route_b
    return args.max_new_tokens


def build_prompt_schedule(
    prompts: list[dict[str, Any]],
    steps: int,
    rng: random.Random,
    exclude_routes: set[str],
    stratified: bool,
) -> list[dict[str, Any]]:
    """Filter low-yield routes (e.g., 0%-hit monolithic Route A) and optionally stratify across verifiers."""
    filtered = [p for p in prompts if (p.get("route") or "") not in exclude_routes]
    if not filtered:
        raise RuntimeError(f"All prompts excluded by exclude_routes={sorted(exclude_routes)}")
    if not stratified:
        out: list[dict[str, Any]] = []
        pool = list(filtered)
        while len(out) < steps:
            rng.shuffle(pool)
            out.extend(pool)
        return out[:steps]

    buckets: dict[str, list[dict[str, Any]]] = {}
    for p in filtered:
        v = p.get("verifier") or "bbmodel_labpbr_single_asset"
        if v.startswith("verify_") or p.get("route") == "track_g_code_gate":
            key = "track_g_code_gate"
        else:
            key = v
        buckets.setdefault(key, []).append(p)
    for arr in buckets.values():
        rng.shuffle(arr)

    # Balanced high-yield mix for v4.4: 55% 3D Route-B, 17.5% Kinematics, 17.5% Pixel-Grid, 10% Spatial/Track-G
    weights = {
        "bbmodel_labpbr_single_asset": 0.55,
        "mc_kinematics_code_gate": 0.175,
        "mc_pixel_grid_matrix": 0.175,
        "mc_spatial_exact": 0.05,
        "track_g_code_gate": 0.05,
    }
    active_keys = [k for k in weights if k in buckets]
    if not active_keys:
        active_keys = sorted(buckets.keys())
    w_sum = sum(weights.get(k, 0.1) for k in active_keys)
    cursors = {k: 0 for k in active_keys}
    quotas = {k: max(1, int(round(steps * weights.get(k, 0.1) / w_sum))) for k in active_keys}
    schedule: list[dict[str, Any]] = []
    for k in active_keys:
        arr = buckets[k]
        for _ in range(quotas[k]):
            schedule.append(arr[cursors[k] % len(arr)])
            cursors[k] += 1
    rng.shuffle(schedule)
    # Trim or pad to exact `steps`
    while len(schedule) < steps:
        k = active_keys[len(schedule) % len(active_keys)]
        arr = buckets[k]
        schedule.append(arr[cursors[k] % len(arr)])
        cursors[k] += 1
    return schedule[:steps]


def save_adapter(model: Any, processor: Any, path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(path), safe_serialization=True, selected_adapters=["default"])
    processor.save_pretrained(str(path))
    print(f"[Save] Wrote PEFT adapter -> {path}")


def save_periodic(model: Any, processor: Any, args: argparse.Namespace, step: int) -> None:
    # The last step is saved unconditionally after the loop, even if it skipped.
    if step < args.steps and step % args.save_every == 0:
        save_adapter(model, processor, args.output_dir / f"step_{step:04d}")


def rollout_logprobs(model: Any, sequences: list[torch.Tensor], prompt_len: int,
                     kl_ref_mode: str) -> tuple[list[torch.Tensor], list[torch.Tensor]]:
    """Cache the old and reference logp once for each sampled continuation.

    The same prompt can produce different tokens on a later visit, so a cache
    keyed only by prompt would give the wrong reference probabilities.
    """
    model.eval()
    with torch.no_grad():
        old = [compute_completion_logprobs(model, seq, prompt_len) for seq in sequences]
        if kl_ref_mode == "init_policy":
            try:
                model.set_adapter("reference")
                ref = [compute_completion_logprobs(model, seq, prompt_len) for seq in sequences]
            finally:
                model.set_adapter("default")
        else:
            with model.disable_adapter():
                ref = [compute_completion_logprobs(model, seq, prompt_len) for seq in sequences]
    return old, ref


def main() -> None:
    ap = argparse.ArgumentParser(description="Stage 2 RLVR/GRPO on Colab RTX PRO 6000 (96GB).")
    ap.add_argument("--prompts-jsonl", type=Path, required=True, help="Path to data/rlvr_prompts_v4_1.jsonl")
    ap.add_argument("--init-adapter", "--sft-adapter", dest="init_adapter", type=Path, required=True, help="Stage 1.5 DPO (recommended) or Stage 1 SFT final_adapter dir")
    ap.add_argument("--output-dir", type=Path, default=Path("/content/outputs/wildsbound-mc3d-lora"))
    ap.add_argument("--model-repo", type=str, default=DEFAULT_BASE_REPO)
    ap.add_argument("--subfolder", type=str, default=DEFAULT_SUBFOLDER)
    ap.add_argument("--model-cache", type=Path, default=Path("/content/hf_models"))
    ap.add_argument("--steps", type=int, default=40)
    ap.add_argument("--group-size", type=int, default=4, help="Rollouts per prompt (G=4..6)")
    ap.add_argument("--max-new-tokens", type=int, default=5120)
    ap.add_argument("--max-new-tokens-route-a", type=int, default=8192)
    ap.add_argument("--max-new-tokens-route-b", type=int, default=5120)
    ap.add_argument("--temperature", type=float, default=0.75)
    ap.add_argument("--top-p", type=float, default=0.95)
    ap.add_argument("--lr", type=float, default=1.5e-6)
    ap.add_argument("--beta-kl", type=float, default=0.008, help="KL penalty against the selected reference")
    ap.add_argument("--kl-ref-mode", choices=["base_model", "init_policy"], default="base_model",
                    help="Default base_model disables LoRA. init_policy uses a fixed copy of --init-adapter.")
    ap.add_argument("--clip-eps", type=float, default=0.2)
    ap.add_argument("--save-every", type=int, default=20)
    ap.add_argument("--reasoning-effort", type=str, default="medium", choices=["low", "medium", "high", "xhigh"])
    ap.add_argument("--exclude-routes", type=str, default="", help="Comma-separated routes to skip (e.g. route_a_astra_opus_standalone)")
    ap.add_argument("--stratified-sampling", action="store_true", help="Stratify GRPO steps across 3D Route-B, mc_kinematics, mc_pixel_grid, spatial & Track G")
    ap.add_argument("--save-merged-bf16", action="store_true", help="Also export merged BF16 ready for .basalt quantization")
    ap.add_argument("--seed", type=int, default=20261230)
    args = ap.parse_args()
    if min(args.steps, args.group_size, args.save_every, args.max_new_tokens,
           args.max_new_tokens_route_a, args.max_new_tokens_route_b) < 1:
        ap.error("Step, group, save and token counts must be positive")

    if torch is None:
        raise ModuleNotFoundError("PyTorch (`torch`), `transformers`, and `peft` are required for Stage 2 GRPO GPU training.")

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

    print(f"[Load] Loading BF16 base + init LoRA {args.init_adapter} ...")
    base_model = AutoModelForImageTextToText.from_pretrained(
        str(bf16_path),
        dtype=torch.bfloat16,
        device_map={"": 0},
        attn_implementation="sdpa",
        trust_remote_code=True,
    )
    gen_cfg = getattr(base_model, "generation_config", None)
    eos_ids: list[int] = []
    raw_eos = getattr(gen_cfg, "eos_token_id", None)
    for tid in (raw_eos if isinstance(raw_eos, (list, tuple)) else [raw_eos]):
        if isinstance(tid, int) and tid >= 0 and tid not in eos_ids:
            eos_ids.append(tid)
    if isinstance(tokenizer.eos_token_id, int) and tokenizer.eos_token_id not in eos_ids:
        eos_ids.append(tokenizer.eos_token_id)
    eot_id = tokenizer.convert_tokens_to_ids("<|eot|>")
    if isinstance(eot_id, int) and eot_id >= 0 and eot_id != getattr(tokenizer, "unk_token_id", -1) and eot_id not in eos_ids:
        eos_ids.append(eot_id)
    pad_id = getattr(gen_cfg, "pad_token_id", None)
    if not isinstance(pad_id, int) or pad_id < 0:
        pad_id = tokenizer.pad_token_id if isinstance(tokenizer.pad_token_id, int) else eos_ids[0]
    eos_tensor = torch.tensor(eos_ids, dtype=torch.long, device=base_model.device)
    print(f"[StopIDs] eos_token_id={eos_ids} pad_token_id={pad_id}")
    model = PeftModel.from_pretrained(base_model, str(args.init_adapter), is_trainable=True)
    if args.kl_ref_mode == "init_policy":
        model.load_adapter(str(args.init_adapter), adapter_name="reference", is_trainable=False)
        model.set_adapter("default")
        print("[GRPO] KL reference: frozen initial adapter")
    else:
        print("[GRPO] KL reference: base_model (LoRA disabled)")
    model.enable_input_require_grads()
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})

    trainable_params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable_params, lr=args.lr, weight_decay=0.01)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    log_path = args.output_dir / "grpo_metrics.jsonl"
    pool = ThreadPoolExecutor(max_workers=min(args.group_size, 4))

    exclude_routes = {r.strip() for r in (args.exclude_routes or "").split(",") if r.strip()}
    schedule = build_prompt_schedule(prompts, args.steps, rng, exclude_routes, args.stratified_sampling)
    print(
        f"[GRPO] Starting {args.steps} steps | G={args.group_size} | lr={args.lr} | beta_kl={args.beta_kl} "
        f"| excluded={sorted(exclude_routes)} | stratified={args.stratified_sampling}"
    )
    for step in range(1, args.steps + 1):
        t0 = time.time()
        item = schedule[step - 1]
        token_limit = rollout_limit(item, args)

        msgs = [
            {"role": "system", "content": [{"type": "text", "text": select_system_prompt(item)}]},
            {"role": "user", "content": [{"type": "text", "text": item["prompt"]}]},
        ]
        try:
            prompt_str = processor.apply_chat_template(
                msgs,
                tokenize=False,
                add_generation_prompt=True,
                reasoning_effort=args.reasoning_effort,
            )
        except TypeError:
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
                max_new_tokens=token_limit,
                num_return_sequences=args.group_size,
                pad_token_id=pad_id,
                eos_token_id=eos_ids,
            )

        completions_text: list[str] = []
        seq_tensors: list[torch.Tensor] = []
        for g in range(args.group_size):
            seq = gen_ids[g]
            # Keep the first generated EOS/EOT even when pad_id overlaps or dual EOS is used.
            eos = torch.isin(seq[prompt_len:], eos_tensor).nonzero(as_tuple=False)
            if eos.numel():
                seq = seq[:prompt_len + int(eos[0].item()) + 1]
            seq_tensors.append(seq)
            completions_text.append(tokenizer.decode(seq[prompt_len:], skip_special_tokens=True))

        # 2. Score all G rollouts in parallel with deterministic RLVR v5 multi-verifier router
        futs = [
            pool.submit(evaluate_prompt_rollout, txt, item)
            for txt in completions_text
        ]
        results = [f.result() for f in futs]
        rewards = torch.tensor([r["reward"] for r in results], dtype=torch.float32, device=model.device)
        r_mean = float(rewards.mean().item())
        r_std = float(rewards.std(unbiased=False).item())

        compile_threshold = 0.25 if item.get("texture_mode") == "albedo_only" else 0.30
        metric = {
            "step": step,
            "asset_id": item["asset_id"],
            "verifier": item.get("verifier", "bbmodel_labpbr_single_asset"),
            "route": item.get("route", "standalone_or_craftlib"),
            "max_new_tokens": token_limit,
            "kl_ref_mode": args.kl_ref_mode,
            "reward_mean": round(r_mean, 4),
            "reward_max": round(float(rewards.max().item()), 4),
            "reward_std": round(r_std, 4),
            "exec_pass": sum(1 for r in results if r["r_exec"] >= 0.20),
            "compile_pass": sum(1 for r in results if r["r_compile"] >= compile_threshold),
            "audit_avg": round(sum(r["r_audit"] for r in results) / len(results), 4),
            "skipped_zero_var": r_std < 1e-4,
            "elapsed_s": round(time.time() - t0, 1),
        }

        if r_std < 1e-4:
            print(f"[Step {step:03d}] {item['asset_id']} | mean_r={r_mean:.3f} (zero variance -> skip update)")
            with log_path.open("a", encoding="utf-8") as lf:
                lf.write(json.dumps(metric, ensure_ascii=False) + "\n")
            save_periodic(model, processor, args, step)
            continue

        advantages = (rewards - rewards.mean()) / (r_std + 1e-4)

        # 3. Score the whole group before enabling gradients and checkpointing.
        model.config.use_cache = False
        old_logps, ref_logps = rollout_logprobs(model, seq_tensors, prompt_len, args.kl_ref_mode)
        model.train()
        for module in model.modules():
            if isinstance(module, torch.nn.Dropout):
                module.eval()  # In particular, disable LoRA dropout in the ratio.
        optimizer.zero_grad(set_to_none=True)
        total_kl = 0.0
        total_loss = 0.0

        for g in range(args.group_size):
            seq = seq_tensors[g]
            old_logp = old_logps[g]
            ref_logp = ref_logps[g]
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

        save_periodic(model, processor, args, step)

    save_adapter(model, processor, args.output_dir / "final_adapter")
    pool.shutdown(wait=True)
    if args.save_merged_bf16:
        if args.kl_ref_mode == "init_policy":
            model.delete_adapter("reference")
        merged_dir = args.output_dir / "merged_bf16"
        merged_dir.mkdir(parents=True, exist_ok=True)
        print(f"[Merge] Merging final Stage 2 LoRA into BF16 -> {merged_dir} ...")
        merged = model.merge_and_unload()
        merged.save_pretrained(str(merged_dir), safe_serialization=True, max_shard_size="5GB")
        processor.save_pretrained(str(merged_dir))
        print(f"[Done] Saved final merged BF16 model -> {merged_dir}")
    print(f"[Done] Stage 2 GRPO finished. Final adapter: {args.output_dir / 'final_adapter'}")


if __name__ == "__main__":
    main()
