#!/usr/bin/env python3
"""Unified 3-Axis Post-Training Evaluation Suite for Wildsbound Muse-Glimmer-1.5.

Evaluates ANY checkpoint (Base, Stage 1 SFT, Stage 1.5 Multimodal DPO, Stage 2 GRPO,
or deployed `.basalt` OpenAI-compatible endpoint) across all 3 capability axes:

  Axis 1 — Spatial Zero-Regression Gate (`data/blind_spatial_exam.jsonl`, 96 questions):
    * Must maintain 96/96 (100%) accuracy vs Pre-SFT baseline (`315.1` tok low / `650.7` medium)
      while checking whether thinking overhead tightened.
  Axis 2 — Held-Out Multimodal & Hardcase Preference (`data/val_dpo.jsonl`, unseen pairs):
    * Local HF/PEFT: exact normalized log-prob preference accuracy `mean_logp(chosen) > mean_logp(rejected)`
      across Track G dual-image scenes, Track D/Wave-2 forensic multi-view boards, and text-only hardcase pairs.
    * OpenAI-compatible server: blind A/B response comparisons with the original images for all tracks.
  Axis 3 — Blind exam (10 tasks):
    * Five unseen assets + one classic regression, scored by the rollout verifier.
    * Static checks for MCP authoring, structured critique, texture repair and animation repair.
"""

from __future__ import annotations

import argparse
import ast
import base64
import json
import math
import re
import statistics
import sys
import time
import urllib.request
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
_MC_SPATIAL_SEARCH_DIRS = (
    ROOT / "tools" / "mc_toolkit",
    ROOT / "colab" / "verifiers",
)
for _search_dir in reversed(_MC_SPATIAL_SEARCH_DIRS):
    if _search_dir.is_dir() and str(_search_dir) not in sys.path:
        sys.path.insert(0, str(_search_dir))
if str(ROOT / "colab") not in sys.path:
    sys.path.insert(0, str(ROOT / "colab"))

try:
    import mc_spatial  # noqa: E402
except ModuleNotFoundError as exc:
    _searched = ", ".join(str(d) for d in _MC_SPATIAL_SEARCH_DIRS)
    raise ModuleNotFoundError(
        f"Failed to import 'mc_spatial'. Searched: [{_searched}]. "
        "Place mc_spatial.py in tools/mc_toolkit/ or colab/verifiers/."
    ) from exc

from rlvr_reward import evaluate_rollout  # noqa: E402

ROUTE_B_SYSTEM = (
    "你是 Wildsbound（MC Dungeons × Cobblemon）3D 技术美术专家（Blockbench free `box_uv: false` + "
    "`albedo_only` / LabPBR 1.3 双模式 + `mc3d_craft` v3.6 Artist Engine）。请输出唯一一个可直接用 `/usr/bin/python3` 运行的完整 Python 脚本"
    "（接收 `--out-dir <DIR>`，导入 `from mc3d_craft import ModelBuilder, CraftBrush` 或 `ModelBuilder`，"
    "使用 `tex_w=512, tex_h=512, ppu=2.0..2.2, auto_balance_edges=False`，安静自定义材质用 `style=\"quiet\"`、`mb.brush` 默认 `base=\"quiet\"`，"
    "善用 `group/cube/slope/seg/plane/mirror_x/sculpt_cranium/sculpt_helm_shell`、解耦 `(mat, tone, height_or_None)` 的 `CraftBrush`、"
    "生物贴面眼 `paint_flush_eyes`/`paint_eye_pair`、怪物/头盔内凹眼窝 `recessed_eye_cavity`、符文晶槽 `recessed_rune_socket`、`set_stencil`/`set_chart`，"
    "严格按题目 `texture_mode` 输出单图或六图，确保 0 埋没斜面、0 共面 Z-fighting、零容差 15 轴 SAT OBB 全连通、零 `_ihash` 数字迷彩/四边框笼/周期条纹/重复斜杠、0 防御性吞错、"
    "首尾闭合纯旋转 FK 动画），用单个 ```python ... ``` 代码块包裹。"
)


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(l) for l in path.read_text(encoding="utf-8-sig").splitlines() if l.strip()]


def extract_spatial_json(text: str, expected_id: str) -> tuple[bool, object]:
    s = (text or "").strip()
    try:
        obj = json.loads(s)
        if isinstance(obj, dict) and obj.get("id") == expected_id and "answer" in obj:
            return True, obj["answer"]
    except Exception:
        pass
    for m in reversed(list(re.finditer(r"\{[^{}]*\"answer\"[^{}]*\}", s))):
        try:
            obj = json.loads(m.group(0))
            if isinstance(obj, dict) and "answer" in obj and obj.get("id") in (None, expected_id):
                return True, obj["answer"]
        except Exception:
            continue
    return False, None


class OpenAIClientBackend:
    def __init__(self, base_url: str, model: str, effort: str | None = "low", api_key: str | None = None) -> None:
        self.url = base_url.rstrip("/") + "/chat/completions"
        self.model = model
        self.effort = effort
        self.api_key = api_key

    def generate(
        self,
        messages: list[dict[str, Any]],
        *,
        images: list[Path] | None = None,
        max_tokens: int = 4096,
        temperature: float = 0.0,
    ) -> tuple[str, int]:
        api_msgs = []
        valid_images = [p for p in (images or []) if p is not None]
        img_iter = iter(valid_images)
        for m in messages:
            c = m.get("content")
            if isinstance(c, list):
                new_c = []
                for blk in c:
                    if isinstance(blk, dict) and blk.get("type") == "image":
                        p = next(img_iter, None)
                        if p is None:
                            raise ValueError("Message contains an image block but no corresponding image file was provided.")
                        b64 = base64.b64encode(p.read_bytes()).decode("ascii")
                        new_c.append({"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64}"}})
                    else:
                        new_c.append(blk)
                api_msgs.append({"role": m["role"], "content": new_c})
            else:
                api_msgs.append({"role": m["role"], "content": c})

        payload: dict[str, Any] = {
            "model": self.model,
            "messages": api_msgs,
            "temperature": temperature,
            "max_tokens": max_tokens,
            "stream": False,
        }
        if self.effort:
            payload["reasoning_effort"] = self.effort
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        req = urllib.request.Request(
            self.url,
            data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
            headers=headers,
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=300) as resp:
            body = json.loads(resp.read().decode("utf-8"))
        content = body["choices"][0]["message"].get("content") or ""
        out_tok = int((body.get("usage") or {}).get("completion_tokens") or 0)
        return content, out_tok


class LocalHFBackend:
    def __init__(
        self,
        model_repo: str,
        subfolder: str,
        model_cache: Path,
        adapter_dir: Path | None,
        effort: str = "low",
    ) -> None:
        import torch
        from peft import PeftModel
        from transformers import AutoModelForImageTextToText, AutoProcessor
        from train_stage1_sft_pro6000 import ensure_local_bf16_model

        bf16_path = ensure_local_bf16_model(model_repo, subfolder, model_cache)
        self.processor = AutoProcessor.from_pretrained(str(bf16_path), trust_remote_code=True)
        self.tokenizer = self.processor.tokenizer if hasattr(self.processor, "tokenizer") else self.processor
        base = AutoModelForImageTextToText.from_pretrained(
            str(bf16_path),
            dtype=torch.bfloat16,
            device_map={"": 0},
            attn_implementation="sdpa",
            trust_remote_code=True,
        )
        self.model = PeftModel.from_pretrained(base, str(adapter_dir), is_trainable=False) if adapter_dir else base
        self.model.eval()
        self.device = next(self.model.parameters()).device
        self.effort = effort
        gen_cfg = getattr(base, "generation_config", None)
        eos_ids: list[int] = []
        raw_eos = getattr(gen_cfg, "eos_token_id", None)
        for tid in (raw_eos if isinstance(raw_eos, (list, tuple)) else [raw_eos]):
            if isinstance(tid, int) and tid >= 0 and tid not in eos_ids:
                eos_ids.append(tid)
        if isinstance(self.tokenizer.eos_token_id, int) and self.tokenizer.eos_token_id not in eos_ids:
            eos_ids.append(self.tokenizer.eos_token_id)
        eot_id = self.tokenizer.convert_tokens_to_ids("<|eot|>")
        if isinstance(eot_id, int) and eot_id >= 0 and eot_id != getattr(self.tokenizer, "unk_token_id", -1) and eot_id not in eos_ids:
            eos_ids.append(eot_id)
        pad_id = getattr(gen_cfg, "pad_token_id", None)
        if not isinstance(pad_id, int) or pad_id < 0:
            pad_id = self.tokenizer.pad_token_id if isinstance(self.tokenizer.pad_token_id, int) else eos_ids[0]
        self.eos_ids = eos_ids
        self.pad_id = pad_id

    def generate(
        self,
        messages: list[dict[str, Any]],
        *,
        images: list[Path] | None = None,
        max_tokens: int = 4096,
        temperature: float = 0.0,
    ) -> tuple[str, int]:
        import torch
        from PIL import Image
        from train_stage1_sft_pro6000 import _apply_chat_template_safe, _normalize_messages_for_processor

        norm = _normalize_messages_for_processor(messages)
        prompt_str = _apply_chat_template_safe(
            self.processor, norm, add_generation_prompt=True, reasoning_effort=self.effort
        )
        kw: dict[str, Any] = {"text": [prompt_str], "return_tensors": "pt"}
        valid_images = [p for p in (images or []) if p is not None]
        if valid_images:
            loaded_imgs = []
            for p in valid_images:
                with Image.open(p) as im:
                    loaded_imgs.append(im.convert("RGB"))
            kw["images"] = loaded_imgs
        inputs = {k: (v.to(self.device) if isinstance(v, torch.Tensor) else v) for k, v in self.processor(**kw).items()}
        plen = int(inputs["input_ids"].shape[1])
        with torch.no_grad():
            gen = self.model.generate(
                **inputs,
                do_sample=temperature > 0.0,
                temperature=temperature if temperature > 0.0 else None,
                max_new_tokens=max_tokens,
                pad_token_id=self.pad_id,
                eos_token_id=self.eos_ids,
            )
        new_ids = gen[0, plen:]
        return self.tokenizer.decode(new_ids, skip_special_tokens=True), int(new_ids.numel())


def eval_spatial_axis(backend: Any, data_dir: Path, limit: int | None = None) -> dict[str, Any]:
    qs = load_jsonl(data_dir / "blind_spatial_exam.jsonl")
    ks = load_jsonl(data_dir / "blind_spatial_exam_key.jsonl")
    if limit:
        qs = qs[:limit]
        key_map = {k["id"]: k for k in ks}
        ks = [key_map[q["id"]] for q in qs]
    preds = []
    toks = []
    t0 = time.time()
    for q in qs:
        txt, n_tok = backend.generate([{"role": "user", "content": mc_spatial.pack(q)}], max_tokens=4096, temperature=0.0)
        ok, ans = extract_spatial_json(txt, q["id"])
        preds.append({"id": q["id"], "answer": ans if ok else None})
        toks.append(n_tok)
    sc = mc_spatial.score(ks, preds)
    return {
        "axis": "spatial_blind_96q",
        "elapsed_s": round(time.time() - t0, 1),
        "mean_out_tokens": round(statistics.mean(toks), 1) if toks else 0.0,
        "score": sc,
    }


def _extract_msgs_text(msgs: list[dict[str, Any]]) -> str:
    parts: list[str] = []
    for m in msgs:
        c = m.get("content")
        if isinstance(c, str):
            parts.append(c)
        elif isinstance(c, list):
            for blk in c:
                if isinstance(blk, dict) and isinstance(blk.get("text"), str):
                    parts.append(blk["text"])
    return "\n".join(parts).strip()


def _judge_pair(backend: Any, rec: dict[str, Any], images: list[Path], chosen_is_a: bool) -> int:
    """Compare two answers to the same original prompt, including all reference images."""
    a, b = (_extract_msgs_text(rec[key]) for key in ("chosen", "rejected"))
    if not chosen_is_a:
        a, b = b, a
    prompt = _extract_msgs_text(rec["prompt"])
    content = [{"type": "image"} for _ in images]
    content.append({
        "type": "text",
        "text": f"【原题】\n{prompt}\n\n【回答 A】\n{a}\n\n【回答 B】\n{b}\n\n请裁决回答优劣。",
    })
    messages = [
        {"role": "system", "content": (
            "你是技术美术评审。根据原题与全部附图比较两份回答的正确性。A/B 指回答编号，与原题的图号无关。"
            '最后一行仅输出 {"winner":"A"} 或 {"winner":"B"}。'
        )},
        {"role": "user", "content": content},
    ]
    txt, _ = backend.generate(messages, images=images or None, max_tokens=1536, temperature=0.0)
    verdicts = re.findall(r'\{\s*"winner"\s*:\s*"([AB])"\s*\}', txt)
    return int(bool(verdicts) and verdicts[-1] == ("A" if chosen_is_a else "B"))


def eval_dpo_val_axis(backend: Any, data_dir: Path, max_seq_len: int = 8192) -> dict[str, Any]:
    val_rows = load_jsonl(data_dir / "val_dpo.jsonl")
    if not val_rows:
        raise ValueError("Empty val_dpo.jsonl")
    t0 = time.time()
    local = isinstance(backend, LocalHFBackend)
    if local:
        import torch
        from train_stage1_5_dpo_pro6000 import build_pair_inputs, completion_logp_stats, load_rgb_images

    by_track: dict[str, list[int]] = {}
    multimodal, text_only = [], []
    for idx, rec in enumerate(val_rows):
        rel_imgs = rec.get("images") or []
        if local:
            imgs = load_rgb_images(data_dir, rel_imgs)
            scores = []
            with torch.no_grad():
                for key in ("chosen", "rejected"):
                    inputs, plen = build_pair_inputs(
                        backend.processor, rec["prompt"], rec[key], imgs,
                        max_seq_len=max_seq_len, reasoning_effort=backend.effort,
                    )
                    _, mean, _ = completion_logp_stats(backend.model, inputs, plen, backend.device)
                    scores.append(float(mean.item()))
            ok = int(scores[0] > scores[1])
        else:
            ok = _judge_pair(backend, rec, [data_dir / rel for rel in rel_imgs], chosen_is_a=idx % 2 == 0)
        (multimodal if rel_imgs else text_only).append(ok)
        by_track.setdefault(rec.get("track", "other"), []).append(ok)

    wins = sum(multimodal) + sum(text_only)
    return {
        "axis": "multimodal_visual_dpo_val",
        "mode": "exact_norm_logp" if local else "generative_ab_all_tracks",
        "elapsed_s": round(time.time() - t0, 1),
        "win_rate": round(wins / len(val_rows), 4),
        "wins": wins,
        "total": len(val_rows),
        "multimodal_wins": sum(multimodal),
        "multimodal_total": len(multimodal),
        "text_only_wins": sum(text_only),
        "text_only_total": len(text_only),
        "by_track": {k: round(sum(v) / len(v), 4) for k, v in sorted(by_track.items())},
    }


CLASSIC_REGRESSION = "exam_06_wildsbound_lantern"
ASSET_CATEGORIES = {
    "exam_01_cb_creature_albedo": "creature",
    "exam_02_mcd_boss_labpbr": "mob",
    "exam_03_armor_set_albedo": "armor",
    "exam_04_weapon_labpbr": "weapon",
    "exam_05_dungeon_prop_albedo": "prop",
    CLASSIC_REGRESSION: "prop",
}
STATIC_TASKS = {
    "exam_07_mcp_authoring": (
        "mcp_tool_call",
        '仅输出 JSON 数组，每项为 {"tool":"blockbench.工具名","arguments":{...}}。按题中顺序调用。'
        "使用 free 或 bedrock 格式。父骨必须先定义，组、立方体和飘带分别用 groups、cubes、planes 数组。"
        "飘带用 at/width/height。用 create_animation 创建动画，再用 set_keyframes 的 "
        "animation 和 bones 数组设置旋转关键帧（bone/channel/keyframes，每帧 time/values 三轴数值）。",
    ),
    "exam_08_aesthetic_critique": (
        "critique",
        '仅输出 JSON 对象，P0 和 P1 各为非空数组，每项包含 issue、diagnosis、fix 三个字符串。'
        "issue 用 depth、density、pivot 标识，逐项写清依据及具体修复动作。",
    ),
    "exam_09_texture_deai_fix": (
        "repair",
        "先用文字分析像素噪点、暗框和高度/法线问题，再给出一个 python 代码块。"
        "修复函数须接收贴图数组并实际修改像素或返回修复结果。",
    ),
    "exam_10_anim_compile_fix": (
        "repair",
        '仅输出替换整个 idle 动画的 JSON 补丁，含 name、loop、length（秒）和 bones 数组。'
        '每条轨道格式为 {"bone":"骨名","channel":"通道","keyframes":[{"time":秒,"values":[x,y,z]},...]}。'
        "列出 leg_L 的修复轨道，保留动作并闭环。",
    ),
}


def _require(condition: Any, reason: str) -> None:
    if not condition:
        raise ValueError(reason)


def _number(x: Any) -> bool:
    return type(x) in (int, float) and math.isfinite(x)


def _vec3(x: Any) -> bool:
    return isinstance(x, list) and len(x) == 3 and all(_number(v) for v in x)


def _objects(value: Any, field: str) -> list[dict[str, Any]]:
    _require(isinstance(value, list) and value and all(isinstance(x, dict) for x in value),
             f"{field} must be a nonempty array of objects")
    return value


def _frames(track: dict[str, Any]) -> list[dict[str, Any]]:
    frames = _objects(track.get("keyframes"), "keyframes")
    previous = -1
    for frame in frames:
        t = frame.get("time")
        _require(_number(t) and t >= 0 and t > previous and _vec3(frame.get("values")),
                 "Expected increasing nonnegative times and numeric XYZ values")
        previous = t
    return frames


def _check_mcp(calls: Any) -> None:
    required = ["create_project", "add_groups", "add_cubes", "add_planes", "create_animation",
                "set_keyframes", "validate_model", "capture_multi_view"]
    groups, animations = set(), set()
    seen = []
    for call in _objects(calls, "tool calls"):
        name = call.get("tool")
        args = call.get("arguments")
        _require(isinstance(name, str) and isinstance(args, dict), "Expected tool name and arguments object")
        tool = name.removeprefix("blockbench.")
        _require(tool in required, f"Unexpected tool {tool}")
        if tool not in seen:
            _require(tool == required[len(seen)], f"Expected {required[len(seen)]} before {tool}")
            seen.append(tool)
        else:
            _require(tool == seen[-1] and tool.startswith("add_"), f"Out of order or duplicate {tool}")
        if tool == "create_project":
            _require(args.get("format") in ("free", "bedrock"), "Expected animated project format")
        elif tool.startswith("add_"):
            key = tool[4:]
            for entry in _objects(args.get(key), key):
                parent = entry.get("parent", "root")
                _require(parent == "root" or parent in groups, f"Unknown parent bone {parent}")
                for field in ("origin", "rotation"):
                    _require(field not in entry or _vec3(entry[field]), f"Invalid {field}")
                if key == "groups":
                    bone = entry.get("name")
                    _require(isinstance(bone, str) and bone.strip() and bone not in groups and bone != entry.get("parent"),
                             "Invalid or duplicate group")
                    groups.add(bone)
                elif key == "cubes":
                    _require(_vec3(entry.get("from")) and _vec3(entry.get("to")), "Invalid cube bounds")
                else:
                    _require(_vec3(entry.get("at")) and all(_number(entry.get(k)) and entry[k] > 0
                                                          for k in ("width", "height")), "Invalid ribbon plane")
        elif tool == "create_animation":
            animation = args.get("name")
            _require(isinstance(animation, str) and animation.strip(), "Missing animation name")
            animations.add(animation)
        elif tool == "set_keyframes":
            _require(args.get("animation") in animations, "Unknown animation")
            for track in _objects(args.get("bones"), "bones"):
                _require(track.get("bone") in groups, "Unknown keyframe bone")
                _require(track.get("channel") == "rotation", "Expected rotation keyframes")
                _frames(track)
        elif tool == "capture_multi_view" and "views" in args:
            views = args["views"]
            _require(isinstance(views, list) and len(views) >= 2 and all(isinstance(v, str) for v in views),
                     "Invalid capture views")
    _require(seen == required, "Incomplete MCP tool sequence")


def _check_critique(obj: Any) -> None:
    _require(isinstance(obj, dict), "Expected a P0/P1 rubric")
    rubric = {
        "depth": (r"20\s*%|0\.2\b|扁|压缩|flatten|compress", r"加深|增厚|恢复|拉伸|扩|重建|增加|restore|increase|thicken"),
        "density": (r"3\.4|0\.8|4\.25|密度|density", r"UV|重排|统一|对齐|重展|匹配|rescale|match|align"),
        "pivot": (r"中心|脱节|枢轴|pivot|center|disconnect", r"移|对齐|关节|髋|joint|move|hip|align"),
    }
    covered = set()
    for priority in ("P0", "P1"):
        for entry in _objects(obj.get(priority), priority):
            issue = entry.get("issue")
            _require(issue in rubric, "Unknown critique issue")
            for key, pattern in zip(("diagnosis", "fix"), rubric[issue]):
                value = entry.get(key)
                _require(isinstance(value, str) and re.search(pattern, value, re.I), f"Missing {issue} {key}")
            covered.add(issue)
    _require(covered == set(rubric), "Missing depth, density or pivot diagnosis")


def _check_texture(text: str) -> None:
    # Inspect syntax and patch structure only. Never run a model's repair code.
    blocks = list(re.finditer(r"```(?:python|py)\s*\n(.*?)```", text, re.S | re.I))
    _require(len(blocks) == 1, "Expected one Python repair block")
    diagnosis = text[:blocks[0].start()]
    for pattern in (r"checker|orphan|噪|棋盘|孤立", r"border|框|暗边|边缘", r"height|normal|高度|法线"):
        _require(re.search(pattern, diagnosis, re.I), "Missing texture root-cause analysis")
    code = blocks[0].group(1).strip()
    tree = ast.parse(code)
    compile(tree, "<texture repair>", "exec")  # Also reject invalid control flow.
    for fn in tree.body:
        if not isinstance(fn, ast.FunctionDef) or not fn.args.args:
            continue
        nodes = [node for stmt in fn.body for node in ast.walk(stmt)]
        inputs = {arg.arg for arg in fn.args.args}
        # Follow derived arrays through assignments. Logging the inputs or
        # returning an unchanged argument alone is insufficient.
        derived = set()
        def uses_array(expr: ast.AST) -> bool:
            return any(isinstance(n, ast.Name) and (n.id in inputs or n.id in derived)
                       for n in ast.walk(expr))

        def transforms_array(expr: ast.AST) -> bool:
            return any(isinstance(n, (ast.Call, ast.BinOp, ast.UnaryOp)) and uses_array(n)
                       for n in ast.walk(expr))

        for node in nodes:
            if isinstance(node, ast.Assign) and transforms_array(node.value):
                derived.update(t.id for t in node.targets if isinstance(t, ast.Name))
        for node in nodes:
            if isinstance(node, ast.AugAssign) and uses_array(node.target):
                return
            if isinstance(node, ast.Assign) and any(isinstance(t, ast.Subscript) and uses_array(t)
                                                    for t in node.targets) and uses_array(node.value):
                return
            if isinstance(node, ast.Return) and node.value is not None and (
                transforms_array(node.value) or any(isinstance(n, ast.Name) and n.id in derived
                                                    for n in ast.walk(node.value))
            ):
                return
    raise ValueError("No nontrivial texture patch function found")


def _check_animation(obj: Any) -> None:
    _require(isinstance(obj, dict) and obj.get("name") == "idle" and obj.get("loop") in ("loop", True),
             "Missing idle name or loop flag")
    duration = obj.get("length")
    _require(_number(duration) and duration > 0, "Invalid loop duration")
    seen = set()
    for track in _objects(obj.get("bones"), "bones"):
        bone, channel = track.get("bone"), track.get("channel")
        _require(isinstance(bone, str) and bone.strip() and (bone, channel) not in seen, "Invalid or duplicate track")
        seen.add((bone, channel))
        _require(channel == "rotation" or (channel == "position" and bone == "root"),
                 "Non-root position or unsupported channel")
        frames = _frames(track)
        _require(frames[0]["time"] == 0 and math.isclose(frames[-1]["time"], duration),
                 "Missing loop endpoint")
        start = frames[0]["values"]
        for a, b in zip(start, frames[-1]["values"]):
            delta = math.remainder(b - a, 360) if channel == "rotation" else b - a
            _require(abs(delta) <= 1e-5, f"Loop mismatch on {bone}")
        if bone == "leg_L":
            _require(any(f["values"] != start for f in frames[1:-1]), "Missing leg_L motion")
    _require(("leg_L", "rotation") in seen, "Missing leg_L rotation track")


def _static_exam_result(task_id: str, text: str) -> dict[str, Any]:
    try:
        if task_id == "exam_09_texture_deai_fix":
            _check_texture(text)
        else:
            block = re.fullmatch(r"\s*```(?:json)?\s*(.*?)\s*```\s*", text, re.S | re.I)
            obj = json.loads(block.group(1) if block else text)
            checks = {
                "exam_07_mcp_authoring": _check_mcp,
                "exam_08_aesthetic_critique": _check_critique,
                "exam_10_anim_compile_fix": _check_animation,
            }
            checks[task_id](obj)
    except (SyntaxError, ValueError, TypeError, OverflowError, RecursionError) as exc:
        return {"passed": False, "reward": 0.0, "errors": [str(exc)]}
    return {"passed": True, "reward": 1.0, "errors": []}


def eval_blind10_axis(backend: Any, data_dir: Path, limit: int | None = None) -> dict[str, Any]:
    rows = load_jsonl(data_dir / "blind_exam_10.jsonl")
    expected = {key: "text_to_3d" for key in ASSET_CATEGORIES}
    expected.update({key: spec[0] for key, spec in STATIC_TASKS.items()})
    if len(rows) != 10 or {r["id"]: r["task_type"] for r in rows} != expected:
        raise ValueError("Expected the ten distinct blind exam IDs and their original task types")
    t0 = time.time()
    items_out = []
    for r in rows[:limit]:
        mode = r.get("texture_mode", "labpbr_6ch")
        asset_id = r["id"]
        if asset_id in STATIC_TASKS:
            task_type, contract = STATIC_TASKS[asset_id]
            txt, n_tok = backend.generate(
                [{"role": "system", "content": contract}, {"role": "user", "content": r["prompt"]}],
                max_tokens=5120, temperature=0.0,
            )
            items_out.append({
                "id": asset_id, "task_type": task_type, "out_tokens": n_tok,
                "evaluation": "static_check", **_static_exam_result(asset_id, txt),
            })
            continue
        cat = ASSET_CATEGORIES[asset_id]
        user_msg = (
            f"资产 ID：`{asset_id}`（品类：`{cat}` · 贴图模式：`{mode}`）\n"
            f"设计需求：{r['prompt']}\n"
            f"请严格按 Route-B `mc3d_craft` v3.5 Artist Engine 契约输出完整可执行 Python 脚本（单个 ```python ... ``` 块）。"
        )
        txt, n_tok = backend.generate(
            [{"role": "system", "content": ROUTE_B_SYSTEM}, {"role": "user", "content": user_msg}],
            max_tokens=5120,
            temperature=0.0,
        )
        res = evaluate_rollout(txt, asset_id, cat, mode)
        items_out.append(
            {
                "id": asset_id,
                "task_type": r["task_type"],
                "evaluation": "classic_regression" if asset_id == CLASSIC_REGRESSION else "strictly_unseen",
                "texture_mode": mode,
                "out_tokens": n_tok,
                "reward": res["reward"],
                "r_exec": res["r_exec"],
                "r_compile": res["r_compile"],
                "r_audit": res["r_audit"],
                "r_geom": res["r_geom"],
                "r_craft_penalty": res["r_craft_penalty"],
                "zfight": (res.get("craft_meta") or {}).get("coplanar_zfight_pairs"),
                "obb_conn": (res.get("geom_meta") or {}).get("obb_connected_ratio"),
                "errors": res["errors"][:5],
            }
        )
    generated = [item for item in items_out if item["task_type"] == "text_to_3d"]
    unseen = [item for item in generated if item["evaluation"] == "strictly_unseen"]
    checks = [item for item in items_out if item["evaluation"] == "static_check"]

    def mean_reward(items):
        return round(statistics.mean(item["reward"] for item in items), 4) if items else None

    return {
        "axis": "blind_exam_10",
        "elapsed_s": round(time.time() - t0, 1),
        "total": len(items_out),
        "text23d_total": len(generated),
        "strictly_unseen_text23d_total": len(unseen),
        "all_text23d_mean": mean_reward(generated),
        "strictly_unseen_text23d_mean": mean_reward(unseen),
        "static_checks_passed": sum(item["passed"] for item in checks),
        "static_checks_total": len(checks),
        "mean_reward": mean_reward(generated),  # Backwards-compatible generation metric.
        "exec_pass_rate": round(sum(x["r_exec"] >= 0.20 for x in generated) / len(generated), 4) if generated else None,
        "zfight_zero_rate": round(sum(x["zfight"] == 0 for x in generated) / len(generated), 4) if generated else None,
        "items": items_out,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="3-Axis Post-Training Evaluation Suite.")
    ap.add_argument("--data-dir", type=Path, default=ROOT / "data")
    ap.add_argument("--out-json", type=Path, required=True)
    # Backend selection: EITHER --base-url (OpenAI/Basalt) OR --local-hf
    ap.add_argument("--base-url", type=str, default=None)
    ap.add_argument("--model", type=str, default="muse-glimmer-1.5-coder393")
    ap.add_argument("--api-key", type=str, default=None)
    ap.add_argument("--local-hf", action="store_true")
    ap.add_argument("--model-repo", type=str, default="nerkyor/Muse-Glimmer-1.5-30B-Coder393-EfficientThink")
    ap.add_argument("--subfolder", type=str, default="BF16")
    ap.add_argument("--model-cache", type=Path, default=Path("/content/hf_models"))
    ap.add_argument("--adapter", type=Path, default=None)
    ap.add_argument("--effort", type=str, default="low")
    ap.add_argument("--run-spatial", action="store_true")
    ap.add_argument("--run-dpo-val", action="store_true")
    ap.add_argument("--run-blind10", action="store_true")
    ap.add_argument("--limit", type=int, default=None)
    args = ap.parse_args()

    if not (args.run_spatial or args.run_dpo_val or args.run_blind10):
        args.run_spatial = args.run_dpo_val = args.run_blind10 = True

    if args.local_hf:
        backend: Any = LocalHFBackend(args.model_repo, args.subfolder, args.model_cache, args.adapter, effort=args.effort)
    elif args.base_url:
        backend = OpenAIClientBackend(args.base_url, args.model, effort=args.effort, api_key=args.api_key)
    else:
        raise SystemExit("Pass either --local-hf or --base-url")

    report: dict[str, Any] = {
        "backend": "local_hf" if args.local_hf else args.base_url,
        "model": args.model,
        "adapter": str(args.adapter) if args.adapter else None,
        "effort": args.effort,
        "axes": {},
    }
    if args.run_spatial:
        report["axes"]["spatial"] = eval_spatial_axis(backend, args.data_dir, limit=args.limit)
    if args.run_dpo_val:
        report["axes"]["dpo_val"] = eval_dpo_val_axis(backend, args.data_dir)
    if args.run_blind10:
        report["axes"]["blind_3d"] = eval_blind10_axis(backend, args.data_dir, limit=args.limit)

    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
