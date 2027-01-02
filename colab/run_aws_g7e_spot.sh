#!/usr/bin/env bash
# Turnkey AWS g7e.4xlarge / g7e.2xlarge (RTX PRO 6000 Blackwell 96GB) Spot Runner
# Usage (on the EC2 instance inside tmux, with HF_TOKEN exported in shell env — NEVER in user-data!):
#   export HF_TOKEN="hf_..."
#   bash run_aws_g7e_spot.sh [v4_2|v4.2|v4_1|v4.1]
set -euo pipefail

RAW_VER="${1:-v4_4}"
case "$RAW_VER" in
  v4_4|v4.4|4.4|4_4)
    VERSION="v4_4"
    REPO_VER="v4.4"
    ;;
  v4_3|v4.3|4.3|4_3)
    VERSION="v4_3"
    REPO_VER="v4.3"
    ;;
  v4_2|v4.2|4.2|4_2)
    VERSION="v4_2"
    REPO_VER="v4.2"
    ;;
  v4_1|v4.1|4.1|4_1)
    VERSION="v4_1"
    REPO_VER="v4.1"
    ;;
  *) echo "ERROR: Supported versions are v4.4 (default), v4.3, v4.2, or v4.1." >&2; exit 1 ;;
esac
DATASET_REPO="TassP0lar/wildsbound-mc3d-dataset-${REPO_VER}"
TAR_NAME="wildsbound_mc3d_colab_pack_${VERSION}.tar.gz"
OUTPUT_LORA_REPO="TassP0lar/muse-glimmer-1.5-mc3d-${REPO_VER}-lora"
MANIFEST_NAME="dataset_manifest_${VERSION}.json"
RLVR_NAME="rlvr_prompts_${VERSION}.jsonl"

echo "[Config] VERSION=${VERSION} | DATASET_REPO=${DATASET_REPO} | TAR_NAME=${TAR_NAME} | OUTPUT_LORA_REPO=${OUTPUT_LORA_REPO}"

if [[ -z "${HF_TOKEN:-}" ]]; then
  echo "ERROR: export HF_TOKEN before running (never embed tokens in scripts or EC2 user-data)." >&2
  exit 1
fi

export HF_XET_HIGH_PERFORMANCE=1
export TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

# Restrict automated mounts to unpartitioned EC2 instance-store disks.
# A failed probe, an unknown signature, or any nonzero content rules out formatting.
prepare_nvme() {
  local dev="$1" model devices mounts probe status=0 signatures size fstype
  model="$(lsblk -dn -o MODEL "$dev")" || return 1
  [[ "$model" =~ ^Amazon[[:space:]]+EC2[[:space:]]+NVMe[[:space:]]+Instance[[:space:]]+Storage[[:space:]]*$ ]] || return 1
  [[ "$(lsblk -dnro TYPE "$dev")" == disk ]] || return 1
  devices="$(lsblk -nrpo NAME "$dev")" || return 1
  mounts="$(lsblk -nro MOUNTPOINTS "$dev")" || return 1
  [[ "$devices" == "$dev" && -z "${mounts//[[:space:]]/}" ]] || return 1
  [[ "$(sudo blockdev --getro "$dev")" == 0 ]] || return 1
  probe="$(sudo blkid -p -o export "$dev")" || status=$?
  if [[ "$status" == 0 ]]; then
    # Refuse partition tables, RAID/LVM members, swap, and ambiguous signatures.
    [[ "$probe" != *PTTYPE=* && "$probe" != *PART_ENTRY_* ]] || return 1
    fstype="$(awk -F= '$1=="TYPE" {print $2}' <<< "$probe")"
    [[ -n "$fstype" && "$probe" == *USAGE=filesystem* ]] || return 1
    echo "[NVMe] Reusing existing $fstype filesystem on $dev"
  elif [[ "$status" == 2 && -z "$probe" ]]; then
    signatures="$(sudo wipefs --no-act --noheadings --output TYPE "$dev")" || return 1
    [[ -z "$signatures" ]] || return 1
    if [[ "${ALLOW_NVME_FORMAT:-0}" != "1" ]]; then
      echo "[NVMe] Leaving $dev untouched. Export ALLOW_NVME_FORMAT=1 only for blank instance storage." >&2
      return 1
    fi
    # Missing filesystem signatures alone cannot establish that a disk is empty.
    size="$(sudo blockdev --getsize64 "$dev")" || return 1
    [[ "$size" =~ ^[1-9][0-9]*$ ]] || return 1
    echo "[NVMe] Checking all $size bytes of $dev before explicitly authorized formatting..."
    sudo cmp -n "$size" "$dev" /dev/zero || return 1
    [[ "$(lsblk -nrpo NAME "$dev")" == "$dev" ]] || return 1
    mounts="$(lsblk -nro MOUNTPOINTS "$dev")" || return 1
    [[ -z "${mounts//[[:space:]]/}" ]] || return 1
    sudo mkfs.ext4 "$dev" || return 1
  else
    echo "[NVMe] Cannot identify $dev safely (blkid status $status). Skipping." >&2
    return 1
  fi
  sudo mkdir -p /mnt/nvme || return 1
  sudo mount -o rw,nosuid,nodev "$dev" /mnt/nvme || return 1
}

NVME_MOUNT=""
if mountpoint -q /opt/dlami/nvme; then
  NVME_MOUNT="/opt/dlami/nvme"
elif mountpoint -q /mnt/nvme; then
  NVME_MOUNT="/mnt/nvme"
else
  for dev in /dev/nvme1n1 /dev/nvme2n1; do
    if [[ -b "$dev" ]] && prepare_nvme "$dev"; then
      NVME_MOUNT="/mnt/nvme"
      break
    fi
  done
fi

if [[ -n "$NVME_MOUNT" ]]; then
  WORK_ROOT="$NVME_MOUNT/mc3d"
  if [[ ! -e "$WORK_ROOT" && ! -L "$WORK_ROOT" ]]; then
    sudo install -d -m 0750 -o "$(id -u)" -g "$(id -g)" "$WORK_ROOT"
  fi
  if [[ -L "$WORK_ROOT" || ! -d "$WORK_ROOT" || ! -w "$WORK_ROOT" ]]; then
    echo "ERROR: Need a writable work directory at $WORK_ROOT" >&2
    exit 1
  fi
  export TMPDIR="$WORK_ROOT/tmp"
  export PIP_CACHE_DIR="$WORK_ROOT/pip_cache"
  mkdir -p "$TMPDIR" "$PIP_CACHE_DIR"
else
  WORK_ROOT="$HOME/mc3d"
  echo "[NVMe] No suitable instance storage. Using $WORK_ROOT. Check free space or mount a volume at /mnt/nvme." >&2
fi
mkdir -p "$WORK_ROOT/hf_models" "$WORK_ROOT/outputs" "$WORK_ROOT/hf_cache"
export HF_HOME="$WORK_ROOT/hf_cache"

RAM_GB=$(free -g | awk '/^Mem:/{print $2}')
if [[ "$RAM_GB" -lt 96 ]] && [[ -n "$NVME_MOUNT" ]] && [[ ! -e "$NVME_MOUNT/swapfile" && ! -L "$NVME_MOUNT/swapfile" ]]; then
  echo "[Swap] Host RAM=${RAM_GB}GiB (<96GiB): creating 64G NVMe swapfile at $NVME_MOUNT/swapfile for safe BF16 merge..."
  sudo fallocate -l 64G "$NVME_MOUNT/swapfile"
  sudo chmod 600 "$NVME_MOUNT/swapfile"
  sudo mkswap "$NVME_MOUNT/swapfile"
  sudo swapon "$NVME_MOUNT/swapfile"
fi

nvidia-smi
df -h "$WORK_ROOT"
free -h

# 2. Create clean Python venv & install Muse-Glimmer-1.5 stack (transformers >= 5.15 dev0 from git main)
VENV="$WORK_ROOT/venv"
if [[ ! -d "$VENV" ]]; then
  python3 -m venv "$VENV"
fi
# shellcheck disable=SC1091
source "$VENV/bin/activate"
if ! python3 -c "import torch, transformers, peft, jinja2, sentencepiece, google.protobuf" 2>/dev/null; then
  pip install -q --upgrade pip
  pip install -q --upgrade \
    torch torchvision \
    "git+https://github.com/huggingface/transformers.git" \
    peft accelerate huggingface_hub hf_transfer safetensors pillow numpy jinja2 sentencepiece protobuf
fi

python3 - <<'PY'
import torch, transformers, peft
assert torch.cuda.is_available(), "CUDA not available!"
cap = torch.cuda.get_device_capability(0)
x = torch.randn(512, 512, device="cuda", dtype=torch.bfloat16)
y = (x @ x).sum().item()
print(f"[Env] PyTorch={torch.__version__} CUDA={torch.version.cuda} sm={cap[0]}{cap[1]} GPU={torch.cuda.get_device_name(0)} VRAM={torch.cuda.get_device_properties(0).total_memory/1e9:.1f}GB bf16_ok={y == y}")
print(f"[Env] Transformers={transformers.__version__} PEFT={peft.__version__}")
PY

# 3. Resolve the requested version pack. Stage 1 verifies hashes and counts before model download.
PKG="$WORK_ROOT/packs/$VERSION"
python3 - "$PKG" "$DATASET_REPO" "$TAR_NAME" "$OUTPUT_LORA_REPO" "$VERSION" "$REPO_VER" "$MANIFEST_NAME" "$RLVR_NAME" <<'PY'
import json, os, sys, tarfile, tempfile
from pathlib import Path
from huggingface_hub import HfApi, hf_hub_download

VERSION, REPO_VER, MANIFEST_NAME, RLVR_NAME = sys.argv[5], sys.argv[6], sys.argv[7], sys.argv[8]
EXPECTED_VERSIONS = {VERSION, REPO_VER, VERSION.lstrip("v"), REPO_VER.lstrip("v")}

def check_package(root):
    data = root / "data"
    manifest = json.loads((data / MANIFEST_NAME).read_text(encoding="utf-8"))
    versions = [manifest[k] for k in ("version", "version_tag") if k in manifest]
    if not versions or any(v not in EXPECTED_VERSIONS for v in versions):
        raise ValueError(f"Expected a {REPO_VER} dataset manifest under {data}, found {versions}")
    declared = {name.removeprefix("data/") for name in (*manifest.get("files", {}), *manifest.get("sha256", {}))}
    inputs = {"train_sft.jsonl", "val_sft.jsonl", "train_dpo.jsonl", "val_dpo.jsonl", RLVR_NAME}
    if not inputs <= declared:
        raise ValueError(f"Missing manifest entries: {sorted(inputs - declared)}")
    for name in inputs | {"blind_exam_10.jsonl", "blind_spatial_exam.jsonl", "blind_spatial_exam_key.jsonl"}:
        if not (data / name).is_file():
            raise FileNotFoundError(data / name)
    for script in ("train_stage1_sft_pro6000.py", "train_stage1_5_dpo_pro6000.py",
                   "train_stage2_grpo_pro6000.py", "eval_suite_pro6000.py"):
        if not (root / "colab" / script).is_file():
            raise FileNotFoundError(root / "colab" / script)


def prepare_package(cache, repo, filename):
    if cache.exists():
        # Never overlay a stale tree with a new extraction.
        check_package(cache)
        return cache
    cache.parent.mkdir(parents=True, exist_ok=True)
    archive = hf_hub_download(repo_id=repo, filename=filename, repo_type="dataset", token=os.environ["HF_TOKEN"])
    with tempfile.TemporaryDirectory(dir=cache.parent) as tmp:
        with tarfile.open(archive, "r:gz") as tf:
            tf.extractall(tmp, filter="data")
        roots = [p.parent.parent for p in Path(tmp).glob(f"*/data/{MANIFEST_NAME}")]
        if len(roots) != 1:
            raise ValueError(f"Expected one {REPO_VER} package root in {filename}")
        check_package(roots[0])
        roots[0].rename(cache)
    return cache


api = HfApi(token=os.environ["HF_TOKEN"])
print("[HF] Authenticated as:", api.whoami()["name"])
pkg = prepare_package(Path(sys.argv[1]), sys.argv[2], sys.argv[3])
print("[HF] Active package root:", pkg)
api.create_repo(repo_id=sys.argv[4], repo_type="model", private=True, exist_ok=True)
PY

OUT="$WORK_ROOT/outputs"
CACHE="$WORK_ROOT/hf_models"

upload_folder_hf() {
  local local_dir="$1"
  local remote_sub="$2"
  local msg="$3"
  python3 - <<PY
import os, re
from pathlib import Path
from huggingface_hub import HfApi

# Sanitize PEFT auto-generated README.md YAML so HF /api/validate-yaml never rejects local cache paths as base_model
readme = Path("${local_dir}") / "README.md"
if readme.is_file():
    txt = readme.read_text(encoding="utf-8", errors="ignore")
    fixed = re.sub(
        r'(?m)^(\s*base_model:\s*)(/.*|["\']/.*["\'])\s*$',
        r'\1nerkyor/Muse-Glimmer-1.5-30B-Coder393-EfficientThink',
        txt,
    )
    fixed = re.sub(
        r'(?m)^(\s*-\s*base_model:adapter:)(/.*)$',
        r'\1nerkyor/Muse-Glimmer-1.5-30B-Coder393-EfficientThink',
        fixed,
    )
    fixed = re.sub(
        r'(?m)^(\s*-\s*)(/.*nerkyor__Muse-Glimmer[^\n]*)$',
        r'\1nerkyor/Muse-Glimmer-1.5-30B-Coder393-EfficientThink',
        fixed,
    )
    if fixed != txt:
        readme.write_text(fixed, encoding="utf-8")
        print(f"[HF Backup] Sanitized local base_model path in {readme}")

HfApi(token=os.environ["HF_TOKEN"]).upload_folder(
    folder_path="${local_dir}",
    path_in_repo="${remote_sub}",
    repo_id="${OUTPUT_LORA_REPO}",
    repo_type="model",
    commit_message="${msg}",
)
print("[HF Backup] Uploaded ${local_dir} -> ${OUTPUT_LORA_REPO}/${remote_sub}")
PY
}

upload_file_hf() {
  local local_file="$1"
  local remote_path="$2"
  local msg="$3"
  if [[ ! -f "$local_file" ]]; then
    return 0
  fi
  python3 - <<PY
import os
from huggingface_hub import HfApi
HfApi(token=os.environ["HF_TOKEN"]).upload_file(
    path_or_fileobj="${local_file}",
    path_in_repo="${remote_path}",
    repo_id="${OUTPUT_LORA_REPO}",
    repo_type="model",
    commit_message="${msg}",
)
print("[HF Backup] Uploaded file ${local_file} -> ${OUTPUT_LORA_REPO}/${remote_path}")
PY
}

# 4. Pre-flight Stage 1.5 DPO CPU Self-Test BEFORE loading 60GB BF16 weights on GPU
echo "=== [PREFLIGHT] Stage 1.5 DPO Data & RPO Math Self-Test ==="
python3 "$PKG/colab/train_stage1_5_dpo_pro6000.py" \
  --data-dir "$PKG/data" \
  --selftest

# 5. Stage 1: Q6 Specialized Art Model Multimodal BF16 LoRA SFT (20K ctx, Vision Top-6 r=16 + Projector/LLM r=64)
if [[ -s "$OUT/stage1_sft/final_adapter/adapter_model.safetensors" ]]; then
  echo "=== [STAGE 1] Reusing existing $OUT/stage1_sft/final_adapter ==="
else
  echo "=== [STAGE 1] Multimodal BF16 LoRA SFT (Q6 Art Recipe) ==="
  python3 "$PKG/colab/train_stage1_sft_pro6000.py" \
    --data-dir "$PKG/data" \
    --manifest-json "$PKG/data/$MANIFEST_NAME" \
    --sampling-mode weighted_replace \
    --output-dir "$OUT/stage1_sft" \
    --model-cache "$CACHE" \
    --max-seq-len 20480 \
    --epochs 2.0 \
    --lr 2e-5 \
    --lora-r 64 \
    --lora-alpha 128 \
    --vision-lora-top-k 6 \
    --vision-lora-r 16 \
    --grad-accum 16 \
    --reasoning-effort medium
fi
upload_folder_hf "$OUT/stage1_sft/final_adapter" "stage1_sft_adapter" "Stage 1 SFT Q6 recipe (${REPO_VER})"

# 6. Stage 1.5: Mixed Multimodal + Hardcase Visual DPO (exact Stage-1 ref_logp precompute, RPO-stabilized)
if [[ -s "$OUT/stage1_5_dpo/final_adapter/adapter_model.safetensors" ]]; then
  echo "=== [STAGE 1.5] Reusing existing $OUT/stage1_5_dpo/final_adapter ==="
else
  echo "=== [STAGE 1.5] Mixed Multimodal + Hardcase Visual DPO ==="
  python3 "$PKG/colab/train_stage1_5_dpo_pro6000.py" \
    --data-dir "$PKG/data" \
    --sft-adapter "$OUT/stage1_sft/final_adapter" \
    --output-dir "$OUT/stage1_5_dpo" \
    --model-cache "$CACHE" \
    --epochs 1 \
    --lr 4e-6 \
    --beta 0.10 \
    --sft-alpha 0.15 \
    --grad-accum 8 \
    --reasoning-effort medium
fi
upload_folder_hf "$OUT/stage1_5_dpo/final_adapter" "stage1_5_dpo_adapter" "Stage 1.5 Mixed Multimodal+Hardcase DPO (${REPO_VER})"
upload_file_hf "$OUT/stage1_5_dpo/dpo_metrics.jsonl" "stage1_5_dpo_metrics.jsonl" "Stage 1.5 DPO metrics (${REPO_VER})"

# 7. Stage 2: calibration run on the verified RLVR prompt pool.
RLVR_JSONL="$PKG/data/$RLVR_NAME"
[[ -s "$RLVR_JSONL" ]] || { echo "ERROR: Missing or empty $RLVR_JSONL" >&2; exit 1; }

if [[ -s "$OUT/stage2_grpo/final_adapter/adapter_model.safetensors" ]]; then
  echo "=== [STAGE 2] Reusing existing $OUT/stage2_grpo/final_adapter ==="
else
  GRPO_EXTRA_ARGS=()
  if [[ "$VERSION" == "v4_4" ]]; then
    # v4.4: skip 0%-hit monolithic Route A (saves ~3.5h Spot idle) and stratify across Route-B + mc_kinematics + mc_pixel_grid
    GRPO_EXTRA_ARGS=(--exclude-routes route_a_astra_opus_standalone --stratified-sampling)
  fi
  echo "=== [STAGE 2] RLVR GRPO ($RLVR_JSONL) ${GRPO_EXTRA_ARGS[*]:-} ==="
  python3 "$PKG/colab/train_stage2_grpo_pro6000.py" \
    --prompts-jsonl "$RLVR_JSONL" \
    --init-adapter "$OUT/stage1_5_dpo/final_adapter" \
    --output-dir "$OUT/stage2_grpo" \
    --model-cache "$CACHE" \
    --steps 40 \
    --group-size 4 \
    --max-new-tokens 5120 \
    --max-new-tokens-route-a 8192 \
    --max-new-tokens-route-b 5120 \
    --kl-ref-mode base_model \
    --lr 1.5e-6 \
    --beta-kl 0.008 \
    --save-every 20 \
    --reasoning-effort low \
    "${GRPO_EXTRA_ARGS[@]}" \
    --save-merged-bf16
fi

# 8. Stage 3: 3-Axis Post-Training Blind Evaluation (96q Spatial + Held-out DPO Val + 6 assets incl. regression + 4 static tasks)
echo "=== [STAGE 3] 3-Axis Post-Training Eval ==="
python3 "$PKG/colab/eval_suite_pro6000.py" \
  --local-hf \
  --data-dir "$PKG/data" \
  --model-cache "$CACHE" \
  --adapter "$OUT/stage2_grpo/final_adapter" \
  --effort low \
  --out-json "$OUT/final_eval_report_${VERSION}.json"

test -s "$OUT/final_eval_report_${VERSION}.json"
upload_file_hf "$OUT/final_eval_report_${VERSION}.json" "final_eval_report_${VERSION}.json" "Stage 3 3-axis eval report (${REPO_VER})"

upload_folder_hf "$OUT/stage2_grpo/final_adapter" "stage2_grpo_final_adapter" "Stage 2 RLVR v5.1 GRPO final_adapter (${REPO_VER})"
upload_file_hf "$OUT/stage2_grpo/grpo_metrics.jsonl" "stage2_grpo_metrics.jsonl" "Stage 2 GRPO metrics (${REPO_VER})"

if [[ -d "$OUT/stage2_grpo/merged_bf16" ]]; then
  python3 - <<PY
import json, time
from pathlib import Path

merged_dir = Path("${OUT}/stage2_grpo/merged_bf16")
files = []
total_bytes = 0
for p in sorted(merged_dir.iterdir()):
    if p.is_file():
        sz = p.stat().st_size
        total_bytes += sz
        files.append({"name": p.name, "size_bytes": sz})

manifest = {
    "version": "${REPO_VER}",
    "version_tag": "${VERSION}",
    "base_model": "nerkyor/Muse-Glimmer-1.5-30B-Coder393-EfficientThink",
    "subfolder": "BF16",
    "merged_dir": str(merged_dir),
    "total_size_gb": round(total_bytes / 1e9, 3),
    "file_count": len(files),
    "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    "files": files,
}
manifest_path = Path("${OUT}/stage2_grpo/merged_bf16_manifest.json")
manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
print(f"[Manifest] Wrote {manifest_path} ({manifest['file_count']} files, {manifest['total_size_gb']} GB)")
PY
  upload_file_hf "$OUT/stage2_grpo/merged_bf16_manifest.json" "merged_bf16_manifest.json" "Stage 2 merged_bf16 manifest (${REPO_VER})"
  upload_file_hf "$OUT/stage2_grpo/merged_bf16/model.safetensors.index.json" "merged_bf16/model.safetensors.index.json" "Stage 2 merged_bf16 shard index (${REPO_VER})"
  if [[ "${UPLOAD_MERGED_BF16:-0}" == "1" ]]; then
    upload_folder_hf "$OUT/stage2_grpo/merged_bf16" "merged_bf16" "Stage 2 full merged BF16 checkpoint (${REPO_VER})"
  fi
fi

# Publish the completion marker only after evaluation and all requested uploads succeed.
printf '%s\n' "$VERSION" > "$OUT/TRAINING_COMPLETE"
upload_file_hf "$OUT/TRAINING_COMPLETE" "TRAINING_COMPLETE" "Training and evaluation completed ($REPO_VER)"
echo "[DONE] All 3 stages + eval completed and backed up to ${OUTPUT_LORA_REPO}!"
if [[ "${AUTO_SHUTDOWN:-0}" == "1" ]]; then
  echo "[Auto-Shutdown] Halting Spot instance (InstanceInitiatedShutdownBehavior=terminate) in 30s..."
  sleep 30
  sudo shutdown -h now
fi
