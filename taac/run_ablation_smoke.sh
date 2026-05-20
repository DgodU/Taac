#!/bin/bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
PYTHON_BIN="${PYTHON_BIN:-/root/miniconda3/envs/taac/bin/python}"
DATA_DIR="${DATA_DIR:-/root/autodl-tmp/taac_demo_data}"
OUT_ROOT="${OUT_ROOT:-/root/autodl-tmp/taac_ablation_smoke}"
RESULT_CSV="${OUT_ROOT}/summary.csv"

mkdir -p "${OUT_ROOT}"
export PYTHONPATH="${SCRIPT_DIR}:${PYTHONPATH:-}"

COMMON_ARGS=(
  --batch_size 64
  --num_epochs 1
  --patience 1
  --valid_ratio 0.2
  --train_ratio 1.0
  --num_workers 0
  --buffer_batches 0
  --seq_max_lens seq_a:8,seq_b:8,seq_c:8,seq_d:8
  --ns_tokenizer_type rankmixer
  --user_ns_tokens 5
  --item_ns_tokens 2
  --num_queries 2
  --num_hyformer_blocks 1
  --emb_dim 16
  --rank_mixer_mode full
  --emb_skip_threshold 1000000
  --sparse_lr 0.001
)

printf 'experiment,avg_loss,valid_auc,logloss,infer_ok,pred_count,pred_finite,pred_min,pred_max,ckpt_dir\n' > "${RESULT_CSV}"

run_one() {
  local name="$1"
  shift
  local exp_dir="${OUT_ROOT}/${name}"
  local ckpt_dir="${exp_dir}/ckpt"
  local log_dir="${exp_dir}/logs"
  local tf_dir="${exp_dir}/tf_events"
  local eval_dir="${exp_dir}/eval"

  mkdir -p "${ckpt_dir}" "${log_dir}" "${tf_dir}" "${eval_dir}"
  echo "=== Running ${name} ==="

  TRAIN_DATA_PATH="${DATA_DIR}" \
  TRAIN_CKPT_PATH="${ckpt_dir}" \
  TRAIN_LOG_PATH="${log_dir}" \
  TRAIN_TF_EVENTS_PATH="${tf_dir}" \
  "${PYTHON_BIN}" -u "${SCRIPT_DIR}/train.py" "${COMMON_ARGS[@]}" "$@"

  local best_dir
  best_dir="$(find "${ckpt_dir}" -maxdepth 1 -type d -name '*.best_model' | sort | tail -n 1)"
  if [[ -z "${best_dir}" ]]; then
    echo "No best checkpoint found for ${name}" >&2
    exit 1
  fi

  MODEL_OUTPUT_PATH="${best_dir}" \
  EVAL_DATA_PATH="${DATA_DIR}" \
  EVAL_RESULT_PATH="${eval_dir}" \
  "${PYTHON_BIN}" -u "${SCRIPT_DIR}/infer.py"

  "${PYTHON_BIN}" - <<PY
import json, math, re
from pathlib import Path
name = ${name@Q}
log_path = Path(${log_dir@Q}) / 'train.log'
eval_path = Path(${eval_dir@Q}) / 'predictions.json'
ckpt_dir = ${best_dir@Q}
text = log_path.read_text()
avg_loss = ''
valid_auc = ''
logloss = ''
m = re.search(r'Epoch 1, Average Loss: ([^\\n]+)', text)
if m:
    avg_loss = m.group(1).strip()
m = re.search(r'Epoch 1 Validation \\| AUC: ([^,]+), LogLoss: ([^\\n]+)', text)
if m:
    valid_auc = m.group(1).strip()
    logloss = m.group(2).strip()
infer_ok = eval_path.exists()
pred_count = 0
pred_finite = False
pred_min = ''
pred_max = ''
if infer_ok:
    data = json.loads(eval_path.read_text())
    vals = [float(v) for v in data.get('predictions', {}).values()]
    pred_count = len(vals)
    pred_finite = all(math.isfinite(v) for v in vals)
    if vals:
        pred_min = min(vals)
        pred_max = max(vals)
row = [name, avg_loss, valid_auc, logloss, str(infer_ok), str(pred_count), str(pred_finite), str(pred_min), str(pred_max), ckpt_dir]
with open(${RESULT_CSV@Q}, 'a') as f:
    f.write(','.join(str(x) for x in row) + '\\n')
PY
}

run_one baseline_fixed_nan
run_one time_only --use_context_time
run_one pair_only --use_user_pair_62_66
run_one time_pair --use_context_time --use_user_pair_62_66

echo "=== Ablation summary ==="
cat "${RESULT_CSV}"
