#!/usr/bin/env bash
set -xeuo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" >/dev/null 2>&1 && pwd)"

RESUME_CKPT="/mnt/shared-storage-user/leihaodi/opd/verl/checkpoints/verl-dflash-opd/fsdp/student-teacher/loss-k3/train-merged_math4w_code4w_user_prompt/global_step_1800"
RESUME_RUN_DIR="$(dirname "$RESUME_CKPT")"
RESUME_EXP_NAME="fsdp/student-teacher/loss-k3/train-merged_math4w_code4w_user_prompt"

if [ ! -d "$RESUME_CKPT/actor" ]; then
    echo "Missing actor checkpoint: $RESUME_CKPT/actor" >&2
    exit 1
fi

if [ ! -f "$RESUME_CKPT/data.pt" ]; then
    echo "Missing dataloader checkpoint: $RESUME_CKPT/data.pt" >&2
    exit 1
fi

exec bash "$SCRIPT_DIR/run_qwen_gsm8k.sh" \
    trainer.resume_mode=resume_path \
    trainer.resume_from_path="$RESUME_CKPT" \
    trainer.default_local_dir="$RESUME_RUN_DIR" \
    trainer.experiment_name="$RESUME_EXP_NAME" \
    "$@"
