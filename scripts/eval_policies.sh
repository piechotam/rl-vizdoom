#!/bin/bash
#SBATCH --job-name=dqn-eval-policies
#SBATCH --output=logs/eval_policies_%A_%a.out
#SBATCH --error=logs/eval_policies_%A_%a.err
#SBATCH --time=02:00:00
#SBATCH --mem=8G
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:1
#SBATCH --array=0-26
# ──────────────────────────────────────────────────────────────────────
# Phase 1 (docs/plan_etap3.md): inference-time policies on the best DQN
# checkpoint, no retraining. 9 policy variants x skill 1/3/5, each on
# 3 game seeds x 100 episodes. Results: <run>/policies/eval_skill<S>_<slug>/
#
#   SLURM:  sbatch scripts/eval_policies.sh        (one job per variant x skill)
#   local:  bash scripts/eval_policies.sh          (everything, sequentially)
#           bash scripts/eval_policies.sh 4        (only job 4)
#
# Then: uv run python scripts/compare_policies.py
# ──────────────────────────────────────────────────────────────────────
set -euo pipefail

# --- PulseAudio / XDG fix for headless SLURM nodes ---
unset XDG_RUNTIME_DIR
export PULSE_SERVER=none

cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")/..}"

CHECKPOINT="${CHECKPOINT:-results/dqn/fs4_skill3_cont3/seed3/best.pt}"
ENSEMBLE="${ENSEMBLE:-results/dqn/fs4_skill3_cont2/seed2/best.pt}"
EPISODES="${EPISODES:-100}"
SEEDS=(0 1 2)
SKILLS=(1 3 5)

# name | extra evaluate.py arguments
VARIANTS=(
    "base|--eval-epsilon 0.05"
    "eps0.01|--eval-epsilon 0.01"
    "eps0|--eval-epsilon 0"
    "mask-weapon|--eval-epsilon 0.01 --mask weapon"
    "mask-noop-weapon|--eval-epsilon 0.01 --mask noop weapon"
    "wrule|--eval-epsilon 0.01 --weapon-rule"
    "wrule-mask-noop|--eval-epsilon 0.01 --weapon-rule --mask noop"
    "ens2|--eval-epsilon 0.01 --ensemble ${ENSEMBLE}"
    "all|--eval-epsilon 0.01 --weapon-rule --mask noop --ensemble ${ENSEMBLE}"
)
NUM_JOBS=$(( ${#VARIANTS[@]} * ${#SKILLS[@]} ))

run_job() {
    local job=$1
    local variant=${VARIANTS[$(( job / ${#SKILLS[@]} ))]}
    local skill=${SKILLS[$(( job % ${#SKILLS[@]} ))]}
    local name=${variant%%|*}
    local extra=${variant#*|}

    echo "============================================================"
    echo "Job $job/$((NUM_JOBS - 1)): variant=$name  skill=$skill"
    echo "Checkpoint: $CHECKPOINT"
    echo "============================================================"
    # shellcheck disable=SC2086  # $extra holds several arguments
    uv run python scripts/evaluate.py \
        --agent dqn \
        --checkpoint-path "$CHECKPOINT" \
        --seeds "${SEEDS[@]}" \
        --episodes "$EPISODES" \
        --skill "$skill" \
        $extra
}

if [[ -n "${SLURM_ARRAY_TASK_ID:-}" ]]; then
    run_job "$SLURM_ARRAY_TASK_ID"
elif [[ $# -gt 0 ]]; then
    for job in "$@"; do run_job "$job"; done
else
    for (( job = 0; job < NUM_JOBS; job++ )); do run_job "$job"; done
fi
