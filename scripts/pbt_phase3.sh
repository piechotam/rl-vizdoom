#!/bin/bash
#SBATCH --job-name=ppo-pbt
#SBATCH --output=logs/pbt_%A_%a.out
#SBATCH --error=logs/pbt_%A_%a.err
#SBATCH --time=120:00:00
#SBATCH --mem=32G
#SBATCH --cpus-per-task=20
#SBATCH --gres=gpu:1
#SBATCH --array=0-7%8
# ──────────────────────────────────────────────────────────────────────
# Phase 3 population based training (src/pbt.py): 8 PPO + LSTM members with a
# skill curriculum, exchanging weights through results/ppo/<POP>/population.
# All members must run at the same time (%8), otherwise the early ones have
# nobody to compare with. Each member is evaluated on skill 3 and 5 at the end.
#
#   SLURM:  sbatch scripts/pbt_phase3.sh
#   smoke:  POP=pbt_smoke EPISODES=2 EXTRA_SET="total_frames=20480 num_envs=2 \
#             ppo.num_steps=32 ppo.num_minibatches=2 eval_every_frames=2048 \
#             eval_episodes=2 eval_envs=2 select_episodes=2 \
#             pbt.interval_frames=4096" bash scripts/pbt_phase3.sh 0 1
#           (local members run one after another, so they meet only in files)
#
# Then: uv run python scripts/compare_sweep.py results/ppo/<POP> --baseline member0
# ──────────────────────────────────────────────────────────────────────
set -euo pipefail

unset XDG_RUNTIME_DIR
export PULSE_SERVER=none

cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")/..}"

CONFIG="${CONFIG:-configs/phase3/pbt.toml}"
POP="${POP:-pbt}"
EPISODES="${EPISODES:-100}"
EVAL_SKILLS=(3 5)
NUM_MEMBERS=8

run_member() {
    local member=$1
    # one training seed per member, so compare_sweep reads <member>/seed<N>
    local run="${POP}/member${member}/seed${member}"
    local dir="results/ppo/${run}"
    local set_args=("pbt.directory=results/ppo/${POP}/population" "pbt.member=${member}")
    # shellcheck disable=SC2206
    [[ -n "${EXTRA_SET:-}" ]] && set_args+=(${EXTRA_SET})

    echo "== PBT member $member/$((NUM_MEMBERS - 1)): ${set_args[*]}"
    uv run python scripts/train_ppo.py \
        --config "$CONFIG" \
        --run-name "$run" \
        --seed "$member" \
        --set "${set_args[@]}"

    for skill in "${EVAL_SKILLS[@]}"; do
        uv run python scripts/evaluate.py \
            --agent ppo \
            --checkpoint-path "${dir}/selected.pt" \
            --seeds "$member" \
            --episodes "$EPISODES" \
            --skill "$skill" \
            --output-dir "${dir}/eval_skill${skill}"
    done
}

if [[ -n "${SLURM_ARRAY_TASK_ID:-}" ]]; then
    run_member "$SLURM_ARRAY_TASK_ID"
elif [[ $# -gt 0 ]]; then
    for member in "$@"; do run_member "$member"; done
else
    for (( member = 0; member < NUM_MEMBERS; member++ )); do run_member "$member"; done
fi
