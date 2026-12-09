#!/bin/bash
#SBATCH --job-name=dqn-phase2
#SBATCH --output=logs/phase2_%A_%a.out
#SBATCH --error=logs/phase2_%A_%a.err
#SBATCH --time=24:00:00
#SBATCH --mem=16G
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:1
#SBATCH --array=0-17
# ──────────────────────────────────────────────────────────────────────
# Phase 2 (docs/plan_etap3.md): continue fs4_skill3_cont3 for 5M frames with
# one change per variant, 3 training seeds each. After training, the
# validation-selected checkpoint (selected.pt) is evaluated on skill 3 and 5
# (100 episodes, game seed = training seed).
#
# Results: results/dqn/phase2/<variant>/seed<N>/{selected.pt,eval_skill3,...}
#
#   SLURM:  sbatch scripts/sweep_phase2.sh          (job = variant x seed)
#   local:  bash scripts/sweep_phase2.sh 0 1 2      (chosen jobs, sequentially)
#   smoke:  SWEEP=phase2_smoke EPISODES=2 EXTRA_SET="total_frames=40000 \
#             dqn.learning_starts=2000 eval_episodes=1 select_episodes=1" \
#             bash scripts/sweep_phase2.sh 15
#
# Then: uv run python scripts/compare_sweep.py results/dqn/phase2
# ──────────────────────────────────────────────────────────────────────
set -euo pipefail

unset XDG_RUNTIME_DIR
export PULSE_SERVER=none

cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")/..}"

CONFIG="${CONFIG:-configs/phase2/base.toml}"
SWEEP="${SWEEP:-phase2}"
EPISODES="${EPISODES:-100}"
SEEDS=(0 1 2)
EVAL_SKILLS=(3 5)

# name | --set overrides on top of $CONFIG ("" = unchanged control)
VARIANTS=(
    "base|"
    "alive0.0005|reward.alive=0.0005"
    "alive0.001|reward.alive=0.001"
    "death3|reward.death=-3 reward.health_gained=0.04"
    "gamma0.995|dqn.gamma=0.995"
    "per_nstep5|dqn.prioritized=true dqn.n_step=5"
)
NUM_JOBS=$(( ${#VARIANTS[@]} * ${#SEEDS[@]} ))

run_job() {
    local job=$1
    local variant=${VARIANTS[$(( job / ${#SEEDS[@]} ))]}
    local seed=${SEEDS[$(( job % ${#SEEDS[@]} ))]}
    local name=${variant%%|*}
    local overrides=${variant#*|}
    local run="${SWEEP}/${name}/seed${seed}"
    local dir="results/dqn/${run}"

    local set_args=()
    # shellcheck disable=SC2206  # split the override list into arguments
    [[ -n "$overrides" ]] && set_args+=($overrides)
    # shellcheck disable=SC2206
    [[ -n "${EXTRA_SET:-}" ]] && set_args+=(${EXTRA_SET})

    echo "============================================================"
    echo "Job $job/$((NUM_JOBS - 1)): variant=$name seed=$seed"
    echo "Overrides: ${set_args[*]:-(none)}"
    echo "============================================================"
    uv run python scripts/train.py \
        --config "$CONFIG" \
        --run-name "$run" \
        --seed "$seed" \
        ${set_args[@]+--set "${set_args[@]}"}

    for skill in "${EVAL_SKILLS[@]}"; do
        uv run python scripts/evaluate.py \
            --agent dqn \
            --checkpoint-path "${dir}/selected.pt" \
            --seeds "$seed" \
            --episodes "$EPISODES" \
            --skill "$skill" \
            --output-dir "${dir}/eval_skill${skill}"
    done
}

if [[ -n "${SLURM_ARRAY_TASK_ID:-}" ]]; then
    run_job "$SLURM_ARRAY_TASK_ID"
elif [[ $# -gt 0 ]]; then
    for job in "$@"; do run_job "$job"; done
else
    for (( job = 0; job < NUM_JOBS; job++ )); do run_job "$job"; done
fi
