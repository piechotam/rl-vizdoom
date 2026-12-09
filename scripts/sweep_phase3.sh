#!/bin/bash
#SBATCH --job-name=ppo-phase3
#SBATCH --output=logs/phase3_%A_%a.out
#SBATCH --error=logs/phase3_%A_%a.err
#SBATCH --time=48:00:00
#SBATCH --mem=32G
#SBATCH --cpus-per-task=20
#SBATCH --gres=gpu:1
#SBATCH --array=0-14
# ──────────────────────────────────────────────────────────────────────
# Phase 3 (docs/plan_etap3.md): PPO recipes, 3 training seeds each, 50M
# frames on 16 games in parallel (+8 evaluation games, hence 20 CPUs). After
# training, selected.pt is evaluated on skill 3 and 5 (100 episodes, game
# seed = training seed), the same way as the phase-2 DQN variants.
#
# Results: results/ppo/phase3/<variant>/seed<N>/{selected.pt,eval_skill3,...}
#
#   SLURM:  sbatch scripts/sweep_phase3.sh          (job = variant x seed)
#   local:  bash scripts/sweep_phase3.sh 0 3        (chosen jobs, sequentially)
#   smoke:  SWEEP=phase3_smoke EPISODES=2 EXTRA_SET="total_frames=40960 \
#             num_envs=4 ppo.num_steps=32 ppo.num_minibatches=2 \
#             eval_every_frames=20480 eval_episodes=2 eval_envs=2 \
#             select_episodes=2" bash scripts/sweep_phase3.sh 0
#
# Then compare with DQN:
#   uv run python scripts/compare_sweep.py results/ppo/phase3 results/dqn/phase2 \
#       --baseline phase2/base
# ──────────────────────────────────────────────────────────────────────
set -euo pipefail

unset XDG_RUNTIME_DIR
export PULSE_SERVER=none

cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")/..}"

CONFIG="${CONFIG:-configs/phase3/ppo_lstm.toml}"
SWEEP="${SWEEP:-phase3}"
EPISODES="${EPISODES:-100}"
DQN_INIT="${DQN_INIT:-results/dqn/fs4_skill3_cont3/seed3/best.pt}"
SEEDS=(0 1 2)
EVAL_SKILLS=(3 5)

# name | --set overrides on top of $CONFIG ("" = unchanged)
VARIANTS=(
    "lstm|"
    "ff|ppo.lstm=false"
    "lstm_dqninit|init_from_dqn=${DQN_INIT}"
    "lstm_curriculum|curriculum=1/3/3,4,5 promote_at=20/15 promote_window=200"
    "lstm_alive|reward.alive=0.0005"
)
NUM_JOBS=$(( ${#VARIANTS[@]} * ${#SEEDS[@]} ))

run_job() {
    local job=$1
    local variant=${VARIANTS[$(( job / ${#SEEDS[@]} ))]}
    local seed=${SEEDS[$(( job % ${#SEEDS[@]} ))]}
    local name=${variant%%|*}
    local overrides=${variant#*|}
    local run="${SWEEP}/${name}/seed${seed}"
    local dir="results/ppo/${run}"

    local set_args=()
    # shellcheck disable=SC2206  # split the override list into arguments
    [[ -n "$overrides" ]] && set_args+=($overrides)
    # shellcheck disable=SC2206
    [[ -n "${EXTRA_SET:-}" ]] && set_args+=(${EXTRA_SET})

    echo "============================================================"
    echo "Job $job/$((NUM_JOBS - 1)): variant=$name seed=$seed"
    echo "Overrides: ${set_args[*]:-(none)}"
    echo "============================================================"
    uv run python scripts/train_ppo.py \
        --config "$CONFIG" \
        --run-name "$run" \
        --seed "$seed" \
        ${set_args[@]+--set "${set_args[@]}"}

    for skill in "${EVAL_SKILLS[@]}"; do
        uv run python scripts/evaluate.py \
            --agent ppo \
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
