#!/bin/bash
#SBATCH --job-name=dqn-eval-skills
#SBATCH --output=logs/eval_skills_%A_%a.out
#SBATCH --error=logs/eval_skills_%A_%a.err
#SBATCH --time=02:00:00
#SBATCH --mem=8G
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:1
#SBATCH --array=0-8
# ──────────────────────────────────────────────────────────────────────
# Evaluate the best DQN agents (fs2, fs4, fs8) on skill levels 1, 3, 5
# and record one example episode per combination.
#
# Array mapping (9 jobs):
#   0: fs2  skill1    3: fs4  skill1    6: fs8  skill1
#   1: fs2  skill3    4: fs4  skill3    7: fs8  skill3
#   2: fs2  skill5    5: fs4  skill5    8: fs8  skill5
# ──────────────────────────────────────────────────────────────────────

# --- PulseAudio / XDG fix for headless SLURM nodes ---
unset XDG_RUNTIME_DIR
export PULSE_SERVER=none

# --- Navigate to project root ---
cd "${SLURM_SUBMIT_DIR:-.}"

# --- Agent / skill grid ---
AGENTS=(fs2 fs4 fs8)
SKILLS=(1 3 5)
FRAME_SKIPS=(2 4 8)

AGENT_IDX=$(( SLURM_ARRAY_TASK_ID / 3 ))
SKILL_IDX=$(( SLURM_ARRAY_TASK_ID % 3 ))

AGENT=${AGENTS[$AGENT_IDX]}
SKILL=${SKILLS[$SKILL_IDX]}
FS=${FRAME_SKIPS[$AGENT_IDX]}

CHECKPOINT_DIR="results/dqn/${AGENT}"
CHECKPOINT="best.pt"

echo "============================================================"
echo "Job $SLURM_ARRAY_TASK_ID: agent=$AGENT  frame_skip=$FS  skill=$SKILL"
echo "Checkpoint: ${CHECKPOINT_DIR}/seed0/${CHECKPOINT}"
echo "============================================================"

# ── 1. Evaluation (100 episodes) ──────────────────────────────────────
echo ""
echo ">>> Running evaluation ..."
uv run python scripts/evaluate.py \
    --agent dqn \
    --checkpoint-dir "$CHECKPOINT_DIR" \
    --checkpoint "$CHECKPOINT" \
    --seeds 0 \
    --episodes 100 \
    --frame-skip "$FS" \
    --skill "$SKILL"

# ── 2. Record one example episode ─────────────────────────────────────
RECORD_DIR="results/dqn/${AGENT}/recordings"
mkdir -p "$RECORD_DIR"

echo ""
echo ">>> Recording example episode ..."
uv run python scripts/run_agent.py \
    --agent dqn \
    --checkpoint "${CHECKPOINT_DIR}/seed0/${CHECKPOINT}" \
    --episodes 1 \
    --frame-skip "$FS" \
    --skill "$SKILL" \
    --seed 42 \
    --record "${RECORD_DIR}/skill${SKILL}.mp4"

echo ""
echo ">>> Done: agent=$AGENT  skill=$SKILL"
