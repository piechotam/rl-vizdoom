#!/bin/bash
# ──────────────────────────────────────────────────────────────────────
# Run all DQN evaluations + recordings locally (no SLURM required).
# Usage:  bash scripts/eval_skills_local.sh
# ──────────────────────────────────────────────────────────────────────
set -euo pipefail
cd "$(dirname "$0")/.."

AGENTS=(fs2 fs4 fs8)
SKILLS=(1 3 5)
FRAME_SKIPS=(2 4 8)

for i in "${!AGENTS[@]}"; do
    AGENT=${AGENTS[$i]}
    FS=${FRAME_SKIPS[$i]}
    CHECKPOINT_DIR="results/dqn/${AGENT}"

    for SKILL in "${SKILLS[@]}"; do
        echo ""
        echo "============================================================"
        echo "Agent: $AGENT  |  frame_skip: $FS  |  skill: $SKILL"
        echo "============================================================"

        # Evaluation
        echo ">>> Evaluating (100 episodes) ..."
        uv run python scripts/evaluate.py \
            --agent dqn \
            --checkpoint-dir "$CHECKPOINT_DIR" \
            --checkpoint best.pt \
            --seeds 0 \
            --episodes 100 \
            --frame-skip "$FS" \
            --skill "$SKILL"

        # Recording
        RECORD_DIR="results/dqn/${AGENT}/recordings"
        mkdir -p "$RECORD_DIR"

        echo ">>> Recording example episode ..."
        uv run python scripts/run_agent.py \
            --agent dqn \
            --checkpoint "${CHECKPOINT_DIR}/seed0/best.pt" \
            --episodes 1 \
            --frame-skip "$FS" \
            --skill "$SKILL" \
            --seed 42 \
            --record "${RECORD_DIR}/skill${SKILL}.mp4"
    done
done

echo ""
echo "============================================================"
echo "All evaluations and recordings complete!"
echo ""
echo "Results layout:"
for AGENT in "${AGENTS[@]}"; do
    for SKILL in "${SKILLS[@]}"; do
        echo "  results/dqn/${AGENT}/eval_skill${SKILL}/  (episodes.csv, summary.json)"
    done
    echo "  results/dqn/${AGENT}/recordings/skill{1,3,5}.mp4"
done
echo "============================================================"
