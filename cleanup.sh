#!/bin/bash
# Run this locally after checking out the cleanup-for-arxiv branch
# to remove files that can't be deleted via the GitHub API.
#
# Usage: git checkout cleanup-for-arxiv && bash cleanup.sh

set -e

echo "Removing throwaway scripts..."
git rm -f 1.py query.py 2>/dev/null || true

echo "Removing __pycache__..."
git rm -rf __pycache__/ 2>/dev/null || true

echo "Removing duplicate nested directory..."
git rm -rf cstar-detect/ 2>/dev/null || true

echo "Removing NEAT database..."
git rm -f cstar_data.db 2>/dev/null || true

echo "Removing old checkpoints..."
git rm -rf checkpoints/ 2>/dev/null || true

echo "Removing old/superseded results..."
git rm -f results/best_agent.pt 2>/dev/null || true
git rm -f results/best_agent.pt.npz 2>/dev/null || true
git rm -f results/cstar_results.png 2>/dev/null || true
git rm -f results/cstar_run*.png 2>/dev/null || true
git rm -f results/group_selection.json 2>/dev/null || true
git rm -f results/metrics_log.json 2>/dev/null || true
git rm -f results/multiagent_history.json 2>/dev/null || true
git rm -f results/multiagent_results.png 2>/dev/null || true
git rm -f results/signal_metrics.json 2>/dev/null || true

echo "Removing saved agent weights (not needed for reproducibility)..."
git rm -f results/*_agent.pt.npz 2>/dev/null || true

echo "Moving legacy NEAT/HyperNEAT code..."
mkdir -p legacy/evolution legacy/metrics

git mv run.py legacy/ 2>/dev/null || true
git mv hyperneat.py legacy/ 2>/dev/null || true
git mv gpu_evaluator.py legacy/ 2>/dev/null || true
git mv storage.py legacy/ 2>/dev/null || true
git mv analyze.py legacy/ 2>/dev/null || true
git mv neat_config.ini legacy/ 2>/dev/null || true
git mv cppn_config.ini legacy/ 2>/dev/null || true

# Move evolution/ and metrics/ contents into legacy/
if [ -d evolution ]; then
    cp -r evolution/* legacy/evolution/ 2>/dev/null || true
    git rm -rf evolution/ 2>/dev/null || true
    git add legacy/evolution/
fi

if [ -d metrics ]; then
    cp -r metrics/* legacy/metrics/ 2>/dev/null || true
    git rm -rf metrics/ 2>/dev/null || true
    git add legacy/metrics/
fi

echo ""
echo "Cleanup complete. Review with 'git status' then:"
echo "  git commit -m 'Remove junk files, move legacy code to legacy/'"
echo "  git push origin cleanup-for-arxiv"
