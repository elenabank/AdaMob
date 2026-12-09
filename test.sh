#!/usr/bin/env bash
# Reduced-scale functional test (CPU is enough). Run from the repository root:
#   ./test.sh                      # pipeline on the shipped preprocessed data
#   ./test.sh --with-preprocessing # additionally download + rebuild the data and compare
#
# Works in a separate dataset folder (Data/FunctionalTest), so cached models and outputs
# never mix with real runs in Data/Foursquare_NYC.
set -euo pipefail
cd "$(dirname "$0")"

DATASET=FunctionalTest
SRC=Data/Foursquare_NYC
WORK=Data/$DATASET
EXP=adamob_functional_test

# Everything printed is also saved to Data/logs/ (mounted in Docker, so it survives the container).
mkdir -p Data/logs
LOG=Data/logs/test_$(date +%Y%m%d_%H%M%S).log
exec > >(tee -a "$LOG") 2>&1
echo "Log: $LOG"
SECONDS=0
trap 'echo; echo "Total time: $((SECONDS / 60)) min $((SECONDS % 60)) s (log: $LOG)"' EXIT

step() { echo; echo "=== [$(date +%H:%M:%S)] $* ==="; }

if [[ "${1:-}" == "--with-preprocessing" ]]; then
    REBUILD=Data/_rebuild
    step "0/5 Download original Foursquare data and rebuild the preprocessed files"
    mkdir -p "$REBUILD/Foursquare_NYC/raw"
    python -m Data_Preprocessing.scripts.download_foursquare --out-dir "$REBUILD/Foursquare_NYC/raw"
    python -m Data_Preprocessing.scripts.preprocess --dataset Foursquare_NYC --data-root "$REBUILD"
    python -m Data_Preprocessing.scripts.compare_preprocessing "$SRC" "$REBUILD/Foursquare_NYC"
fi

step "1/5 Copy the shipped preprocessed data to $WORK"
rm -rf "$WORK"
mkdir -p "$WORK"
cp -r "$SRC/raw" "$SRC/mappings" "$SRC/embeddings" "$WORK/"

step "2/5 AdaMob perturbation (2 iterations, 5 epochs; configs/functional_test.json)"
python -m Perturbation.scripts.run_pipeline --dataset "$DATASET" --config configs/functional_test.json

step "3/5 Baseline: geo-indistinguishability, r = 200 m"
python -m Anonymisation_Baselines.scripts.run_pipeline --dataset "$DATASET" --method gi \
    --config configs/Foursquare_NYC/gi_200.json

step "4/5 Re-identification (LDA, S2TUL and TULER with 1 epoch; ScaleTUL only with a CUDA GPU)"
python -m Generalizability.run_all_models --dataset "$DATASET" --epochs 1 --experiments orig "$EXP" GI200

step "5/5 Utility"
python -m Utility_Tests.scripts.run_utility --dataset "$DATASET" --experiments "$EXP" GI200

step "Summary"
python - "$WORK" "$EXP" <<'PY'
import sys
from pathlib import Path

import pandas as pd

work, exp = Path(sys.argv[1]), sys.argv[2]
rows = []
for name in ["orig", exp, "GI200"]:
    df = pd.read_csv(work / "results/re-identification" / name / "summary.csv")
    df.insert(0, "data", name)
    rows.append(df[["data", "model", "acc@1", "acc@5", "entropy_mean"]])
print("Re-identification on the original test set (lower acc / higher entropy = more private):")
print(pd.concat(rows).to_string(index=False, float_format="%.3f"))
for name in [exp, "GI200"]:
    out = work / "results/utility_outputs_v2" / name
    stats = pd.read_csv(out / "statistical_utility_summary.csv")
    markov = pd.read_csv(out / "downstream_utility_summary.csv")
    print(f"\nUtility of {name} (Hellinger distance to original; lower = more similar):")
    print(stats[["metric", "hellinger_distance"]].to_string(index=False, float_format="%.3f"))
    print("Next-location prediction (Markov), original vs. perturbed training data:")
    cols = ["metric", "original_train_accuracy", "perturbed_train_accuracy"]
    print(markov[cols].to_string(index=False, float_format="%.3f"))
PY
echo
echo "Functional test finished. Outputs: $WORK/"
