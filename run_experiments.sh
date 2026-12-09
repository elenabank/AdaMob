#!/usr/bin/env bash
# Full experiments of the paper on Data/Foursquare_NYC (a GPU is recommended). Run from the
# repository root, one or more stages at a time:
#   ./run_experiments.sh perturbation   # Experiment 2: AdaMob, all adamob_* configs
#   ./run_experiments.sh baselines      # Experiment 3: k-scale, GI, BPUCAL
#   ./run_experiments.sh reid           # Experiment 4: re-identification of all outputs
#   ./run_experiments.sh utility        # Experiment 5: utility of all outputs
#   ./run_experiments.sh all            # all four in this order
#
# The output is saved to Data/logs/experiments_<date>_<time>.log, and the runtime of every
# run to Data/logs/experiments_times.csv. Perturbation runs resume after the last completed
# iteration; baselines, re-identification and utility are recomputed.
set -euo pipefail
cd "$(dirname "$0")"

[[ $# -gt 0 ]] || { sed -n '2,8p' "$0"; exit 1; }

DATASET=Foursquare_NYC
CONFIGS=configs/$DATASET

mkdir -p Data/logs
LOG=Data/logs/experiments_$(date +%Y%m%d_%H%M%S).log
TIMES=Data/logs/experiments_times.csv
[[ -f "$TIMES" ]] || echo "stage,experiment,seconds,status,finished" > "$TIMES"
exec > >(tee -a "$LOG") 2>&1
FAILED_RUNS=()
echo "Log: $LOG"

# Run a command, print and record its runtime.
timed() {
    local stage=$1 exp=$2; shift 2
    echo; echo "=== [$(date +%H:%M:%S)] $stage: $exp ==="
    local start=$SECONDS status=ok
    # A failed run is recorded and the remaining runs continue.
    "$@" || { status=FAILED; FAILED_RUNS+=("$stage $exp"); }
    local secs=$((SECONDS - start))
    echo "--- $stage $exp $status after $((secs / 60)) min $((secs % 60)) s"
    echo "$stage,$exp,$secs,$status,$(date +%Y-%m-%dT%H:%M:%S)" >> "$TIMES"
}

# experiment_name of the given config files
names() { python -c 'import json, sys; print(" ".join(json.load(open(f))["experiment_name"] for f in sys.argv[1:]))' "$@"; }

ADAMOB=$(names "$CONFIGS"/adamob_*.json)
BASELINES=$(names "$CONFIGS"/kscale_*.json "$CONFIGS"/gi_*.json "$CONFIGS"/bpucal_*.json)

perturbation() {
    for cfg in "$CONFIGS"/adamob_*.json; do
        timed perturbation "$(basename "$cfg" .json)" \
            python -m Perturbation.scripts.run_pipeline --dataset "$DATASET" --config "$cfg"
    done
}

baselines() {
    local method
    for cfg in "$CONFIGS"/kscale_*.json "$CONFIGS"/gi_*.json "$CONFIGS"/bpucal_*.json; do
        method=$(python -c 'import json, sys; print(json.load(open(sys.argv[1]))["method"])' "$cfg")
        timed baselines "$(basename "$cfg" .json)" \
            python -m Anonymisation_Baselines.scripts.run_pipeline --dataset "$DATASET" \
            --method "$method" --config "$cfg"
    done
}

reid() {
    for exp in orig $ADAMOB $BASELINES; do
        timed reid "$exp" \
            python -m Generalizability.run_all_models --dataset "$DATASET" --experiments "$exp"
    done
}

utility() {
    for exp in $ADAMOB $BASELINES; do
        timed utility "$exp" \
            python -m Utility_Tests.scripts.run_utility --dataset "$DATASET" --experiments "$exp"
    done
}

for stage in "$@"; do
    case $stage in
        perturbation|baselines|reid|utility) $stage ;;
        all) perturbation; baselines; reid; utility ;;
        *) echo "Unknown stage: $stage"; exit 1 ;;
    esac
done
echo; echo "Done. Runtimes: $TIMES"
if [[ ${#FAILED_RUNS[@]} -gt 0 ]]; then
    printf 'FAILED: %s\n' "${FAILED_RUNS[@]}"
    exit 1
fi
