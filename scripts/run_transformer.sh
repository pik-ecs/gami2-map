#!/usr/bin/env bash
# Run train-transformer for every model below, one after another. The settings below are the
# experiment: edit them between rounds. Model defaults, search ranges, early stopping and
# pruning are in src/gami2_map/models/config.py; the data and the tuning metric in
# tasks_settings.py. From the project root:
#
#     bash scripts/run_transformer.sh
#     bash scripts/run_transformer.sh --trials 1     (extra options go to every run, e.g. a quick test)
#
# Each run's output goes to logs/transformer/<timestamp>/<model>.log; results go to
# results/<task>/transformer-<model>/<timestamp>/ as usual. A failed run is reported and skipped.

set -uo pipefail
source "$(dirname "$0")/common.sh"

# ---- Settings -----------------------------------------------------------------------------

TASK="inout"

# Any of config.py's TRANSFORMER checkpoints: bert, scibert, bge-base, climatebert, modernbert
MODELS=(scibert)

VALIDATION_ONLY=true

# true: also save the best settings' predicted include probability for every validation paper
# (out-of-fold with CV) to oof_predictions.csv in the run folder, for choosing a threshold
SAVE_PREDICTIONS=false

# How each trial is scored: holdout (one train / validation) or cv<n> (mean over n folds).
# Each trial trains n times with CV, so cv5 costs 5x a holdout trial
SPLIT="cv5"

TRIALS=15

EARLY_STOPPING_PATIENCE="2"

# Pruning only works with holdout; it is skipped for cv<n>
PRUNE_FROM_EPOCH=""

# Per model --set options, e.g. the learning-rate range found on holdout. A low,high range is
# searched (log scale), [a,b] are choices, one value fixes it. Empty: config.py's search space
search_for() {
    case "$1" in
        # bert) echo --set learning_rate=1e-5,3e-5 ;;
        # scibert) echo --set learning_rate=1e-5,3e-5 ;;
        # climatebert) echo --set learning_rate=1e-5,3e-5 ;;
        # modernbert) echo --set learning_rate=[3e-5,5e-5,8e-5] ;;
        *) ;;
    esac
}

#EXTRA_ARGS=(--set learning_rate=1e-5,5e-5 --set epochs=12)

# -------------------------------------------------------------------------------------------

model_args() {
    echo --trials "$TRIALS"
    echo --split "$SPLIT"
    search_for "$1"
    [[ -n $EARLY_STOPPING_PATIENCE ]] && echo --early-stopping-patience "$EARLY_STOPPING_PATIENCE"
    [[ -n $PRUNE_FROM_EPOCH ]] && echo --prune-from-epoch "$PRUNE_FROM_EPOCH"
    return 0
}

EXTRA_ARGS+=("$@")
run_models train-transformer transformer "${MODELS[@]}"
