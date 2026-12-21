#!/usr/bin/env bash
set -euo pipefail

mkdir -p logs/practice2
python3 -u train.py --help | grep -q -- '--learning-rate'

evaluate() {
    local run=$1
    local checkpoint=$2
    python3 -u inference.py --checkpoint "$checkpoint" --episodes 10 --seed 42 \
        --record "logs/practice2/$run.mp4" | tee "logs/practice2/$run-eval.txt"
    grep -Eq 'success rate = [0-9]+/10' "logs/practice2/$run-eval.txt"
}

train() {
    local run=$1
    shift
    if [[ ! -s "logs/$run/model_1000.pt" ]]; then
        python3 -u train.py --exp_name "$run" --seed 1 --max_iters 1001 "$@" \
            | tee "logs/practice2/$run-train.txt"
    fi
    evaluate "$run" "logs/$run/model_1000.pt"
}

if [[ ! -s logs/baseline/model_1000.pt ]]; then
    train baseline --num_envs 4096
else
    evaluate baseline logs/baseline/model_1000.pt
fi
train scale_2048 --num_envs 2048
train box_target_strong --num_envs 4096 --box-target 40
train qpos_strong --num_envs 4096 --robot-target-qpos 30
train lr_0003 --num_envs 4096 --learning-rate 0.0003
