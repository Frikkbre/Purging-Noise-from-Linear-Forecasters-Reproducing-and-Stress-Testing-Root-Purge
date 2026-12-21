#!/bin/bash
# Check of the early-stopping resolution: the step schedule with validation every 10 steps (official: 50), 1000 steps.
HERE="$(cd "$(dirname "$0")" && pwd)"; ROOT="$(cd "$HERE/../.." && pwd)"; PY="${PY:-python3}"
export HERE ROOT PY
cd "$ROOT"; mkdir -p "$HERE/logs"
run() { lam=$1; seed=$2
  log="$HERE/logs/SpecLinear_H96_L720_frac0.1_stepval10_lam${lam}_seed${seed}.log"
  [ -s "$log" ] && grep -q end_train "$log" && return
  RP_DIR="$ROOT/external/RootPurge/RootPurge" RP_TRAIN_FRAC=0.1 RP_LR_MODE=step RP_PASS_STEPS=62 RP_VAL_EVERY=10 OMP_NUM_THREADS=1 \
  "$PY" "$HERE/robust_run_steplr.py" --task_name long_term_forecast --is_training 1 --root_path datasets/time_series/ETT-small/ --data_path ETTh1.csv --model_id ETTh1_v10_${lam}_${seed} --model SpecLinear --data ETTh1 --features M --seq_len 720 --label_len 0 --pred_len 96 --batch_size 128 --d_model 64 --enc_in 7 --dec_in 7 --c_out 7 --learning_rate 5e-4 --train_steps 1000 --regu_coef $lam --seed $seed --dropout 0.0 > "$log" 2>&1
}
export -f run
for lam in 0 0.125 0.25 0.5; do for s in 2021 2022 2023 2024 2025; do echo "$lam $s"; done; done | xargs -P 4 -L 1 bash -c 'run $0 $1'
