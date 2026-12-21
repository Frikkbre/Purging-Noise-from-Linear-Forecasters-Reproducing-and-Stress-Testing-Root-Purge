#!/bin/bash
# Main rerun: ETTh1, H=96, L=720, 10% of the training data, SpecLinear (frequency domain), official Weather/ETTh1 arguments.
# Modes: official (per-pass decay, sanity check, 300 steps), step (x0.9 per 62 steps = one full-data pass), constant.
# Run from anywhere; set PY to your python (needs torch). 4 runs in parallel.
HERE="$(cd "$(dirname "$0")" && pwd)"; ROOT="$(cd "$HERE/../.." && pwd)"; PY="${PY:-python3}"
export HERE ROOT PY
cd "$ROOT"; mkdir -p "$HERE/logs"
run() { mode=$1; lam=$2; seed=$3; steps=$4
  log="$HERE/logs/SpecLinear_H96_L720_frac0.1_${mode}_lam${lam}_seed${seed}.log"
  [ -s "$log" ] && grep -q end_train "$log" && return
  RP_DIR="$ROOT/external/RootPurge/RootPurge" RP_TRAIN_FRAC=0.1 RP_LR_MODE=$mode RP_PASS_STEPS=62 OMP_NUM_THREADS=1 \
  "$PY" "$HERE/robust_run_steplr.py" --task_name long_term_forecast --is_training 1 --root_path datasets/time_series/ETT-small/ --data_path ETTh1.csv --model_id ETTh1_${mode}_${lam}_${seed} --model SpecLinear --data ETTh1 --features M --seq_len 720 --label_len 0 --pred_len 96 --batch_size 128 --d_model 64 --enc_in 7 --dec_in 7 --c_out 7 --learning_rate 5e-4 --train_steps $steps --regu_coef $lam --seed $seed --dropout 0.0 > "$log" 2>&1
}
export -f run
{ echo "official 0.5 2021 300"
  for lam in 0 0.125 0.25 0.5; do for s in 2021 2022 2023 2024 2025; do echo "step $lam $s 5000"; done; done
  for s in 2021 2022 2023 2024 2025; do echo "constant 0 $s 5000"; done   # constant = step up to step 186, so only lambda=0 was run
} | xargs -P 4 -L 1 bash -c 'run $0 $1 $2 $3'
