#!/usr/bin/env bash
# Runs the whole project with one command:  ./run_all.sh
#   1. installs the Python environment (setup.sh)
#   2. downloads ETTh1, Weather and the paper's code, if they are not there already
#   3. runs all notebooks and saves the finished copies in executed/
#
# Only some of the tasks:  ./run_all.sh E D
#
# The saved runs in results/ are reused, so almost nothing is trained again. The exception is task C on a new computer:
# 64 Weather models are too large for git and are trained first, which takes about two hours on an M4 Pro.
# Everything else takes 10-15 minutes. Needs git, curl and uv.
set -euo pipefail
cd "$(dirname "$0")"

TASKS="${*:-E D B A C}"
export VENV_DIR="${VENV_DIR:-$HOME/.virtualenvs/Introduction-to-Machine-Learning-Portfolio}"
PY="$VENV_DIR/bin/python"

echo "== Python environment"
bash setup.sh

echo "== Data"
get_data() {        # file, address, expected SHA-256
  if [ ! -f "$1" ]; then
    mkdir -p "$(dirname "$1")"
    curl -fsSL --retry 3 "$2" | tr -d '\r' > "$1.part"      # the Weather file has Windows line endings
    mv "$1.part" "$1"
  fi
  "$PY" -c "import hashlib, sys; sys.exit(hashlib.sha256(open(sys.argv[1], 'rb').read()).hexdigest() != sys.argv[2])" "$1" "$3" \
    || { echo "$1 is not the file we used. Delete it and try again."; exit 1; }
  echo "$1 OK"
}
get_data datasets/time_series/ETT-small/ETTh1.csv \
  https://raw.githubusercontent.com/zhouhaoyi/ETDataset/main/ETT-small/ETTh1.csv \
  f18de3ad269cef59bb07b5438d79bb3042d3be49bdeecf01c1cd6d29695ee066
get_data datasets/time_series/weather/weather.csv \
  https://huggingface.co/datasets/thuml/Time-Series-Library/resolve/main/weather/weather.csv \
  9b2b19b13e342d9c9b9c51620d42b4be232df7fba30e7f5c4968b7c79ab138ad

echo "== The paper's code"
CODE=external/RootPurge
if [ ! -d "$CODE" ]; then
  git clone --quiet https://github.com/Wangzzzzzzzz/RootPurge.git "$CODE"
  git -C "$CODE" checkout --quiet 63973fc
fi
# The authors' RRR script goes through eight datasets. Task D only needs Weather at H = 96 and 336.
git -C "$CODE" show HEAD:Rank_Reduction/run_RRR.py | sed \
  -e 's/^file_names = .*/file_names = ["weather"]/' \
  -e 's/^pathes = .*/pathes = ["weather"]/' \
  -e 's/for o_dim in \[96, 192, 336, 720\]:/for o_dim in [96, 336]:/' > "$CODE/Rank_Reduction/run_RRR.py"
# The authors' code looks for the data in its own folders.
for data in {Rank_Reduction,RootPurge}/datasets/time_series/{ETT-small,weather}; do
  if [ ! -e "$CODE/$data" ]; then
    mkdir -p "$(dirname "$CODE/$data")"
    ln -s "$PWD/datasets/time_series/$(basename "$data")" "$CODE/$data"
  fi
done
echo "$CODE OK"

run() {
  echo "== $1"
  local start=$SECONDS
  "$PY" -m nbconvert --to notebook --execute --ExecutePreprocessor.timeout=-1 --ExecutePreprocessor.kernel_name=python3 \
    --log-level=ERROR --output-dir executed "$1"
  echo "   done in $(( (SECONDS - start) / 60 )) min $(( (SECONDS - start) % 60 )) s"
}

for task in $TASKS; do
  case "$task" in
    E) run "src/Task E/Task E: Reproduce on dataset 1.ipynb" ;;
    D) run "src/Task D/ReproduceOnDataset2.ipynb"
       run "src/Task D/ReproduceOnDataset2_RootPurge.ipynb"
       run "src/Task D/ReproduceOnDataset1_Robustness.ipynb"
       run "src/Task D/ReproduceOnDataset2_Robustness.ipynb" ;;
    B) run "src/Task B/Task B: Ridge, early stopping and 1D CNN.ipynb" ;;
    A) run "src/Task A/TaskA_Average_and_Significance.ipynb" ;;
    C) run "src/Task C/TaskC_Diagnosis.ipynb"           # first, because it trains the models that the next one uses
       run "src/Task C/TaskC_Uncertainty.ipynb" ;;
    *) echo "Unknown task: $task (use A, B, C, D or E)"; exit 1 ;;
  esac
done
echo "== Finished in $(( SECONDS / 60 )) min. The notebooks are in executed/."
