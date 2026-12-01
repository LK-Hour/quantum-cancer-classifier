#!/usr/bin/env bash
# Reproduce every model and result of the project with PennyLane, in order. Logs go to artifacts/log_*.txt.
#   ./scripts/reproduce_all.sh          from the project root; ~12-16 h on a CPU, depending on free memory
#   ./scripts/reproduce_all.sh 3        resume from step 3 (earlier steps' outputs are kept)
# Worker processes: QCANCER_WORKERS (default: CPU cores - 2, at most 8, at most one per ~1.2 GB free memory).
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p artifacts
START=${1:-1}
step() { echo "$(date +%H:%M:%S) >>> $*"; }
py() {   # run a script unbuffered, drop PennyLane/Qiskit warnings, keep a log
  local log=$1; shift
  uv run python -u "$@" 2>&1 | grep --line-buffered -v Warning | tee "artifacts/$log"
}

if [ "$START" -le 1 ]; then step "1/6 6-qubit app models + noise/device study"
  py log_train_main_6qubit_models.txt scripts/train_main_6qubit_models.py; fi
if [ "$START" -le 2 ]; then step "2/6 6-12 qubit models + scaling study"
  py log_train_scaling_6to12_qubit_models.txt scripts/train_scaling_6to12_qubit_models.py; fi
if [ "$START" -le 3 ]; then step "3/6 error-mitigation study"
  py log_error_mitigation_study.txt scripts/run_error_mitigation_study.py; fi
if [ "$START" -le 4 ]; then step "4/6 error mitigation at 6-12 qubits"
  py log_error_mitigation_scaling_study.txt scripts/run_error_mitigation_scaling_study.py; fi
if [ "$START" -le 5 ]; then step "5/6 input check (out-of-distribution detector)"
  py log_fit_ood_detector.txt scripts/fit_ood_detector.py; fi
if [ "$START" -le 6 ]; then step "6/6 notebook experiments (results/ tables and figures)"
  ( cd notebooks && uv run jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=-1 \
      quantum_cancer_classification.ipynb ) 2>&1 | tee artifacts/log_notebook_run.txt; fi

step "extra: BreastMNIST resolution checks (about 20 min, report section 4.2.1)"
py log_compare_breast_resolution.txt scripts/compare_breast_resolution.py
py log_compare_breast_resolution_crossval.txt scripts/compare_breast_resolution_crossval.py

step "done"
