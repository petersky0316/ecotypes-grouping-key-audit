#!/usr/bin/env bash
# Reproduce every table, figure and log in this repository.
#   ./run_all.sh            full run (writes out/, figs/, logs/)
#   ./run_all.sh --from N   resume after stage N (prints stage numbers)
#   ./run_all.sh --list     print the stage list and exit
# Stages run in dependency order: each stage reads only artefacts written by an
# earlier stage, so a failure aborts rather than leaving a figure built on a
# stale table.
set -euo pipefail
cd "$(dirname "$0")"

PY="${PYTHON:-}"
if [ -z "$PY" ]; then
  for cand in "$HOME/miniconda3/envs/pheno/bin/python" "$(command -v python3 || true)"; do
    if [ -n "$cand" ] && "$cand" -c "import pandas, sklearn, matplotlib" >/dev/null 2>&1; then
      PY="$cand"
      break
    fi
  done
fi
if [ -z "$PY" ]; then
  echo "no interpreter with pandas+sklearn+matplotlib found; set PYTHON=/path/to/python" >&2
  exit 3
fi
# The logistic-regression solver's reduction order follows the BLAS thread count, so an
# unpinned run is not bit-reproducible across machines (measured: coefficients change,
# macro-F1 can also shift at low order). The initial tables were produced under
# this value; override with OMP_NUM_THREADS=n ./run_all.sh.
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-8}"
echo "using interpreter: $PY"
# nproc follows OMP_NUM_THREADS once it is set, so --all is the only way to record the
# machine's real core count next to the pinned one.
echo "environment: cpus=$(nproc --all) OMP_NUM_THREADS=$OMP_NUM_THREADS"
mkdir -p out figs logs

STAGES=(
  "audit.py               # identity reconciliation, split coverage -> out/A1..J2"
  "exp.py                 # protocol grid + paired CIs inputs      -> out/EXP_results"
  "exp_paired_ci.py       # plant-clustered paired bootstrap        -> out/EXP_paired_ci"
  "exp_tost.py            # TOST equivalence of the released key    -> out/EXP_equivalence"
  "exp_drift.py           # legacy and class-specific plant-count controls -> out/EXP_drift*"
  "sim.py                 # leakage-injection gradient              -> out/SIM_inflation_grid"
  "sim_keys.py            # fragment/merge key injection            -> out/SIM_keyintegrity"
  "sim_keys_groups.py     # specimen and split-key census under errors -> out/SIM_keyintegrity_groups"
  "sim_matched.py         # capacity-matched calibration grid       -> out/SIM_matched_grid"
  "sim_coverage.py        # iid vs clustered coverage, three models -> out/SIM_coverage{,_knn}"
  "sim_detect.py          # detector recall on distinct-frame leaks -> out/SIM_detectability"
  "diagnose.py            # detector census against the verified leak -> out/DIAG_*"
  "external_chronoroot.py # external replication census             -> out/EXT_*"
  "stats_finalize.py      # alignment, precision, Holm families     -> out/FINAL_*"
  "make_figs.py           # 10 figures + 6 tables + the claim ledger -> figs/, logs/figs.log"
)

list_only=0
start=0
while [ $# -gt 0 ]; do
  case "$1" in
    --list) list_only=1; shift ;;
    --from) start="$2"; shift 2 ;;
    *) echo "unknown argument: $1" >&2; exit 2 ;;
  esac
done

run_stage() {  # run_stage <python-script> <log-name> [VAR=val ...]
  local script="$1" log="$2"
  shift 2
  local t0=$SECONDS rc=0
  set +e
  env "$@" "$PY" "$script" >"$log" 2>&1
  rc=$?
  set -e
  if [ "$rc" != 0 ]; then
    echo "=== $script FAILED (rc=$rc) after $((SECONDS - t0))s  log: $log" >&2
    tail -n 20 "$log" >&2
    exit "$rc"
  fi
  echo "    ok  $script -> $log  $((SECONDS - t0))s"
  tail -n 2 "$log"
}

for i in "${!STAGES[@]}"; do
  n=$((i + 1))
  script="${STAGES[$i]%% *}"
  if [ "$list_only" = 1 ]; then
    printf '%2d  %s\n' "$n" "${STAGES[$i]}"
    continue
  fi
  if [ "$n" -le "$start" ]; then continue; fi
  echo "=== stage $n/${#STAGES[@]}  $script"
  case "${script%.py}" in
    # The two logs the manuscript cites by name: figs.log is the printed claim
    # ledger, external.log the ChronoRoot census.
    make_figs)           run_stage "$script" logs/figs.log ;;
    external_chronoroot) run_stage "$script" logs/external.log ;;
    # Coverage is measured in two waves because the memorising k-NN arm is far
    # slower per repeat; stats_finalize.py and make_figs.py read both files.
    sim_coverage)
      run_stage "$script" logs/sim_coverage.log
      run_stage "$script" logs/sim_coverage_knn.log \
        PHENO_COV_MODELS=KNN_memorize PHENO_COV_OUT=SIM_coverage_knn.csv
      ;;
    *) run_stage "$script" "logs/${script%.py}.log" ;;
  esac
done

if [ "$list_only" = 0 ]; then
  echo "=== all stages complete"
  echo "figures: $(ls figs/*.pdf | wc -l) pdf / $(ls out/*.csv | wc -l) csv"
fi
