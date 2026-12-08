#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
usage() {
  cat <<'HELP'
./run_all.sh                         Render published results offline (default)
./run_all.sh report [all|cover|taxi]  Render selected tables and figures
./run_all.sh paid [all|cover|taxi] [--data /path/to/taxi.parquet]
                                     Run hosted inference in a fresh reruns/ directory
Resume: RERUN_DIR=reruns/run.XXXXXXXX ./run_all.sh paid <same scope> [--data ...]
Completed records/checkpoints are reused. Inspect any pending/ambiguous request
against account usage before retrying it; never start a fresh directory to resume.

Use a Python 3.12 environment with requirements.lock installed. Set PYTHON to
select its interpreter. Only paid mode requires TABPFN_TOKEN. Video is separate.
HELP
}
case "${1:-report}" in
  --help|-h) usage; exit 0 ;;
  paid|report) mode=${1:-report} ;;
  *) usage >&2; exit 2 ;;
esac
scope=${2:-all}
case "$scope" in all|cover|taxi) ;; *) usage >&2; exit 2 ;; esac
py=${PYTHON:-python3}
if [[ -z ${PYTHON:-} && -x .venv/bin/python ]]; then py=.venv/bin/python; fi
py=$("$py" -c 'import sys; print(sys.executable)')
export MPLBACKEND=Agg
if [[ $mode == report ]]; then
  [[ $# -le 2 ]] || { usage >&2; exit 2; }
  if [[ $scope != taxi ]]; then "$py" make_report.py; "$py" make_comparison.py; fi
  if [[ $scope != cover ]]; then
    if [[ -f taxi.py && -f results/taxi/summary.json ]]; then
      "$py" taxi.py report
      "$py" taxi_slices.py
      if [[ $scope == all ]]; then "$py" make_video.py; fi
    else
      [[ $scope == taxi ]] && { echo "Missing complete results/taxi inputs for offline taxi report" >&2; exit 1; }
      echo "Taxi inputs absent. Rebuilt Covertype tables only; day1_overview.png requires results/taxi/summary.json." >&2
    fi
  fi
  exit 0
fi
: "${TABPFN_TOKEN:?Export TABPFN_TOKEN for paid inference}"
data_args=()
if [[ $# -gt 2 ]]; then
  [[ $# == 4 && $3 == --data && $scope != cover && -f $4 ]] || { usage >&2; exit 2; }
  data_args=(--data "$(cd "$(dirname "$4")" && pwd)/$(basename "$4")")
fi
if [[ $scope != cover && ! -f taxi.py ]]; then echo 'Missing taxi.py' >&2; exit 1; fi
mkdir -p reruns
if [[ -n ${RERUN_DIR:-} ]]; then
  out=$(cd "$RERUN_DIR" && pwd -P)
  [[ "$(dirname "$out")" == "$(cd reruns && pwd -P)" && -f "$out/.scope" && "$(cat "$out/.scope")" == "$scope" ]] || {
    echo 'Resume requires the original reruns directory and scope.' >&2; exit 2; }
else
  out=$(mktemp -d "$PWD/reruns/run.XXXXXXXX")
  echo "$scope" > "$out/.scope"
  cp run_experiment.py "$out/"
  if [[ $scope != cover ]]; then cp taxi.py taxi_slices.py "$out/"; fi
fi
printf 'Paid inference outputs: %s/results\nResume: RERUN_DIR=%q ./run_all.sh paid %s' "$out" "$out" "$scope"
if [[ ${#data_args[@]} -gt 0 ]]; then printf ' %q' "${data_args[@]}"; fi
printf '\n'
export COVERTYPE_DATA_DIR=${COVERTYPE_DATA_DIR:-$PWD/.data}
cd "$out"
if [[ $scope != taxi ]]; then
  "$py" run_experiment.py --tag main
  "$py" run_experiment.py --model-path v3.5_default --api-model-version v3.5 --tag baseline35
fi
if [[ $scope != cover ]]; then
  for stage in prepare quote run; do "$py" taxi.py "$stage" ${data_args[@]+"${data_args[@]}"}; done
  "$py" taxi.py report
  "$py" taxi_slices.py
fi
