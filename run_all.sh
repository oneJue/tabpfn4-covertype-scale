#!/usr/bin/env bash
# One entry point for both cases. Reporting never enters the hosted inference path.
set -euo pipefail
root=$(cd "$(dirname "$0")" && pwd -P)
usage() {
  cat <<'HELP'
./run_all.sh                                Rebuild both published reports offline
./run_all.sh report [all|taxi|covertype]    Rebuild one or both (no API key)
./run_all.sh paid [all|taxi|covertype] [--data /path/to/taxi.parquet]
                                            Run new hosted predictions under reruns/
Resume: use the printed RERUN_DIR command with the same scope. Check any ambiguous
request against account usage before retrying. Never start a new directory to resume.
Requires Python 3.12 + requirements.lock. Set PYTHON to select an interpreter;
only paid mode requires TABPFN_TOKEN. See media/README.md to rebuild the film.
HELP
}
fail() { printf '%s\n' "$*" >&2; exit 2; }
mode=${1:-report}; scope=${2:-all}
case "$mode" in -h|--help) usage; exit 0;; report|paid) ;; *) usage >&2; exit 2;; esac
case "$scope" in cover) scope=covertype;; all|taxi|covertype) ;; *) usage >&2; exit 2;; esac
selected() { [[ $scope == all || $scope == "$1" ]]; }

data="$root/.data/yellow_tripdata_2024-01.parquet"
if (( $# > 2 )); then
  [[ $mode == paid && $scope != covertype && $# == 4 && $3 == --data && -f $4 ]] || fail 'Expected paid taxi/all --data PATH to an existing file.'
  data=$(cd "$(dirname "$4")" && pwd -P)/$(basename "$4")
fi
py=${PYTHON:-$root/.venv/bin/python}
if [[ -z ${PYTHON:-} && ! -x $py ]]; then py=python3; fi
py=$("$py" -c 'import sys; print(sys.executable)')
cover_data=${COVERTYPE_DATA_DIR:-$root/.data}
[[ $cover_data == /* ]] || cover_data="$PWD/$cover_data"
cd "$root"
export MPLBACKEND=Agg

if [[ $mode == report ]]; then
  if selected taxi; then
    "$py" -m cases.taxi.experiment report
    "$py" -m cases.taxi.slices
  fi
  if selected covertype; then
    "$py" -m cases.covertype.report
    "$py" -m cases.covertype.comparison
  fi
  if [[ $scope == all ]]; then "$py" media/overview.py; fi
  exit 0
fi

: "${TABPFN_TOKEN:?Export TABPFN_TOKEN for paid inference}"
if [[ -n ${RERUN_DIR:-} ]]; then
  out=$(cd "$RERUN_DIR" && pwd -P)
  [[ $(dirname "$out") == "$root/reruns" && -f $out/.scope && $(cat "$out/.scope") == "$scope" && -d $out/src/cases ]] || fail 'Resume requires the original run directory, case scope and saved source tree.'
else
  mkdir -p reruns
  out=$(mktemp -d "$root/reruns/run.XXXXXXXX")
  printf '%s\n' "$scope" > "$out/.scope"
  # Snapshot code only. Never copy published results, raw data or credentials.
  for name in taxi covertype; do
    if selected "$name"; then
      mkdir -p "$out/src/cases/$name"
      cp "cases/$name/"*.py "$out/src/cases/$name/"
    fi
  done
fi
printf 'Paid outputs: %s\nResume: RERUN_DIR=%q ./run_all.sh paid %s' "$out" "$out" "$scope"
if (( $# == 4 )); then printf ' --data %q' "$data"; fi
printf '\n'
cd "$out/src"
if selected covertype; then
  cover_args=(--data-dir "$cover_data" --results-dir "$out/covertype/results")
  "$py" -m cases.covertype.experiment "${cover_args[@]}" --tag main
  "$py" -m cases.covertype.experiment "${cover_args[@]}" --tag baseline35 --model-path v3.5_default --api-model-version v3.5
fi
if selected taxi; then
  taxi_output="$out/taxi/results"
  "$py" -m cases.taxi.experiment run --data "$data" --cache "$out/taxi/checkpoints" --output "$taxi_output"
  "$py" -m cases.taxi.slices --results-dir "$taxi_output"
fi
