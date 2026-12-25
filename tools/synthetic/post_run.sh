#!/bin/bash
# Review figures of a finished run, in one go:
#   1. merged figures (tools/merger.sh), in MERGED_DIR/MERGED_<run>;
#   2. synth only: the merged figures sorted by what happened to the region
#      holding the true optimum (sort_by_region.py), in by_region/;
#   3. relevant regions (plot_regions.py), in relevant_regions/;
#   4. noise windows (noise_windows.py), in noise_windows/.
#
# Usage:
#   tools/synthetic/post_run.sh synth RUN DATASET MERGED_DIR
#   tools/synthetic/post_run.sh prod  RUN DATA    MERGED_DIR
#
# RUN is the run directory from loop_bl.sbatch, DATASET the synthetic
# set it ran on, DATA the folder of real signals, MERGED_DIR the parent
# of the MERGED_<run> folders. Run it from the repository root, with the
# project venv active or its interpreter in $PYTHON, at the commit that
# made the run.

set -euo pipefail

if [ $# -ne 4 ] || { [ "$1" != synth ] && [ "$1" != prod ]; }; then
  sed -n '9,11p' "$0"
  exit 1
fi
kind=$1
run=$(realpath "$2")
src=$(realpath "$3")
mdir=$(realpath "$4")
repo=$(pwd)
py=${PYTHON:-python}
export PYTHONPATH="$repo${PYTHONPATH:+:$PYTHONPATH}"
out=$mdir/MERGED_$(basename "$run")

(cd "$mdir" && bash "$repo/tools/merger.sh" "$run")
if [ "$kind" = synth ]; then
  "$py" tools/synthetic/sort_by_region.py --run "$run" --merged "$out"
  "$py" tools/synthetic/plot_regions.py synth --dataset "$src" \
      --out "$out/relevant_regions"
  "$py" tools/synthetic/noise_windows.py synth --dataset "$src" \
      --out "$out/noise_windows"
else
  "$py" tools/synthetic/plot_regions.py prod --data "$src" \
      --out "$out/relevant_regions"
  "$py" tools/synthetic/noise_windows.py prod --data "$src" \
      --out "$out/noise_windows"
fi
echo "done: $out"
