#!/bin/sh
# Complete experiment of the paper on EVERY .csv in ./datasets:
#   all 10 comparison methods + the 4 ablation variants, 3 classifiers, all metrics,
#   results of all datasets together in output/*.csv (Tables III-VII, Fig. 5).
#
#   ./run_all.sh                         standard profile (3 splits, tuned)
#   ./run_all.sh --profile quick         fast check
#   ./run_all.sh --profile paper         paper protocol (10 x 10 repetitions) - very slow
#   ./run_all.sh --resume                continue an interrupted run
#   ./run_all.sh --max-samples 8000      subsample the biggest datasets (much faster)
# Any option of ./run.sh --help can be added.
mkdir -p bin
javac -d bin src/*.java || exit 1
java -Xmx4g -cp bin EBSmote --evaluate --methods all "$@"
