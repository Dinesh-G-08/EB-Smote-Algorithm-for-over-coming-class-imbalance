#!/bin/sh
# Verification of the implementation (needs python3 with numpy, pandas, scipy, scikit-learn):
#   1  binary metrics (Type I / II, precision, AUROC, AUPRC) against scikit-learn      - 2152 test cases
#   2  multiclass metrics (macro Type I / II, precision, F1, G-mean, AUPRC, AUROC)     - 900 test cases
#   3  multiclass decision tree against scikit-learn
#   4  MC-EB-SMOTE: border sets, class sizes, convex-combination property, K = 2 equals the binary method
#   5  the result tables of a finished run, recomputed independently from all_datasets_detailed.csv
mkdir -p bin
javac -d bin src/*.java tests/*.java || exit 1
python3 tests/verify_metrics.py      || exit 1
python3 tests/verify_mc_metrics.py   || exit 1
python3 tests/verify_mc_tree.py      || exit 1
python3 tests/verify_mc_algorithm.py || exit 1
[ -f "${1:-results_27_datasets}/all_datasets_detailed.csv" ] && python3 verify/verify_results.py "${1:-results_27_datasets}"
