#!/bin/sh
# Multiclass experiment (MC-EB-SMOTE, the extension of this project) on every .csv in ./datasets_multiclass:
#   class label in the LAST column (any text or number), numeric features, header row.
#   9 methods + 2 ablation variants, 3 classifiers, macro metrics; one file per table in <out>/tables.
#
#   ./run_multiclass.sh                              standard profile, 10 splits
#   ./run_multiclass.sh --profile quick              fast check
#   ./run_multiclass.sh --splits 10 --os-seeds 2     more repetitions
#   ./run_multiclass.sh --out my_results datasets_multiclass/glass.csv
# Algorithms only (no experiment):  java -cp bin EBSmote --multiclass datasets_multiclass/glass.csv
mkdir -p bin
javac -d bin src/*.java || exit 1
case "$*" in
  *.csv*) java -Xmx3g -cp bin EBSmote --multiclass --evaluate --methods all --splits 10 --out results_multiclass "$@" ;;
  *)      java -Xmx3g -cp bin EBSmote --multiclass --evaluate --methods all --splits 10 --out results_multiclass "$@" datasets_multiclass ;;
esac
