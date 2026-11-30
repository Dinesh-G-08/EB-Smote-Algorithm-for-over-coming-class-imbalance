#!/bin/sh
# Overlap study of the paper (Section IV-E, Table VIII): 10 artificial data sets with 10 % ... 100 % class overlap.
mkdir -p bin
javac -d bin src/*.java || exit 1
python3 overlap_study/make_overlap_datasets.py || exit 1
java -Xmx3g -cp bin EBSmote --evaluate --methods main --profile standard --out overlap_study/output "$@" \
  $(for f in overlap_study/datasets/overlap_*.csv; do printf '%s:1 ' "$f"; done)
python3 make_paper_tables.py --overlap overlap_study/output
