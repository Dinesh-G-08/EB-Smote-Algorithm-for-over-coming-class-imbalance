#!/bin/sh
# Compile and run. Without --evaluate: Algorithm 1 + 2 only. With --evaluate: full experiment (see README.md).
# Examples:
#   ./run.sh
#   ./run.sh datasets/abalone.csv:1 datasets/other.csv:yes
#   ./run.sh --alpha 5 --beta 5 --lambda 3 datasets
mkdir -p bin
javac -d bin src/*.java || exit 1
java -cp bin EBSmote "$@"
