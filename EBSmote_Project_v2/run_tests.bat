@echo off
REM Verification of the implementation (needs python with numpy, pandas, scipy, scikit-learn) - see run_tests.sh
if not exist bin mkdir bin
javac -d bin src\*.java tests\*.java || exit /b 1
python tests\verify_metrics.py      || exit /b 1
python tests\verify_mc_metrics.py   || exit /b 1
python tests\verify_mc_tree.py      || exit /b 1
python tests\verify_mc_algorithm.py || exit /b 1
if exist results_27_datasets\all_datasets_detailed.csv python verify\verify_results.py results_27_datasets
