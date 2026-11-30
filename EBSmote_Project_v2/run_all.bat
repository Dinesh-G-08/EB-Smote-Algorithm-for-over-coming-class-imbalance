@echo off
REM Complete experiment of the paper on EVERY .csv in .\datasets:
REM   all 10 comparison methods + the 4 ablation variants, 3 classifiers, all metrics,
REM   results of all datasets together in output\*.csv (Tables III-VII, Fig. 5).
REM
REM   run_all.bat                         standard profile (3 splits, tuned)
REM   run_all.bat --profile quick         fast check
REM   run_all.bat --profile paper         paper protocol (10 x 10 repetitions) - very slow
REM   run_all.bat --resume                continue an interrupted run
REM   run_all.bat --max-samples 8000      subsample the biggest datasets (much faster)
REM Any option of run.bat --help can be added.
if not exist bin mkdir bin
javac -d bin src\*.java || exit /b 1
java -Xmx4g -cp bin EBSmote --evaluate --methods all %*
