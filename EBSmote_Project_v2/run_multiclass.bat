@echo off
REM Multiclass experiment (MC-EB-SMOTE, the extension of this project) on every .csv in .\datasets_multiclass:
REM   class label in the LAST column (any text or number), numeric features, header row.
REM   9 methods + 2 ablation variants, 3 classifiers, macro metrics; one file per table in results_multiclass\tables.
REM
REM   run_multiclass.bat                              standard profile, 10 splits
REM   run_multiclass.bat --profile quick              fast check
REM   run_multiclass.bat --splits 10 --os-seeds 2     more repetitions
REM Algorithms only (no experiment):  java -cp bin EBSmote --multiclass datasets_multiclass\glass.csv
if not exist bin mkdir bin
javac -d bin src\*.java || exit /b 1
java -Xmx3g -cp bin EBSmote --multiclass --evaluate --methods all --splits 10 --out results_multiclass %* datasets_multiclass
