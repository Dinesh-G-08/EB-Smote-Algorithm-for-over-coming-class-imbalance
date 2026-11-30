@echo off
REM Compile and run. Without --evaluate: Algorithm 1 + 2 only (resampled datasets).
REM With --evaluate: the full experiment (see README.md); run_all.bat is the shortcut for "everything".
REM Examples:
REM   run.bat
REM   run.bat datasets\abalone.csv:1 datasets\other.csv:yes
REM   run.bat --alpha 5 --beta 5 --lambda 3 datasets
REM   run.bat --evaluate --profile quick
if not exist bin mkdir bin
javac -d bin src\*.java || exit /b 1
java -cp bin EBSmote %*
