@echo off
REM Overlap study of the paper (Section IV-E, Table VIII): 10 artificial data sets with 10 % ... 100 % class overlap.
if not exist bin mkdir bin
javac -d bin src\*.java || exit /b 1
python overlap_study\make_overlap_datasets.py || exit /b 1
set FILES=
for %%f in (overlap_study\datasets\overlap_*.csv) do call set FILES=%%FILES%% %%f:1
java -Xmx3g -cp bin EBSmote --evaluate --methods main --profile standard --out overlap_study\output %* %FILES%
python make_paper_tables.py --overlap overlap_study\output
