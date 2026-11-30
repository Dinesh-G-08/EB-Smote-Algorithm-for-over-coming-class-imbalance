# EB-Smote - complete project, version 2 (27 data sets, verification, multiclass extension)

Implementation and full evaluation of **"A Novel Expandable Borderline Smote Over-Sampling Method for Class
Imbalance Problem"** (Sun, Li, Zhu - IEEE TKDE 2025), in pure Java (no libraries) plus Python helpers for the data sets,
the paper-style tables and the independent verification.

## 0. What is new in version 2

| | |
|---|---|
| **Multiclass novelty: MC-EB-SMOTE** | The paper is binary (it names multiclass as future work). `EBSmoteMulticlass.java` generalises Algorithm 1 and 2 to K classes: one border selection over all classes, and every minority class expands towards the class that is actually adjacent. Reduces exactly to the paper's method for K = 2. See section 7. |
| **All 27 data sets** | `results_27_datasets/` holds your complete run (27 data sets x 14 methods x 3 classifiers x 3 splits = 3402 rows), re-reported with the fixed tie handling. Your original files are kept in `results_27_datasets/original_run_as_received/`. |
| **Verification of all metrics** | `run_tests.sh|bat`: Java metrics against scikit-learn (2152 binary + 900 multiclass test cases, differences < 1e-12), the multiclass tree against scikit-learn, the multiclass algorithm (independent border sets, exact class sizes, convex-combination property), every result table recomputed independently with pandas/SciPy (20 checks), the 27 data set files against the paper's Table III. Log: `verify/test_run_log.txt`. |
| **Comparison with the paper** | `comparison_with_paper/` (one file per paper table) - the numbers printed in the paper are in `paper_reference/`. |
| **Every paper table as a separate file** | `paper_tables/` - Tables I-VIII, Fig. 5 data, the performance values behind Table IV, the per-data-set supplement (27 + 27 files) and `All_paper_tables.xlsx` (one sheet per table). |
| **Overlap study (Table VIII)** | `overlap_study/` - the paper's artificial data sets with 10 %...100 % overlap, run and tabulated. |
| **Fix** | Rank ties are decided with a 1e-9 tolerance (before: floating-point noise could break exact ties). |

**Read `RESULTS_SUMMARY.md` first** - it states what was verified, what could and could not be reproduced, and the multiclass results.

## 1. Quick start (PowerShell / Windows; Linux/Mac: `./run_*.sh`)

    # one-time: the 27 data sets of the paper (needs internet, Python) - or copy your own folder into .\datasets
    pip install imbalanced-learn pandas numpy scipy scikit-learn openpyxl
    python get_datasets.py

    .\run_all.bat --profile quick          # binary study: check that everything works (minutes)
    .\run_all.bat                          # binary study: all data sets in .\datasets, all methods (hours)
    python make_paper_tables.py            # every paper table as a separate file -> .\paper_tables
    .\run_multiclass.bat                   # multiclass extension (glass, ecoli6) -> .\results_multiclass
    .\run_overlap_study.bat                # Table VIII
    .\run_tests.bat                        # verification of everything

You need a JDK 11+ (`javac -version`). A binary data set is a CSV file with header row, numeric features and the
**last column = class label** (the minority class is detected automatically or given as `file.csv:LABEL`).
A multiclass data set has the same format with any number of classes (labels may be text).
If PowerShell refuses to run a script: `cmd /c run_all.bat --profile quick`.

## 2. What is computed

For every dataset, every oversampling method, every classifier and every repetition (paper, Sec. IV-B):

1. stratified random 80 % / 20 % split into training and test data; z-scoring with training statistics;
2. oversampling of the **training data only**; the oversampler's parameters are chosen by cross-validation
   (validation folds are never oversampled);
3. grid search with cross-validation of the classifier's hyper-parameters on the oversampled training data
   (selection metric: AUROC) with the paper's grids -
   Decision tree: max_depth {2,4,6,None} x min_samples_split {2,4,8,16};
   SVM: C {0.1,1,5,10} x kernel {linear, rbf, sigmoid};
   ANN: hidden layers {(5),(10),(5,5),(10,10)} x learning rate {0.001,0.01,0.1};
4. training and scoring on the untouched test data: **Type I accuracy (recall), Type II accuracy, Precision, AUPRC,
   AUROC** (minority = positive class);
5. repetition over several random splits / oversampling seeds, averaging, ranking over the datasets, Wilcoxon test.

### Methods (`--methods`)
| id | method |
|---|---|
| `none` | no sampling |
| `ros` `smote` `adasyn` `borderline1` `borderline2` `svmsmote` | Random over-sampling, Smote, Adasyn, Borderline-Smote1/2, SVM-Smote (5 neighbours; ratio r searched) |
| `tvae` `ctgan` | deep generative oversamplers - **simplified re-implementations, see section 6** |
| `ebsmote` | EB-Smote (Algorithm 1 + 2) |
| `ebsmote-select` `ebsmote-generate` | ablation of Table VI (no border selection / no expanding generation) |
| `ebsmote-minority-only` `ebsmote-majority-only` | ablation of Table VII (paper: "-majority" / "-minority") |

Groups: `main` (the 10 methods of Table IV - default of `--evaluate`), `ablation`, `all` (= `run_all`).
Classifiers (`--classifiers`): `dt`, `svm`, `ann` (re-implemented in Java after scikit-learn: CART tree, LIBSVM-style SMO
SVM with gamma='scale', ReLU/Adam MLP). They were checked against scikit-learn (metrics and depth-limited trees
identical, SVM identical to 1e-5 at tight tolerance).

### Oversampler parameter search (`--os-grid`)
| value | baselines | EB-Smote |
|---|---|---|
| `off` | r = 1 | values from the command line (`--r --lambda --expand-alpha --expand-beta`) |
| `small` (standard) | r in {0.6,0.8,1,1.2,1.4} | r {0.8,1,1.2}, Expand_alpha = Expand_beta in {0.2,0.5,0.8}, lambda {2,3} |
| `paper` | r in {0.6,...,1.4} | r {0.6..1.4}, Expand_alpha and Expand_beta each 0.1..0.9, lambda {2,3,4} (1215 settings) |

The search uses `--os-cv-folds` folds and a fast proxy classifier (`--os-tune-clf`, default decision tree).

## 3. Profiles

| profile | splits x os-seeds | classifier tuning | oversampler search | use |
|---|---|---|---|---|
| `quick` | 2 x 1 | off | off | check that it works |
| `standard` (default) | 3 x 1 | on, 3-fold | small | normal results |
| `paper` | 10 x 10 = 100 repetitions | on, 5-fold | paper | the paper's protocol (very slow) |

Every setting can be overridden: `.\run_all.bat --profile standard --splits 5 --os-seeds 3`.

**Run time (measured on 2 CPU cores):** `quick`, all 14 methods on abalone (4177 rows): 1.5 minutes.
`standard`: about 8-10 minutes per split for abalone with all 14 methods; the SVM grid search is the expensive part, and the
time grows roughly with the square of the number of rows. The paper's 27 datasets include very large ones
(letter_img 20000 rows, webpage 34780, protein_homo 145751): plan for hours to days at `standard`, much more at `paper`.
Useful switches: `--max-samples 5000` (stratified subsample of larger datasets), `--methods main`,
`--classifiers dt,ann`, `--threads N`, and `--resume` (continue an interrupted run: finished datasets are kept).

## 4. Output - combined files in `output\`

All datasets are in the **same** files (one row per dataset/method/classifier), written after every finished dataset:

| file | content |
|---|---|
| `all_datasets_detailed.csv` | every single repetition: dataset, method, classifier, split, seed, sample counts, the 5 metrics (%), chosen parameters |
| `all_datasets_summary.csv` | mean and standard deviation per dataset x method x classifier (the paper's supplement) |
| `table_III_dataset_description.csv` | Table III: features, samples, majority, minority, imbalance ratio |
| `table_IV_average_rank.csv` | Table IV: average rank of every method over the datasets, panels A-E (Type I, Type II, Precision, PRAUC, AUROC), columns DT / SVM / ANN / Average (1 = best) |
| `table_mean_performance.csv` | mean performance (%) of the same methods |
| `table_V_wilcoxon.csv` | Table V: Wilcoxon signed-rank test EB-Smote vs every method on PRAUC and AUROC (R+, R-, p-value) over all dataset x classifier pairs |
| `table_VI_ablation_process.csv`, `table_VII_ablation_objects.csv` | Tables VI and VII (mean performance in %, need `--methods all`) |
| `fig5_auroc_std.csv` | Fig. 5: mean AUROC and its standard deviation over oversampling seeds (needs `--os-seeds 2` or more) |

Rebuild the tables from the detailed file without recomputing: `.\run.bat --report-only --out output`.
The ranking is computed from the repetition means of each dataset/classifier pair; ties share the mean rank (values equal within 1e-9 are
tied - floating-point noise no longer breaks ties; this fixed a difference of up to 0.06 in some average ranks of the first version).

## 5. Other usage

    .\run.bat                                   Algorithm 1 + 2 only: border / synthetic / resampled CSVs per dataset
    .\run.bat --evaluate --methods none,ebsmote --classifiers dt --profile quick datasets\abalone.csv:1
    .\run.bat --evaluate --methods smote,ebsmote --os-grid off --lambda 2 --expand-alpha 0.5
    .\run.bat --help                            all options

Algorithm parameters: `--alpha --beta` (m_alpha, m_beta, default 5), `--lambda`, `--r`, `--expand-alpha`,
`--expand-beta`, `--va --wa --vb --wb` (default 5). `--seed` changes all random numbers. Plain mode (no `--evaluate`)
writes `output\<dataset>\border_*.csv`, `synthetic_*.csv`, `resampled_dataset.csv` and `output\summary.csv`.

How Algorithm 2 resolves details the paper leaves open: `g_num` is rarely an integer, so the exact total
`r*(beta+b_beta)-alpha` is split evenly with the remainder given to random border samples; if `g_num > v_alpha` the
neighbours are reused evenly; with no border samples nothing is generated.


## 6. Folder overview

| folder / file | content |
|---|---|
| `src/` | the Java program (binary study: `EBSmote*`, `Baselines`, `Reports`, ...; multiclass: `EBSmoteMulticlass`, `McOversamplers`, `McModels`, `McMetrics`, `McEvaluator`, `McReports`) |
| `tests/` | Java test harnesses + Python tests (metrics, multiclass metrics, multiclass tree, multiclass algorithm) |
| `verify/` | `verify_results.py` (recompute all tables), `verify_datasets.py` (data set files vs. Table III), `compare_with_paper.py`, `test_run_log.txt` |
| `paper_reference/` | the paper's Tables I, III, IV, V, VI, VII, VIII transcribed from the PDF (check them against the paper if you cite them) |
| `results_27_datasets/` | the full binary run on the 27 data sets + `verification_report.csv` |
| `paper_tables/` | one file per table of the paper, per-data-set supplement, `All_paper_tables.xlsx` |
| `comparison_with_paper/` | paper vs. this project, one file per table |
| `overlap_study/` | artificial overlap data sets, their results (`output/`), generator and run scripts |
| `datasets/` | abalone and two synthetic examples (the 27 data sets are not bundled: 38 MB) |
| `datasets_multiclass/` | `glass.csv` (6 classes, 214 samples) and `ecoli6.csv` (6 classes, 332 samples) from the UCI repository |
| `results_multiclass/` | multiclass experiment: `tables/` (one file per table and data set), detailed results, plain-mode outputs |

## 7. Multiclass extension: MC-EB-SMOTE

**Idea.** For K > 2 classes there is no single "minority" and "majority" side. MC-EB-SMOTE keeps the two components
of the paper and generalises each of them:

1. *Border selection (Algorithm 1-MC).* The `m` nearest neighbours of every sample are searched in the whole training
   set; if `n` of them belong to a **different class** (any of the other K-1 classes): `n = m` -> outlier,
   `m/lambda <= n < m` -> border, otherwise safe. One pass gives the border set `B_c` of every class.
2. *Expanding generation (Algorithm 2-MC).* The largest class creates one synthetic sample per border sample (as the
   majority class in the paper). Every other class is raised to `round(r x enlarged largest class)`:
   each border sample `p_i` of class c picks an "enemy" `t_j` among the `v` nearest border samples of **any other class**,
   then `p_k` among the `w` nearest class-c border samples of `t_j`, and creates
   `g = (1-Expand)(phi p_i + (1-phi) p_k) + Expand t_j` (label c; a convex combination, so it stays inside the triangle).

Because the enemy is chosen locally, each class expands towards its real neighbour class (a one-vs-rest treatment
would see all other classes as one blob). For K = 2 the method equals the paper's EB-Smote (verified: identical border sets).
Documented choices: neighbour counts are clamped to set sizes; a class without border sample uses its non-outlier samples;
all randomness comes from one seeded generator.

**Compared in the multiclass study** (`--methods all`): `none`, `ros`, `smote`, `adasyn`, `borderline1`, `borderline2`,
`svmsmote` (the binary methods applied one-vs-rest so that every class reaches the size of the largest), `ebsmote-ovr`
(the paper's binary EB-Smote applied one-vs-rest), **`mc-ebsmote`** (proposed) and the ablations `mc-ebsmote-select`
(no border selection) and `mc-ebsmote-minority-only` (no synthetic samples of the largest class). TVAE/CTGAN are not part of it.

**Classifiers:** decision tree (native multiclass CART), SVM and ANN (one-vs-rest). **Metrics** (macro average over the classes,
one-vs-rest): Type I (= macro recall = balanced accuracy), Type II, precision, F1, G-mean, AUPRC, AUROC and accuracy (for reference).
Protocol = the binary protocol (stratified 80/20 split per class, z-score, oversampling of the training set only, oversampler
parameters and classifier hyper-parameters tuned by cross-validation on macro AUROC).

    .\run.bat --multiclass datasets_multiclass\glass.csv                 algorithms only: border / synthetic / resampled CSVs
    .\run_multiclass.bat                                                 the experiment (glass + ecoli6, 10 splits, ~15 minutes)
    .\run.bat --multiclass --evaluate --methods none,smote,mc-ebsmote --profile quick datasets_multiclass\glass.csv
    .\run.bat --multiclass --report-only --out results_multiclass       rebuild the tables

Tables (one file each, in `results_multiclass\tables`): `MC_Table_1` data sets, `_2` mean performance, `_3` average rank,
`_4` Wilcoxon (MC-EB-SMOTE vs every method, 30 split x classifier pairs), `_5` recall of every single class, `_6` ablation, `_7` mean and std.

## 8. Honest notes - where this differs from the paper

* **The paper's headline result is NOT reproduced** by this implementation (see `RESULTS_SUMMARY.md`): in the 27-data-set run
  EB-Smote is not the best method. The metrics themselves were verified, so this is a difference in conclusions, not a
  calculation error. Possible causes (not yet isolated): 3 repetitions instead of 100; a reduced oversampler grid in `standard`
  (about 18 instead of 1215 settings) selected by a proxy decision tree on AUROC; classifiers re-implemented; details the paper
  leaves open. `--profile paper` runs the full protocol (hours to days).
* **TVAE and CTGAN are simplified.** Compact Java versions for numeric data (small VAE; plain GAN), trained on the minority class
  only; CTGAN's mode-specific normalisation, conditional vector and WGAN-GP loss are **not** included.
* **Classifiers are re-implementations**, not scikit-learn (checked: metrics and depth-limited trees identical, multiclass tree 99.2 % of rows identical).
* **Ablation variants** are an interpretation of the paper's short description.
* The classifier grid search runs on oversampled training data as the paper describes, so its validation folds contain synthetic
  points (optimistic CV score). The reported test scores are clean.
* Table VIII of the paper looks inconsistent: its 100 % column (about 98 % AUROC) behaves like 0 % overlap, while the text says
  AUROC drops to about 50 % at 100 % overlap. In `overlap_study` the 100 % data set has the fully overlapping classes (AUROC about 50 %).
* The multiclass study uses 2 small data sets and 10 splits; its conclusions are limited accordingly.
* `paper_reference/` was transcribed by hand from the PDF figures/tables and cross-checked (averages, rank sums, ratios); report any typo you find.
