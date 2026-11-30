# Results summary and verification verdict

## 1. Is it OK to use these values as the accuracy metrics?

**The metric values are correct and internally consistent. They can be used. What they show, however, is that the paper's
ranking of the methods is not reproduced.** Details:

### 1.1 What was verified (all checks pass; log in `verify/test_run_log.txt`)

| # | check | result |
|---|---|---|
| 1 | Java `Metrics.java` (Type I, Type II, precision, AUROC, AUPRC) vs scikit-learn, 2152 test cases incl. heavy ties, tiny sets, constant scores | max difference 5e-13 |
| 2 | Java `McMetrics.java` (macro Type I/II, precision, F1, G-mean, AUPRC, AUROC, accuracy, per-class recall) vs scikit-learn, 900 multiclass cases | max difference 5e-13 |
| 3 | Multiclass decision tree vs scikit-learn `DecisionTreeClassifier` | 99.2 % of rows identical (rest = tie-breaking between equally good splits) |
| 4 | MC-EB-SMOTE: border sets vs independent brute-force computation; exact class sizes; every synthetic sample is a convex combination of 2 same-class + 1 other-class border samples (464/464 glass, 550/550 ecoli6); K = 2 reduces to the binary method | all pass |
| 5 | The 27 data set **files** vs the paper's Table III (features, samples, majority, minority, imbalance ratio) | 27 of 27 identical |
| 6 | Your 27-data-set run (3402 rows): all values in 0-100, none missing; Type I x test minority and Type II x test majority are whole numbers (confusion-matrix counts); **precision rebuilt from Type I, Type II and the test-set sizes equals the reported precision in every row** (max difference 0.00005) | pass |
| 7 | `all_datasets_summary.csv` mean/std, `table_mean_performance`, Table IV (average ranks) and Table V (Wilcoxon R+, R-, p) recomputed independently with pandas/SciPy | pass (rank differences up to 0.06 found in the first version were caused by floating-point noise breaking exact ties; fixed) |
| 8 | Plausibility: AUROC below 50 % occurs in 40 of 3402 rows (1.2 %), only on the hardest / tiniest-minority data sets (abalone_19, libras_move, oil, ozone_level, solar_flare_m0, yeast_me2, yeast_ml8; test sets with 5-15 minority samples) | explainable |

### 1.2 Comparison with the numbers printed in the paper (`comparison_with_paper/`)

| quantity | paper | this project |
|---|---|---|
| EB-Smote mean AUROC (Table VI, average of DT/SVM/ANN) | 85.65 % | 85.65 % |
| EB-Smote mean Type II / precision / PRAUC | 95.21 / 50.95 / 51.64 % | 96.32 / 49.17 / 50.94 % |
| EB-Smote mean **Type I** | 71.98 % | 55.45 % |
| EB-Smote average rank, AUROC (Table IV, 1 = best of 10) | 3.26 (best) | 6.55 (10th) |
| EB-Smote average rank, Type I / precision / PRAUC | 1.82 / 3.66 / 2.88 (all best) | 6.15 / 6.04 / 6.35 |
| best method by average AUROC rank | EB-Smote | no sampling (4.12) |
| Wilcoxon, AUROC (Table V) | EB-Smote significantly better than all 9 methods | not better than any method; significantly **worse** than no sampling, TVAE, CTGAN (p = 0.0002, 0.027, 0.027); no significant difference to the other 6 |
| Wilcoxon, PRAUC | significantly better than all 9 | significantly worse than no sampling, SVM-Smote, TVAE, CTGAN |
| Ablation (Table VI): removing border selection / expanding generation lowers Type I | yes | no (Type I is higher without border selection: 61.7 vs 55.5) |
| Overlap study (Table VIII): EB-Smote average rank | 3.0 (best) | 6.8 |

* **Absolute levels agree**: AUROC values 83-87 % match the paper's Fig. 5 and EB-Smote's AUROC average is the same as in the paper.
  Recall/Type I and, above all, the **rankings** do not agree.
* Oversampling raises Type I (no sampling 45.0 %, the oversamplers 49.7-61.1 %) and lowers Type II (no sampling 98.9 %, oversamplers 94.8-98.0 %), as the paper states; but
  it does **not** raise AUROC over no sampling in this implementation (no sampling 86.6 %, oversamplers 83.4-86.2 %); the paper reports that almost all oversamplers do.
* A star in the paper's Table V means "EB-Smote significantly **better**" (R+ > R-). In `paper_tables/Table_V_...csv` two columns
  state the direction explicitly, because several stars in this project's run mean "significantly **worse**".

### 1.3 Why the conclusions differ (hypotheses, not yet isolated by experiments)

1. 3 splits instead of 100 repetitions: rank estimates are noisy (but 81 pairs in the Wilcoxon test give stable signs for the differences above).
2. The `standard` profile searches about 18 oversampler settings (paper: 1215) with a proxy decision tree driven by AUROC, which
   favours conservative settings (low recall); the paper does not say which criterion it used.
3. Re-implemented classifiers and simplified TVAE/CTGAN.
4. Details left open by the paper (distribution of `g_num`, neighbour re-use, scaling) were resolved in one particular way.
5. The classifier grid search on oversampled data has optimistic CV scores for the oversamplers (as the paper describes) while "no sampling" has clean ones.

To test the paper's claim properly: `run_all --profile paper` on the 27 data sets. Until then **do not claim that EB-Smote is superior**; report that
the metrics are verified, the datasets are identical to the paper's, EB-Smote clearly improves recall over no sampling, and the ranking was not reproduced.

## 2. Multiclass extension (MC-EB-SMOTE) - results

`results_multiclass/tables/`, 10 splits x 3 classifiers, tuned (standard profile), macro averages in %:

| data set | method | macro Type I | G-mean | macro AUPRC | macro AUROC |
|---|---|---|---|---|---|
| glass (6 classes, 214) | no sampling | 61.9 | 21.7 | 67.2 | 86.9 |
| | Smote | 69.4 | 55.6 | 71.7 | 89.1 |
| | Adasyn | 70.5 | 62.1 | 72.9 | 89.9 |
| | SVM-Smote | 70.9 | 53.7 | 72.0 | 89.0 |
| | EB-Smote one-vs-rest | 69.2 | 46.0 | 70.8 | 88.2 |
| | **MC-EB-Smote** | 67.0 | 45.1 | 69.4 | 88.1 |
| ecoli6 (6 classes, 332) | no sampling | 73.9 | 43.4 | 78.7 | 93.5 |
| | Smote | 81.6 | 79.4 | 82.0 | 94.4 |
| | Adasyn | 77.8 | 73.3 | 80.8 | 93.9 |
| | SVM-Smote | 82.6 | 80.7 | 83.8 | 94.8 |
| | EB-Smote one-vs-rest | 80.7 | 76.9 | 81.6 | 94.8 |
| | **MC-EB-Smote** | 82.5 | 80.6 | 83.1 | 94.7 |

* **ecoli6**: MC-EB-Smote is on par with the best baseline: it has the second-best average rank after SVM-Smote on 5 of the 7 metrics (Type I, Type II, G-mean, PRAUC, AUROC) (e.g. G-mean 4.15 vs 3.77,
  AUROC 4.20 vs 3.97). It is significantly better than no sampling (Type I p = 0.0006), random oversampling (p = 0.012) and Adasyn (p = 0.0003) and not
  significantly different from Smote, SVM-Smote, the Borderline variants and one-vs-rest EB-Smote. It gives the best
  recall for the 35-sample class `imU` (72.9 % vs 51.9 % without sampling) - the class that is the "minority" of the paper's binary ecoli data set - and 100 % for the 5-sample class.
  Compared with the binary EB-Smote applied one-vs-rest it is better in G-mean (+3.7) and Type I (+1.7), but this difference is not significant (p = 0.17).
* **glass**: MC-EB-Smote improves on no sampling (Type I 67.0 vs 61.9, p = 0.012) but is **worse** than Smote, Adasyn and SVM-Smote on several metrics
  (significantly vs Adasyn and SVM-Smote, and vs Smote for G-mean and PRAUC). The classes of glass overlap strongly, and moving samples towards neighbouring classes does not help there; the variant
  without border selection (`mc-ebsmote-select`) is better on glass (G-mean 57.9) - an indication that border selection is not always beneficial.
* Overall: the multiclass extension works and is verified, it is competitive on ecoli6, and it is not uniformly better than the baselines. Two small data sets
  are not enough for a general claim.
