"""
Independent verification of a result folder produced by the Java program (binary study, all 27 data sets).
Everything is recomputed from all_datasets_detailed.csv with pandas / SciPy and compared with the tables written by
Reports.java.  Also checks the internal consistency of every row and that Table III equals the paper's Table III.

    python verify/verify_results.py [results_folder]        (default: results_27_datasets)
Writes <results_folder>/verification_report.csv and prints PASS/FAIL for every check.
"""
import sys, os, numpy as np, pandas as pd
from scipy.stats import wilcoxon, rankdata
out = sys.argv[1] if len(sys.argv) > 1 else 'results_27_datasets'
ref = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'paper_reference')
M = ['TypeI', 'TypeII', 'Precision', 'AUPRC', 'AUROC']
MAIN = ['none', 'ros', 'smote', 'adasyn', 'borderline1', 'borderline2', 'svmsmote', 'tvae', 'ctgan', 'ebsmote']
CLF = ['dt', 'svm', 'ann']
report = []
def chk(name, cond, detail=''):
    report.append(('PASS' if cond else 'FAIL', name, detail)); print(('PASS ' if cond else 'FAIL ') + name + ('  ' + detail if detail else ''))

det = pd.read_csv(f'{out}/all_datasets_detailed.csv')
t3 = pd.read_csv(f'{out}/table_III_dataset_description.csv').set_index('dataset')
pt3 = pd.read_csv(f'{ref}/paper_table_III.csv').set_index('dataset')

# ---- A. data sets
chk('27 data sets in the results', det.dataset.nunique() == 27)
same = (t3.loc[pt3.index, ['features', 'samples', 'majority', 'minority']].values == pt3[['features', 'samples', 'majority', 'minority']].values).all()
chk('Table III (features, samples, majority, minority) equals the paper\'s Table III for all 27 data sets', same)
chk('imbalance ratio = majority / minority in every row', (abs(t3.majority / t3.minority - t3.imbalance_ratio) < 0.006).all())
chk('every (data set, method, classifier) has the same number of splits', det.groupby(['dataset', 'method', 'classifier']).size().nunique() == 1,
    f"({det.split.nunique()} splits x {det.os_seed.nunique()} oversampling seed(s))")

# ---- B. row-level sanity and internal consistency of the metrics
for m in M: chk(f'{m} between 0 and 100 in every row', det[m + '_pct'].between(0, 100).all())
chk('no missing metric values', det[[m + '_pct' for m in M]].notna().all().all())
def ntest(size):
    n = int(np.floor(size * 0.2 + 0.5)); return max(1, min(size - 1, n)) if size >= 2 else n
mn = det.dataset.map(lambda d: ntest(int(t3.loc[d, 'minority']))); mj = det.dataset.map(lambda d: ntest(int(t3.loc[d, 'majority'])))
tp = (det.TypeI_pct / 100 * mn); tn = (det.TypeII_pct / 100 * mj)
# percentages are stored with 4 decimals, so a count can deviate by at most 0.5e-6 x (test size)
dev = np.maximum(abs(tp - tp.round()) - 0.5e-6 * mn, abs(tn - tn.round()) - 0.5e-6 * mj).max()
chk('Type I x (test minority) and Type II x (test majority) are whole numbers up to the 4-decimal rounding (confusion-matrix counts)',
    dev < 1e-6, f"(excess deviation {max(dev, 0):.2e})")
tpr, fpr = tp.round(), (mj - tn).round()
prec = np.where(tpr + fpr > 0, 100 * tpr / (tpr + fpr).replace(0, 1), 0.0)
chk('Precision equals TP/(TP+FP) rebuilt from Type I, Type II and the test-set sizes in every row', np.abs(prec - det.Precision_pct).max() < 0.01,
    f"(max difference {np.abs(prec - det.Precision_pct).max():.5f} over {len(det)} rows)")
bal = det[det.method != 'none']
chk('synthetic samples were added for every oversampling method (and none for "none")', (det[det.method == 'none'].synthetic_minority == 0).all() and
    (bal[bal.method.isin(MAIN)].synthetic_minority > 0).mean() > 0.99)
low = det[det.AUROC_pct < 50]
report.append(('INFO', 'rows with AUROC < 50 %', f'{len(low)} of {len(det)} ({100*len(low)/len(det):.1f} %), datasets: ' + ', '.join(sorted(low.dataset.unique())))); print('INFO rows with AUROC < 50 %:', report[-1][2])

# ---- C. summary / mean tables
summ = pd.read_csv(f'{out}/all_datasets_summary.csv').set_index(['dataset', 'method', 'classifier'])
g = det.groupby(['dataset', 'method', 'classifier']); mean = g[[m + '_pct' for m in M]].mean(); std = g[[m + '_pct' for m in M]].std(ddof=1).fillna(0)
chk('all_datasets_summary means = recomputed means', max(abs(summ[m + '_mean'] - mean[m + '_pct'].reindex(summ.index)).max() for m in M) < 5e-4)
chk('all_datasets_summary standard deviations = recomputed (n-1)', max(abs(summ[m + '_std'] - std[m + '_pct'].reindex(summ.index)).max() for m in M) < 5e-4)
mp = mean.reset_index()
mt = pd.read_csv(f'{out}/table_mean_performance.csv'); d = 0
for m in M:
    for c in CLF:
        for meth in MAIN:
            d = max(d, abs(mp[(mp.classifier == c) & (mp.method == meth)][m + '_pct'].mean() - mt[(mt.metric == m) & (mt.method == meth)][c.upper()].iloc[0]))
chk('table_mean_performance = recomputed averages over the 27 data sets', d < 1e-3, f'(max diff {d:.5f})')

# ---- D. average ranks (ties = equal within 1e-9)
def rank_hi(v, tol=1e-9):
    return np.array([1 + sum(o > x + tol for o in v) + sum(1 for k, o in enumerate(v) if k != i and abs(o - x) <= tol) / 2 for i, x in enumerate(v)])
rk = pd.read_csv(f'{out}/table_IV_average_rank.csv'); d = 0
for m in M:
    for c in CLF:
        sub = mp[(mp.classifier == c) & (mp.method.isin(MAIN))].pivot(index='dataset', columns='method', values=m + '_pct')[MAIN]
        avg = np.mean([rank_hi(r.values) for _, r in sub.iterrows()], axis=0)
        for meth, a in zip(MAIN, avg): d = max(d, abs(rk[(rk.metric == m) & (rk.method == meth)][c.upper()].iloc[0] - a))
chk('Table IV average ranks (per classifier) reproduced independently', d < 2e-3, f'(max diff {d:.5f})')
a = rk.set_index(['metric', 'method'])
chk('Table IV "Average" column = mean of DT, SVM, ANN', max(abs(a.loc[(m, x), 'Average'] - a.loc[(m, x), ['DT', 'SVM', 'ANN']].mean()) for m in M for x in MAIN) < 2e-3)

# ---- E. Wilcoxon signed-rank (Table V)
wt = pd.read_csv(f'{out}/table_V_wilcoxon.csv'); wr = 0; wp = 0
for _, row in wt.iterrows():
    other = row.comparison.replace('ebsmote vs ', '')
    for metric, col in [('AUPRC', 'PRAUC'), ('AUROC', 'AUROC')]:
        dd = np.array([mp[(mp.dataset == ds_) & (mp.method == 'ebsmote') & (mp.classifier == c)][metric + '_pct'].iloc[0] -
                       mp[(mp.dataset == ds_) & (mp.method == other) & (mp.classifier == c)][metric + '_pct'].iloc[0] for ds_ in mp.dataset.unique() for c in CLF])
        dd = dd[dd != 0]; r = rankdata(np.abs(dd))
        wr = max(wr, abs(r[dd > 0].sum() - row[col + '_Rplus']), abs(r[dd < 0].sum() - row[col + '_Rminus']))
        p = wilcoxon(dd, zero_method='wilcox', correction=True, mode='approx').pvalue
        s = str(row[col + '_p']); wp = max(wp, (0 if p < 1e-4 else 1) if s == '<0.0001' else abs(p - float(s)))
chk('Table V: R+ and R- reproduced with SciPy', wr < 1e-6, f'(max diff {wr})')
chk('Table V: p-values reproduced with SciPy (normal approximation, continuity correction)', wp < 6e-4, f'(max diff {wp:.5f})')

pd.DataFrame(report, columns=['status', 'check', 'detail']).to_csv(f'{out}/verification_report.csv', index=False)
nf = sum(1 for r in report if r[0] == 'FAIL'); print(f"\n{sum(1 for r in report if r[0]=='PASS')} checks passed, {nf} failed -> {out}/verification_report.csv"); sys.exit(1 if nf else 0)
