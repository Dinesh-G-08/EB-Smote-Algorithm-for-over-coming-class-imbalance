"""
Compares the results of this program with the numbers PRINTED in the base paper (Sun, Li, Zhu, IEEE TKDE 2025).
The paper's tables were transcribed from the PDF into paper_reference/paper_table_*.csv.

    python verify/compare_with_paper.py [results_folder] [overlap_output_folder]
Writes comparison_with_paper/*.csv (one file per paper table) and prints a summary.
"""
import os, sys
import numpy as np, pandas as pd
from scipy.stats import spearmanr

res = sys.argv[1] if len(sys.argv) > 1 else 'results_27_datasets'
ovl = sys.argv[2] if len(sys.argv) > 2 else 'overlap_study/output'
here = os.path.dirname(os.path.abspath(__file__)); ref = os.path.join(here, '..', 'paper_reference')
out = os.path.join(here, '..', 'comparison_with_paper'); os.makedirs(out, exist_ok=True)
MAIN = ['none', 'ros', 'smote', 'adasyn', 'borderline1', 'borderline2', 'svmsmote', 'tvae', 'ctgan', 'ebsmote']
MET = ['TypeI', 'TypeII', 'Precision', 'AUPRC', 'AUROC']
P = lambda f: pd.read_csv(os.path.join(ref, f)); R = lambda f: pd.read_csv(os.path.join(res, f))
def save(name, df): df.to_csv(os.path.join(out, name), index=False, lineterminator='\n')

# ---------------- Table III
p3, r3 = P('paper_table_III.csv').set_index('dataset'), R('table_III_dataset_description.csv').set_index('dataset')
rows = []
for ds in p3.index:
    ok = all(p3.loc[ds, c] == r3.loc[ds, c] for c in ['features', 'samples', 'majority', 'minority']) and abs(p3.loc[ds, 'imbalance_ratio'] - r3.loc[ds, 'imbalance_ratio']) < 0.011
    rows.append([ds, *p3.loc[ds, ['features', 'samples', 'majority', 'minority', 'imbalance_ratio']], *r3.loc[ds, ['features', 'samples', 'majority', 'minority', 'imbalance_ratio']], 'identical' if ok else 'DIFFERENT'])
t3 = pd.DataFrame(rows, columns=['dataset'] + [f'paper_{c}' for c in ['features', 'samples', 'majority', 'minority', 'IR']] + [f'yours_{c}' for c in ['features', 'samples', 'majority', 'minority', 'IR']] + ['status'])
save('Table_III_comparison.csv', t3); print(f"Table III : {(t3.status == 'identical').sum()} of {len(t3)} data sets identical to the paper")

# ---------------- Table IV (average ranks)
p4, r4 = P('paper_table_IV.csv'), R('table_IV_average_rank.csv'); summ = []
rows = []
for m in MET:
    a = p4[p4.metric == m].set_index('method'); b = r4[r4.metric == m].set_index('method')
    for meth in MAIN:
        rows.append([m, meth, *a.loc[meth, ['DT', 'SVM', 'ANN', 'Average']], *b.loc[meth, ['DT', 'SVM', 'ANN', 'Average']], round(b.loc[meth, 'Average'] - a.loc[meth, 'Average'], 2)])
    pa, ya = a.loc[MAIN, 'Average'], b.loc[MAIN, 'Average']
    summ.append([m, pa.idxmin(), ya.idxmin(), pa['ebsmote'], ya['ebsmote'], int(pa.rank()['ebsmote']), int(ya.rank()['ebsmote']), round(spearmanr(pa, ya)[0], 2)])
save('Table_IV_comparison.csv', pd.DataFrame(rows, columns=['metric', 'method'] + [f'paper_{c}' for c in ['DT', 'SVM', 'ANN', 'Average']] + [f'yours_{c}' for c in ['DT', 'SVM', 'ANN', 'Average']] + ['yours_minus_paper_Average']))
s4 = pd.DataFrame(summ, columns=['metric', 'best_method_paper', 'best_method_yours', 'EB_avg_rank_paper', 'EB_avg_rank_yours', 'EB_position_paper(1-10)', 'EB_position_yours(1-10)', 'spearman_correlation_of_method_ordering'])
save('Table_IV_summary.csv', s4); print('\nTable IV  (average rank, 1 = best)\n' + s4.to_string(index=False))

# ---------------- Table V
p5, r5 = P('paper_table_V.csv'), R('table_V_wilcoxon.csv'); rows = []
for _, a in p5.iterrows():
    b = r5[r5.comparison == 'ebsmote vs ' + a.other_method].iloc[0]
    rows.append([a.other_method, a.AUPRC_Rplus, a.AUPRC_Rminus, a.AUPRC_p, b.PRAUC_Rplus, b.PRAUC_Rminus, b.PRAUC_p, a.AUROC_Rplus, a.AUROC_Rminus, a.AUROC_p, b.AUROC_Rplus, b.AUROC_Rminus, b.AUROC_p,
                 'EB better' if b.AUROC_Rplus > b.AUROC_Rminus else 'other better', 'significant' if b.AUROC_p < 0.05 else 'not significant'])
save('Table_V_comparison.csv', pd.DataFrame(rows, columns=['other_method', 'paper_AUPRC_R+', 'paper_AUPRC_R-', 'paper_AUPRC_p', 'yours_AUPRC_R+', 'yours_AUPRC_R-', 'yours_AUPRC_p',
                                                          'paper_AUROC_R+', 'paper_AUROC_R-', 'paper_AUROC_p', 'yours_AUROC_R+', 'yours_AUROC_R-', 'yours_AUROC_p', 'yours_AUROC_direction', 'yours_AUROC_significance']))
n_eb = sum(1 for r in rows if r[10] > r[11] and r[12] < 0.05); n_ot = sum(1 for r in rows if r[10] < r[11] and r[12] < 0.05)
print(f'\nTable V   AUROC: paper = EB-Smote significantly better than all 9 methods; yours = better than {n_eb}, significantly worse than {n_ot}, no significant difference for {9 - n_eb - n_ot}')

# ---------------- Tables VI and VII (values)
for tag, csv, rf in [('VI', 'table_VI_ablation_process.csv', 'paper_table_VI.csv'), ('VII', 'table_VII_ablation_objects.csv', 'paper_table_VII.csv')]:
    a, b = P(rf), R(csv); rows = []
    for _, x in a.iterrows():
        y = b[(b.metric == x.metric) & (b.method == x.method)].iloc[0]
        rows.append([x.metric, x.method, x.DT, x.SVM, x.ANN, x.Average, round(y.DT, 2), round(y.SVM, 2), round(y.ANN, 2), round(y.Average, 2), round(y.Average - x.Average, 2)])
    save(f'Table_{tag}_comparison.csv', pd.DataFrame(rows, columns=['metric', 'method', 'paper_DT', 'paper_SVM', 'paper_ANN', 'paper_Average', 'yours_DT', 'yours_SVM', 'yours_ANN', 'yours_Average', 'yours_minus_paper_Average']))
d = pd.read_csv(os.path.join(out, 'Table_VI_comparison.csv'))
print('\nTables VI/VII  (EB-Smote complete, average over DT/SVM/ANN, in %):')
full = d[d.method == 'ebsmote'][['metric', 'paper_Average', 'yours_Average', 'yours_minus_paper_Average']]; print(full.to_string(index=False))

# ---------------- Table VIII (overlap study)
if os.path.exists(os.path.join(ovl, 'all_datasets_summary.csv')):
    s = pd.read_csv(os.path.join(ovl, 'all_datasets_summary.csv')); s = s[s.method.isin(MAIN)]; s['overlap'] = s.dataset.str.extract(r'(\d+)$')[0].astype(int)
    au = s.groupby(['method', 'overlap']).AUROC_mean.mean().unstack(); p8 = P('paper_table_VIII.csv').set_index('method'); rows = []
    for meth in MAIN:
        for o in range(10, 101, 10): rows.append([meth, o, p8.loc[meth, f'overlap_{o}pct'], round(au.loc[meth, o], 2)])
    c8 = pd.DataFrame(rows, columns=['method', 'overlap_pct', 'paper_AUROC', 'yours_AUROC']); c8['yours_minus_paper'] = (c8.yours_AUROC - c8.paper_AUROC).round(2)
    save('Table_VIII_comparison.csv', c8)
    from scipy.stats import rankdata
    yr = np.array([rankdata(-au.loc[MAIN, o].values) for o in range(10, 101, 10)]).T.mean(1)
    print('\nTable VIII (overlap study) average rank over the 10 overlap levels (paper | yours):')
    for m, v in zip(MAIN, yr): print(f'  {m:12s} {p8.loc[m, "average_rank"]:4.1f} | {v:4.1f}')
print('\nfiles written to', os.path.abspath(out))
