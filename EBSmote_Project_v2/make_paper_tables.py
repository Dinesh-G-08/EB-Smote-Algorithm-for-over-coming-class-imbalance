"""
Writes EVERY table of the base paper as a SEPARATE file (paper layout) plus the per-data-set supplement tables,
and one Excel workbook with one sheet per table.

    python make_paper_tables.py [--results results_27_datasets] [--overlap overlap_study/output] [--out paper_tables]

Input : the combined result files written by the Java program (--evaluate / --report-only):
        all_datasets_detailed.csv, all_datasets_summary.csv, table_*.csv, fig5_auroc_std.csv
        (and, for Table VIII, the output folder of the overlap study: overlap_study/run_overlap_study.sh|bat)
Output: <out>/
          Table_I_weaknesses_of_existing_oversamplers.csv
          Table_II_parameters_of_EB-Smote.csv
          Table_III_dataset_description.csv
          Table_IV_Panel_A_Type_I_accuracy.csv ... Table_IV_Panel_E_AUROC.csv      (average ranks)
          Table_V_Wilcoxon_signed_rank.csv
          Table_VI_ablation_oversampling_process.csv, Table_VII_ablation_oversampling_objects.csv
          Table_VIII_AUROC_by_overlap_degree.csv
          Fig5_AUROC_error_bar_data.csv
          Supplement_mean_performance_<metric>.csv     (the performance values behind Table IV, 5 files)
          Supplement_per_dataset/summary/<data set>.csv    mean and std of every method, classifier, metric
          Supplement_per_dataset/detailed/<data set>.csv   every single repetition
          All_paper_tables.xlsx
"""
import argparse, os, sys
import numpy as np, pandas as pd
from openpyxl.styles import Font

ap = argparse.ArgumentParser()
ap.add_argument('--results', default='results_27_datasets'); ap.add_argument('--overlap', default='overlap_study/output')
ap.add_argument('--out', default='paper_tables'); a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)
NAME = {'none': 'No sampling', 'ros': 'Random over-sampling', 'smote': 'Smote', 'adasyn': 'Adasyn', 'borderline1': 'Borderline1-Smote',
        'borderline2': 'Borderline2-Smote', 'svmsmote': 'SVM-Smote', 'tvae': 'TVAE', 'ctgan': 'CTGAN', 'ebsmote': 'EB-Smote',
        'ebsmote-select': 'EB-Smote (-select)', 'ebsmote-generate': 'EB-Smote (-generate)',
        'ebsmote-minority-only': 'EB-Smote (-majority sampling)', 'ebsmote-majority-only': 'EB-Smote (-minority sampling)'}
MET = {'TypeI': 'Type I accuracy (or Recall) (%)', 'TypeII': 'Type II accuracy (%)', 'Precision': 'Precision (%)', 'AUPRC': 'PRAUC (%)', 'AUROC': 'AUROC (%)'}
PANEL = {'TypeI': 'A_Type_I_accuracy', 'TypeII': 'B_Type_II_accuracy', 'Precision': 'C_Precision', 'AUPRC': 'D_PRAUC', 'AUROC': 'E_AUROC'}
MAIN = ['none', 'ros', 'smote', 'adasyn', 'borderline1', 'borderline2', 'svmsmote', 'tvae', 'ctgan', 'ebsmote']
sheets = {}
def save(name, df, sheet=None):
    df.to_csv(os.path.join(a.out, name + '.csv'), index=False, lineterminator='\n'); sheets[sheet or name[:31]] = df; print('  ' + name + '.csv')

R = lambda f: pd.read_csv(os.path.join(a.results, f))
# ------------------------------------------------------------------ Table I and II (static, from the paper)
ref = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'paper_reference')
t1 = pd.read_csv(os.path.join(ref, 'paper_table_I.csv')).replace({1: 'can overcome', 0: 'cannot overcome'})
t1.columns = ['Smote variant', 'Weakness 1: Less-informative samples', 'Weakness 2: Noisy samples', 'Weakness 3: Dense samples', 'Weakness 4: External area ignored']
save('Table_I_weaknesses_of_existing_oversamplers', t1, 'Table I')
t2 = pd.DataFrame([['m_alpha, m_beta', 'Number of nearest neighbors to select border minority and majority samples (Algorithm 1)', '5', '5'],
                   ['lambda', 'Threshold that controls the selection of border samples', '{2, 3, 4}', '3'],
                   ['r', 'Ratio between minority and majority samples after resampling', '{0.6, 0.8, 1, 1.2, 1.4}', '1.0'],
                   ['Expand_alpha', 'Expand degree of the minority class during generation', '0.1 ... 0.9 (step 0.1)', '0.3'],
                   ['Expand_beta', 'Expand degree of the majority class during generation', '0.1 ... 0.9 (step 0.1)', '0.3'],
                   ['v_alpha, v_beta', 'Number of nearest neighbors used to select opposite-class samples', '5', '5'],
                   ['w_alpha, w_beta', 'Number of nearest neighbors used to select same-class samples', '5', '5']],
                  columns=['Parameter', 'Meaning', 'Search space in the paper', 'Default of this program'])
save('Table_II_parameters_of_EB-Smote', t2, 'Table II')
# ------------------------------------------------------------------ Table III
t3 = R('table_III_dataset_description.csv'); t3.columns = ['Dataset', '# Features', '# Samples', '# Majority', '# Minority', 'Imbalance ratio']
save('Table_III_dataset_description', t3, 'Table III')
# ------------------------------------------------------------------ Table IV : five panels
rk = R('table_IV_average_rank.csv')
for m in MET:
    p = rk[rk.metric == m].copy(); p = p[p.method.isin(MAIN)]
    p['Oversampling Method'] = p.method.map(NAME); p = p[['Oversampling Method', 'DT', 'SVM', 'ANN', 'Average']].round(2)
    save(f'Table_IV_Panel_{PANEL[m]}', p, f'Table IV {PANEL[m][0]}')
# ------------------------------------------------------------------ performance values behind Table IV
mp = R('table_mean_performance.csv')
for m in MET:
    p = mp[mp.metric == m].copy(); p = p[p.method.isin(MAIN)]
    p['Oversampling Method'] = p.method.map(NAME); p = p[['Oversampling Method', 'DT', 'SVM', 'ANN', 'Average']].round(2)
    save(f'Supplement_mean_performance_{m}', p, f'Perf {m}')
# ------------------------------------------------------------------ Table V
w = R('table_V_wilcoxon.csv')
t5 = pd.DataFrame({'Compared methods': w.comparison.str.replace('ebsmote vs ', 'EB-Smote vs. ').map(lambda s: s if not s.split('vs. ')[-1] in NAME else 'EB-Smote vs. ' + NAME[s.split('vs. ')[-1]]),
                   'PRAUC R+': w.PRAUC_Rplus.astype(int), 'PRAUC R-': w.PRAUC_Rminus.astype(int),
                   'PRAUC p-value': w.PRAUC_p.map(lambda v: '<0.0001' if v < 0.0001 else f'{v:.4f}') + np.where(w.PRAUC_significant == 'yes', '*', ''),
                   'AUROC R+': w.AUROC_Rplus.astype(int), 'AUROC R-': w.AUROC_Rminus.astype(int),
                   'AUROC p-value': w.AUROC_p.map(lambda v: '<0.0001' if v < 0.0001 else f'{v:.4f}') + np.where(w.AUROC_significant == 'yes', '*', '')})
def outcome(rp, rm, p):   # a star only says "significant"; the direction is given by R+ > R- (EB-Smote better) or R- > R+ (other method better)
    return 'no significant difference' if p >= 0.05 else ('EB-Smote significantly better' if rp > rm else 'other method significantly better')
t5['PRAUC outcome (p<0.05)'] = [outcome(r, m, p) for r, m, p in zip(w.PRAUC_Rplus, w.PRAUC_Rminus, w.PRAUC_p)]
t5['AUROC outcome (p<0.05)'] = [outcome(r, m, p) for r, m, p in zip(w.AUROC_Rplus, w.AUROC_Rminus, w.AUROC_p)]
save('Table_V_Wilcoxon_signed_rank', t5, 'Table V')
# ------------------------------------------------------------------ Tables VI and VII (paper layout: metric blocks)
def ablation(csv, title):
    d = R(csv); d['Metrics'] = d.metric.map(MET); d['Over-sample methods'] = d.method.map(NAME)
    return d[['Metrics', 'Over-sample methods', 'DT', 'SVM', 'ANN', 'Average']].round(2)
save('Table_VI_ablation_oversampling_process', ablation('table_VI_ablation_process.csv', 'VI'), 'Table VI')
save('Table_VII_ablation_oversampling_objects', ablation('table_VII_ablation_objects.csv', 'VII'), 'Table VII')
# ------------------------------------------------------------------ Table VIII (overlap study)
ovd = os.path.join(a.overlap, 'all_datasets_summary.csv')
if os.path.exists(ovd):
    s = pd.read_csv(ovd); s = s[s.method.isin(MAIN)]
    s['overlap'] = s.dataset.str.extract(r'(\d+)$')[0].astype(int)
    au = s.groupby(['method', 'overlap']).AUROC_mean.mean().unstack()          # mean over the three classifiers
    levels = sorted(au.columns)
    from scipy.stats import rankdata
    ranks = np.array([rankdata(-au.loc[MAIN, l].values) for l in levels]).T.mean(1)
    t8 = au.loc[MAIN, levels].round(2); t8.columns = [f'{l}%' for l in levels]; t8['Average rank'] = ranks.round(1)
    t8.insert(0, 'Overlap ratio', [NAME[m] for m in MAIN]); save('Table_VIII_AUROC_by_overlap_degree', t8.reset_index(drop=True), 'Table VIII')
else:
    print('  (overlap study output not found: Table VIII skipped)')
# ------------------------------------------------------------------ Fig. 5 data
f5 = R('fig5_auroc_std.csv'); save('Fig5_AUROC_error_bar_data', f5, 'Fig 5')
# ------------------------------------------------------------------ per data set supplement
summ = R('all_datasets_summary.csv'); det = R('all_datasets_detailed.csv')
for sub in ('summary', 'detailed'): os.makedirs(os.path.join(a.out, 'Supplement_per_dataset', sub), exist_ok=True)
for ds in summ.dataset.unique():
    summ[summ.dataset == ds].drop(columns='dataset').to_csv(os.path.join(a.out, 'Supplement_per_dataset', 'summary', ds + '.csv'), index=False, lineterminator='\n')
    det[det.dataset == ds].drop(columns='dataset').to_csv(os.path.join(a.out, 'Supplement_per_dataset', 'detailed', ds + '.csv'), index=False, lineterminator='\n')
print(f'  Supplement_per_dataset/summary + detailed : {summ.dataset.nunique()} data sets x 2 files')
# ------------------------------------------------------------------ workbook
with pd.ExcelWriter(os.path.join(a.out, 'All_paper_tables.xlsx'), engine='openpyxl') as xw:
    for sh, df in sheets.items():
        df.to_excel(xw, sheet_name=sh[:31], index=False)
        ws = xw.sheets[sh[:31]]
        for i, col in enumerate(df.columns):
            ws.column_dimensions[chr(65 + i) if i < 26 else 'A' + chr(65 + i - 26)].width = min(60, max(10, len(str(col)) + 2, int(df[col].astype(str).str.len().max()) + 2))
        for c in ws[1]: c.font = Font(bold=True)
print('  All_paper_tables.xlsx  (' + str(len(sheets)) + ' sheets)')
