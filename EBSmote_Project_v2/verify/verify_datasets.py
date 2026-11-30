"""
Checks the data set FILES (not the results) against the paper's Table III: number of features, samples, majority and
minority samples and the imbalance ratio.  The minority class is the least frequent label of the last column.

    python verify/verify_datasets.py [folder_with_the_27_csv_files]       (default: datasets)
Writes comparison_with_paper/Table_III_dataset_files_check.csv
"""
import os, sys, glob, pandas as pd
folder = sys.argv[1] if len(sys.argv) > 1 else 'datasets'
here = os.path.dirname(os.path.abspath(__file__)); ref = pd.read_csv(os.path.join(here, '..', 'paper_reference', 'paper_table_III.csv')).set_index('dataset')
rows = []; bad = 0
for ds in ref.index:
    f = os.path.join(folder, ds + '.csv')
    if not os.path.exists(f): rows.append([ds, 'file not found'] + [''] * 8); bad += 1; continue
    d = pd.read_csv(f); lab = d.iloc[:, -1]; vc = lab.value_counts()
    n, nf, mi, ma = len(d), d.shape[1] - 1, int(vc.min()), int(vc.max())
    p = ref.loc[ds]
    ok = (nf == p.features and n == p.samples and mi == p.minority and ma == p.majority and abs(ma / mi - p.imbalance_ratio) < 0.011 and len(vc) == 2)
    bad += not ok
    rows.append([ds, 'identical' if ok else 'DIFFERENT', p.features, nf, p.samples, n, p.majority, ma, p.minority, mi])
out = pd.DataFrame(rows, columns=['dataset', 'status', 'paper_features', 'file_features', 'paper_samples', 'file_samples', 'paper_majority', 'file_majority', 'paper_minority', 'file_minority'])
os.makedirs(os.path.join(here, '..', 'comparison_with_paper'), exist_ok=True)
out.to_csv(os.path.join(here, '..', 'comparison_with_paper', 'Table_III_dataset_files_check.csv'), index=False, lineterminator='\n')
print(out.to_string(index=False)); print(f"\n{len(ref) - bad} of {len(ref)} data set files identical to the paper's Table III")
sys.exit(1 if bad else 0)
