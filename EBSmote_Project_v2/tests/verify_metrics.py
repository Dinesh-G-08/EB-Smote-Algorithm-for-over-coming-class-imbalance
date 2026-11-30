"""
Verifies Metrics.java (Type I, Type II, Precision, AUROC, AUPRC) against scikit-learn.

    python tests/verify_metrics.py            (run from the project folder, after compiling to ./bin)

Test cases: random scores, heavily tied scores (decision-tree leaf fractions), class-conditional
Gaussians, perfect / inverted / constant scores, tiny test sets and strongly imbalanced sets.
"""
import subprocess, sys, numpy as np
from sklearn.metrics import roc_auc_score, average_precision_score, confusion_matrix

rng = np.random.default_rng(12345)
cases = []                                   # (threshold, y, scores, label)
def add(label, y, s, thr):
    y = np.asarray(y, int); s = np.asarray(s, float)
    if y.sum() in (0, len(y)): return
    cases.append((thr, y, s, label))

for _ in range(600):                          # 1 continuous scores
    n = int(rng.integers(8, 400)); p = rng.uniform(0.02, 0.5)
    y = (rng.random(n) < p).astype(int); add('continuous', y, rng.random(n), rng.choice([0.0, 0.3, 0.5, 0.7]))
for _ in range(600):                          # 2 decision-tree style: few distinct values -> many ties
    n = int(rng.integers(8, 400)); p = rng.uniform(0.02, 0.5); y = (rng.random(n) < p).astype(int)
    k = int(rng.integers(2, 8)); vals = np.round(rng.random(k), 3)
    add('tied (tree)', y, rng.choice(vals, n), 0.5)
for _ in range(600):                          # 3 separable-ish gaussians (SVM decision values, threshold 0)
    n = int(rng.integers(10, 500)); p = rng.uniform(0.02, 0.4); y = (rng.random(n) < p).astype(int)
    add('gaussian', y, rng.normal(0, 1, n) + y * rng.uniform(0, 3), 0.0)
for _ in range(200):                          # 4 saturated scores (ANN sigmoid output) with exact 0 / 1 values
    n = int(rng.integers(10, 300)); y = (rng.random(n) < 0.15).astype(int)
    s = np.clip(np.round(rng.normal(0.2, 0.4, n) + 0.5 * y, 2), 0, 1); add('saturated', y, s, 0.5)
for n in (2, 3, 4, 5, 10):                    # 5 tiny sets
    for _ in range(40):
        y = (rng.random(n) < 0.4).astype(int); add('tiny', y, rng.random(n), 0.5)
add('perfect', [1,1,0,0,0,0], [.9,.8,.3,.2,.1,.05], 0.5)
add('inverted', [1,1,0,0,0,0], [.1,.2,.7,.8,.9,.95], 0.5)
add('constant', [1,0,0,0,1,0], [.5]*6, 0.5)
add('all predicted positive', [1,0,0,0,1,0], [.9]*6, 0.5)
add('none predicted positive', [1,0,0,0,1,0], [.1]*6, 0.5)
add('1 minority in 1000', [1]+[0]*999, rng.random(1000), 0.5)

inp = "\n".join(f"{t} ; {' '.join(map(str,y))} ; {' '.join(repr(float(v)) for v in s)}" for t, y, s, _ in cases)
out = subprocess.run(['java', '-cp', 'bin', 'MetricsCheck'], input=inp, capture_output=True, text=True)
if out.returncode: print(out.stderr); sys.exit(1)
lines = out.stdout.strip().split("\n")
assert len(lines) == len(cases), (len(lines), len(cases))

names = ['Type I (recall)', 'Type II (specificity)', 'Precision', 'AUROC', 'AUPRC (average precision)']
worst = np.zeros(5); bad = 0
for (thr, y, s, lab), line in zip(cases, lines):
    v = list(map(float, line.split()))
    pred = (s > thr).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    ref = [tp / (tp + fn), tn / (tn + fp), tp / (tp + fp) if tp + fp else 0.0, roc_auc_score(y, s), average_precision_score(y, s)]
    d = np.abs(np.array(ref) - np.array(v[:5])); worst = np.maximum(worst, d)
    if (d > 1e-9).any() or [tp, fn, fp, tn] != [int(x) for x in v[5:]]:
        bad += 1
        if bad <= 5: print('MISMATCH', lab, thr, ref, v)
print(f"{len(cases)} test cases compared with scikit-learn {__import__('sklearn').__version__}")
for n, w in zip(names, worst): print(f"  {n:28s} max |difference| = {w:.2e}")
print('RESULT:', 'ALL METRICS AGREE WITH SCIKIT-LEARN' if bad == 0 else f'{bad} MISMATCHES')
sys.exit(1 if bad else 0)
