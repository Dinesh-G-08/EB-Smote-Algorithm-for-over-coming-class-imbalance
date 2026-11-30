"""
Verifies McMetrics.java (macro Type I / Type II / precision / F1 / G-mean / AUPRC / AUROC / accuracy) against
scikit-learn.    python tests/verify_mc_metrics.py     (run from the project folder, after compiling to ./bin)
"""
import subprocess, sys, numpy as np
from sklearn.metrics import (recall_score, precision_score, f1_score, accuracy_score, confusion_matrix,
                             roc_auc_score, average_precision_score)
rng = np.random.default_rng(2024)
cases = []
for _ in range(900):
    K = int(rng.integers(3, 9)); n = int(rng.integers(3 * K, 300))
    w = rng.dirichlet(np.ones(K) * rng.uniform(0.3, 3)); y = rng.choice(K, n, p=w)
    for c in range(K): y[c] = c                                   # every class present
    kind = rng.integers(0, 4)
    if kind == 0: s = rng.random((n, K))                              # random scores
    elif kind == 1: s = np.round(rng.random((n, K)), 1)               # many ties (tree / ANN saturation)
    elif kind == 2: s = rng.normal(size=(n, K)) + 2.0 * np.eye(K)[y]  # informative scores (SVM decision values)
    else: s = rng.dirichlet(np.ones(K) * 0.3, n)                      # peaked probabilities
    cases.append((K, y, s))
inp = "\n".join(f"{K} ; {' '.join(map(str, y))} ; {' '.join(repr(float(v)) for v in s.ravel())}" for K, y, s in cases)
out = subprocess.run(['java', '-cp', 'bin', 'McMetricsCheck'], input=inp, capture_output=True, text=True)
if out.returncode: print(out.stderr); sys.exit(1)
lines = out.stdout.strip().split("\n"); assert len(lines) == len(cases)
names = ['Macro Type I (recall)', 'Macro Type II (specificity)', 'Macro precision', 'Macro F1', 'G-mean', 'Macro AUPRC', 'Macro AUROC', 'Accuracy', 'Per-class recall']
worst = np.zeros(9); bad = 0
for (K, y, s), line in zip(cases, lines):
    v = np.array(list(map(float, line.split()))); lab = list(range(K)); pred = s.argmax(1)
    cm = confusion_matrix(y, pred, labels=lab); n = len(y)
    spec = []
    for c in lab:
        tp = cm[c, c]; fp = cm[:, c].sum() - tp; fn = cm[c].sum() - tp; tn = n - tp - fp - fn
        spec.append(tn / (tn + fp) if tn + fp else 0.0)
    rec = recall_score(y, pred, labels=lab, average=None, zero_division=0)
    ref = [rec.mean(), np.mean(spec), precision_score(y, pred, labels=lab, average='macro', zero_division=0),
           f1_score(y, pred, labels=lab, average='macro', zero_division=0),
           0.0 if (rec == 0).any() else float(np.exp(np.mean(np.log(rec)))),
           np.mean([average_precision_score(y == c, s[:, c]) for c in lab]),
           np.mean([roc_auc_score(y == c, s[:, c]) for c in lab]), accuracy_score(y, pred)]
    d = np.abs(np.array(ref) - v[:8]); dr = np.abs(rec - v[8:8 + K]).max()
    worst[:8] = np.maximum(worst[:8], d); worst[8] = max(worst[8], dr)
    if (d > 1e-9).any() or dr > 1e-9:
        bad += 1
        if bad <= 3: print('MISMATCH', K, ref, v)
print(f"{len(cases)} multiclass test cases (3-8 classes, ties, saturated scores) compared with scikit-learn {__import__('sklearn').__version__}")
for nme, w in zip(names, worst): print(f"  {nme:30s} max |difference| = {w:.2e}")
print('RESULT:', 'ALL MULTICLASS METRICS AGREE WITH SCIKIT-LEARN' if bad == 0 else f'{bad} MISMATCHES')
sys.exit(1 if bad else 0)
