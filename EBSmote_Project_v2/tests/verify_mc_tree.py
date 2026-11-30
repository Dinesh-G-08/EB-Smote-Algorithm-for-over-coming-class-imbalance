"""Compares the Java multiclass decision tree (McTree) with scikit-learn's DecisionTreeClassifier (gini) on random data."""
import subprocess, sys, numpy as np
from sklearn.tree import DecisionTreeClassifier
rng = np.random.default_rng(7); tot = same = 0; worst_cases = 0
for trial in range(60):
    K = int(rng.integers(3, 7)); d = int(rng.integers(2, 8)); nt = int(rng.integers(40, 250)); ne = 80
    centers = rng.normal(0, 1.5, (K, d)); y = rng.integers(0, K, nt); y[:K] = np.arange(K)
    X = centers[y] + rng.normal(0, 1.2, (nt, d)); Q_y = rng.integers(0, K, ne); Q = centers[Q_y] + rng.normal(0, 1.2, (ne, d))
    depth = int(rng.choice([0, 2, 4, 6])); split = int(rng.choice([2, 4, 8, 16]))
    inp = f"{depth} {split} {K} {nt} {ne} {d}\n" + "\n".join(f"{y[i]} " + " ".join(repr(float(v)) for v in X[i]) for i in range(nt)) + "\n" + "\n".join(" ".join(repr(float(v)) for v in Q[i]) for i in range(ne))
    out = subprocess.run(['java', '-cp', 'bin', 'McTreeCheck'], input=inp, capture_output=True, text=True); assert out.returncode == 0, out.stderr
    P = np.array([list(map(float, l.split())) for l in out.stdout.strip().split("\n")])
    # sklearn breaks ties between equally good splits randomly (random_state): the Java tree is compared with the best of 8 seeds
    eqs = []
    for rs in range(8):
        clf = DecisionTreeClassifier(max_depth=None if depth == 0 else depth, min_samples_split=split, random_state=rs).fit(X, y)
        eqs.append(np.isclose(P, clf.predict_proba(Q), atol=1e-9).all(1))
    eq = max(eqs, key=lambda e: e.sum()); tot += ne; same += eq.sum()
    if eq.mean() < 0.9: worst_cases += 1
print(f"{tot} test rows over 60 random trees: identical class-probability vectors in {same} rows ({100*same/tot:.2f} %) vs the best-matching of 8 sklearn tie-breaking seeds")
print(f"trees with < 90 % identical rows: {worst_cases}")
print("RESULT:", "TREE AGREES WITH SCIKIT-LEARN" if same / tot > 0.97 else "CHECK TREE")
