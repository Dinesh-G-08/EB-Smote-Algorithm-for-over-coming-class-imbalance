"""
Independent check of MC-EB-SMOTE (Algorithms 1-MC and 2-MC) on real data, using only numpy:
  (1) border / outlier / safe sets recomputed with brute-force neighbours equal the Java output
  (2) after resampling every minority class has exactly round(r * (n_major + generated)) samples
  (3) every synthetic sample is a convex combination (1-E)(phi*p_i + (1-phi)*p_k) + E*t_j of two border samples of its
      own class and one border sample of another class (so it lies inside the triangle)
  (4) for K = 2 the method reduces to the binary EB-Smote: identical border sets
      python tests/verify_mc_algorithm.py            (run from the project folder, after compiling to ./bin)
"""
import subprocess, sys, itertools, numpy as np, pandas as pd, os, shutil
M, LAM, R, E = 5, 3.0, 1.0, 0.3
ok = True
def chk(name, cond, detail=''):
    global ok; ok &= bool(cond); print(('PASS ' if cond else 'FAIL ') + name + (' ' + detail if detail else ''))
def java(*a): 
    r = subprocess.run(['java', '-cp', 'bin', 'EBSmote', *a], capture_output=True, text=True); assert r.returncode == 0, r.stderr; return r.stdout
shutil.rmtree('out_verify', ignore_errors=True)
for ds in ['glass', 'ecoli6']:
    path = f'datasets_multiclass/{ds}.csv'
    java('--multiclass', '--out', 'out_verify', '--alpha', str(M), '--lambda', str(LAM), '--r', str(R), '--expand-alpha', str(E), '--expand-beta', str(E), path)
    rd = lambda p: pd.read_csv(p, dtype=str)
    d = rd(path); X = d.iloc[:, :-1].astype(float).values; y = d.iloc[:, -1].values
    bor = rd(f'out_verify/{ds}/mc_border_samples.csv'); syn = rd(f'out_verify/{ds}/mc_synthetic_samples.csv')
    cls = sorted(set(y), key=lambda c: (-(y == c).sum(), c)); size = {c: (y == c).sum() for c in cls}; major = cls[0]
    # (1) brute-force Algorithm 1-MC
    D = ((X[:, None, :] - X[None, :, :]) ** 2).sum(-1); np.fill_diagonal(D, np.inf)
    border = np.zeros(len(X), bool)
    for i in range(len(X)):
        nn = np.argsort(D[i], kind='stable')[:M]; other = (y[nn] != y[i]).sum()
        border[i] = (other != M) and (M / LAM <= other)
    ref = {tuple(np.round(X[i], 6)) + (y[i],) for i in np.where(border)[0]}
    got = {tuple(np.round(r[:-1].astype(float), 6)) + (str(r[-1]),) for r in bor.values}
    chk(f'{ds}: border sets equal the independent computation ({len(ref)} border samples)', ref == got)
    # (2) exact class sizes
    gen = syn.iloc[:, -1].value_counts().to_dict()
    gmaj = gen.get(major, 0); target = int(np.floor(R * (size[major] + gmaj) + 0.5))
    sizes_ok = all(size[c] + gen.get(c, 0) == max(target, size[c]) for c in cls if c != major)
    chk(f'{ds}: all minority classes reach exactly {target} samples (largest class {size[major]} + {gmaj} generated)', sizes_ok)
    # (3) triangle / convex-combination property
    Bc = {c: np.array([X[i] for i in np.where(border)[0] if y[i] == c]) for c in cls}
    n_ok = 0; n_tot = 0
    for r in syn.values:
        c = str(r[-1]); g = r[:-1].astype(float); n_tot += 1
        e = E; seeds = Bc[c] if len(Bc[c]) else X[y == c]
        enemies = np.array([X[i] for i in np.where(border)[0] if y[i] != c]) if len([1 for i in np.where(border)[0] if y[i] != c]) else X[y != c]
        found = False
        for t in enemies:
            u = (g - e * t) / (1 - e)                         # must be phi*p_i + (1-phi)*p_k
            for a_, b_ in itertools.combinations_with_replacement(range(len(seeds)), 2):
                p, q = seeds[a_], seeds[b_]; dpq = q - p; den = (dpq ** 2).sum()
                phi_c = 0.0 if den == 0 else ((u - p) @ dpq) / den       # position on the segment
                if -1e-4 <= phi_c <= 1 + 1e-4 and np.abs(p + phi_c * dpq - u).max() < 2e-4: found = True; break
            if found: break
        n_ok += found
    chk(f'{ds}: all {n_tot} synthetic samples are convex combinations of 2 same-class + 1 other-class border samples', n_ok == n_tot, f'({n_ok}/{n_tot})')

# (4) K = 2 reduces to the binary method
java('--out', 'out_verify/bin', '--alpha', '5', '--beta', '5', '--lambda', '3', '--r', '1', 'datasets/synthetic_a.csv:pos')
java('--multiclass', '--out', 'out_verify/mc2', '--alpha', '5', '--lambda', '3', '--r', '1', 'datasets/synthetic_a.csv')
def load(p): return {tuple(np.round(r.astype(float), 4)) for r in pd.read_csv(p).iloc[:, :3].values}
b_min = load('out_verify/bin/synthetic_a/border_minority.csv'); b_maj = load('out_verify/bin/synthetic_a/border_majority.csv')
mc = rd('out_verify/mc2/synthetic_a/mc_border_samples.csv')
mc_min = {tuple(np.round(r[:3].astype(float), 4)) for r in mc.values if str(r[-1]) == 'pos'}; mc_maj = {tuple(np.round(r[:3].astype(float), 4)) for r in mc.values if str(r[-1]) == 'neg'}
chk(f'K=2: MC border sets = binary Algorithm 1 sets ({len(b_min)} minority, {len(b_maj)} majority)', b_min == mc_min and b_maj == mc_maj)
print('\nALL CHECKS PASSED' if ok else '\nSOME CHECKS FAILED'); sys.exit(0 if ok else 1)
