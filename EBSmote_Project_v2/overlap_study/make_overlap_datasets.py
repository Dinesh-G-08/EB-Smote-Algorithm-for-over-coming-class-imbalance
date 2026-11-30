"""
Artificial data sets of the overlap study (paper Section IV-E, Table VIII).

Each data set has 1000 samples (900 majority, 100 minority, imbalance ratio 9:1) and two features x, y:
  y ~ Uniform[0, 100] for both classes
  x ~ Uniform[50, 100] for the minority class (all overlap levels)
  x ~ Uniform[0 + o/2, 50 + o/2] for the majority class, where o is the overlap level in percent
      (o = 0 -> [0, 50]; o = 10 -> [10, 60]; ...; o = 100 -> [50, 100])
Usage:  python overlap_study/make_overlap_datasets.py [output_folder]     (default: overlap_study/datasets)
"""
import os, sys
import numpy as np

out = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(os.path.abspath(__file__)), 'datasets')
os.makedirs(out, exist_ok=True)
for o in range(10, 101, 10):
    rng = np.random.default_rng(1000 + o)
    lo = o / 2.0
    maj = np.column_stack([rng.uniform(lo, 50 + lo, 900), rng.uniform(0, 100, 900), np.zeros(900, int)])
    mino = np.column_stack([rng.uniform(50, 100, 100), rng.uniform(0, 100, 100), np.ones(100, int)])
    data = np.vstack([maj, mino]); rng.shuffle(data)
    with open(os.path.join(out, f'overlap_{o:03d}.csv'), 'w') as f:
        f.write('x,y,target\n')
        for r in data: f.write(f'{r[0]:.4f},{r[1]:.4f},{int(r[2])}\n')
print('wrote 10 data sets to', out)
