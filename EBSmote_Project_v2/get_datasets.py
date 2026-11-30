#!/usr/bin/env python3
"""
Download the 27 imbalanced datasets of the paper (Table III) and store them as CSV files in ./datasets

Run ONCE on a computer with internet access:

    pip install imbalanced-learn pandas numpy
    python get_datasets.py                 # all 27 datasets
    python get_datasets.py ecoli abalone   # only some of them

The datasets come from the imbalanced-learn benchmark collection (UCI / KDD / LIBSVM, the same
sources as the paper). Each CSV has a header row, numeric feature columns f0..fN and the class label
in the LAST column named "target": 1 = minority class, 0 = majority class.
"""
import os
import sys

# the 27 datasets of Table III of the paper, in the paper's order
PAPER_DATASETS = [
    "ecoli", "optical_digits", "satimage", "pen_digits", "abalone", "sick_euthyroid", "spectrometer",
    "car_eval_34", "isolet", "us_crime", "yeast_ml8", "scene", "libras_move", "thyroid_sick", "coil_2000",
    "arrhythmia", "solar_flare_m0", "oil", "car_eval_4", "wine_quality", "letter_img", "yeast_me2",
    "webpage", "ozone_level", "mammography", "protein_homo", "abalone_19",
]


def write_all(datasets, out_dir, names):
    """datasets: dict name -> object with .data (n x d array) and .target (labels, 1 = minority)."""
    import numpy as np
    os.makedirs(out_dir, exist_ok=True)
    for name in names:
        if name not in datasets:
            print(f"  {name}: not available, skipped")
            continue
        bunch = datasets[name]
        X = np.asarray(bunch.data, dtype=float)
        y = (np.asarray(bunch.target) == 1).astype(int)  # imbalanced-learn: +1 = minority, -1 = majority
        header = ",".join([f"f{i}" for i in range(X.shape[1])] + ["target"])
        path = os.path.join(out_dir, f"{name}.csv")
        np.savetxt(path, np.column_stack([X, y]), delimiter=",", header=header, comments="", fmt="%.10g")
        print(f"  {name}: {X.shape[0]} samples, {X.shape[1]} features, {int(y.sum())} minority "
              f"(imbalance ratio {(len(y) - y.sum()) / max(1, y.sum()):.2f}) -> {path}")


def main():
    names = sys.argv[1:] or PAPER_DATASETS
    unknown = [n for n in names if n not in PAPER_DATASETS]
    if unknown:
        sys.exit(f"Unknown dataset(s): {unknown}\nAvailable: {PAPER_DATASETS}")
    try:
        from imblearn.datasets import fetch_datasets
    except ImportError:
        sys.exit("Please run:  pip install imbalanced-learn pandas numpy")
    here = os.path.dirname(os.path.abspath(__file__))
    print("Downloading (this can take a few minutes, protein_homo is large) ...")
    data = fetch_datasets(data_home=os.path.join(here, ".imblearn_cache"), filter_data=tuple(names), verbose=True)
    write_all(data, os.path.join(here, "datasets"), names)
    print("\nDone. Next: run_all.bat   (Windows)   or   ./run_all.sh   (Linux/Mac)")


if __name__ == "__main__":
    main()
