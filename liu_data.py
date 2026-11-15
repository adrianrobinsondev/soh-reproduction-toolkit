"""Load, validate and split the dataset for the Liu et al. baseline.

The .npz file must contain (N = number of samples):
    hi_map      (N, 96, 96)  cell-voltage map
    hi_seq      (N, 2, L)    channel 0 = charge capacity, channel 1 = temperature
    hi_points   (N, 15)      the 15 engineered features
    soh         (N,)         measured SOH as a fraction (e.g. 0.93)
    vehicle_id  (N,)         optional source-vehicle metadata

Nothing is generated, filled in or modified here: invalid data raises an error. The checks confirm structure
only; that the data comes from the paper's extraction and labelling method is up to whoever builds the file.
"""
import numpy as np

SHAPES = {'hi_map': (96, 96), 'hi_points': (15,), 'soh': ()}

def validate(data, min_samples=5, check_constant=True):
    missing = [k for k in [*SHAPES, 'hi_seq'] if k not in data]
    if missing:
        raise ValueError(f"Missing arrays: {missing}")
    if data['soh'].ndim != 1:
        raise ValueError(f"'soh' has shape {data['soh'].shape}, expected (N,)")
    n = len(data['soh'])
    if n < min_samples:
        raise ValueError(
            f"need at least {min_samples} samples for train/validation/test splits; got {n}"
        )
    problems = [f"'{k}' has shape {data[k].shape[1:]}, expected {s}" for k, s in SHAPES.items() if data[k].shape != (n, *s)]
    if (
        data['hi_seq'].ndim != 3
        or data['hi_seq'].shape[:2] != (n, 2)
        or data['hi_seq'].shape[2] == 0
    ):
        problems.append(f"'hi_seq' has shape {data['hi_seq'].shape}, expected ({n}, 2, L)")
    if 'vehicle_id' in data and data['vehicle_id'].shape != (n,):
        problems.append(f"'vehicle_id' has shape {data['vehicle_id'].shape}, expected ({n},)")
    if problems:
        raise ValueError("; ".join(problems))
    for k in ('hi_map', 'hi_seq', 'hi_points', 'soh'):
        if not np.isfinite(data[k]).all():
            problems.append(f"'{k}' has NaN or infinite values")
        elif check_constant and data[k].std() < 1e-9:
            problems.append(f"'{k}' is constant")
    if not 0.3 < np.median(data['soh']) < 1.3:
        problems.append("'soh' must be a fraction (e.g. 0.93), not a percentage")
    if np.any(data['soh'] <= 0):
        problems.append("'soh' labels must be greater than zero for MAPE calculation")
    if problems:
        raise ValueError("; ".join(problems))

def load_hi_dataset(path):
    with np.load(path, allow_pickle=False) as f:
        data = {k: f[k] for k in f.files}
    validate(data)
    return data

def split_by_sample(sample_count, test_frac=0.2, seed=0):
    """Return random sample-level train/test indices as described in the paper."""
    if sample_count < 2:
        raise ValueError("at least 2 samples are required for a train/test split")
    if not 0 < test_frac < 1:
        raise ValueError("test_frac must be between 0 and 1")
    shuffled_indices = np.random.default_rng(seed).permutation(sample_count)
    test_count = min(sample_count - 1, max(1, round(test_frac * sample_count)))
    return shuffled_indices[test_count:], shuffled_indices[:test_count]
