"""Load, validate and split the dataset for the Liu et al. baseline.

The .npz file must contain (N = number of samples):
    hi_map      (N, 96, 96)  cell-voltage map
    hi_seq      (N, 2, L)    channel 0 = charge capacity, channel 1 = temperature
    hi_points   (N, 15)      the 15 engineered features
    soh         (N,)         measured SOH as a fraction (e.g. 0.93)
    vehicle_id  (N,)         source vehicle, so splits never share a vehicle

Nothing is generated, filled in or modified here: invalid data raises an error. The checks confirm structure
only; that the data comes from the paper's extraction and labelling method is up to whoever builds the file.
"""
import numpy as np

SHAPES = {'hi_map': (96, 96), 'hi_points': (15,), 'soh': (), 'vehicle_id': ()}
MIN_VEHICLES = 10

def validate(data):
    missing = [k for k in [*SHAPES, 'hi_seq'] if k not in data]
    if missing:
        raise ValueError(f"Missing arrays: {missing}")
    n = len(data['soh'])
    problems = [f"'{k}' has shape {data[k].shape[1:]}, expected {s}" for k, s in SHAPES.items() if data[k].shape != (n, *s)]
    if data['hi_seq'].ndim != 3 or data['hi_seq'].shape[:2] != (n, 2):
        problems.append(f"'hi_seq' has shape {data['hi_seq'].shape}, expected ({n}, 2, L)")
    if problems:
        raise ValueError("; ".join(problems))
    for k in ('hi_map', 'hi_seq', 'hi_points', 'soh'):
        if not np.isfinite(data[k]).all():
            problems.append(f"'{k}' has NaN or infinite values")
        elif data[k].std() < 1e-9:
            problems.append(f"'{k}' is constant")
    if not 0.3 < np.median(data['soh']) < 1.3:
        problems.append("'soh' must be a fraction (e.g. 0.93), not a percentage")
    if len(np.unique(data['vehicle_id'])) < MIN_VEHICLES:
        problems.append(f"need at least {MIN_VEHICLES} vehicles for vehicle-wise splits")
    if problems:
        raise ValueError("; ".join(problems))

def load_hi_dataset(path):
    with np.load(path, allow_pickle=False) as f:
        data = {k: f[k] for k in f.files}
    validate(data)
    return data

def split_by_vehicle(vehicle_id, test_frac=0.2, val_frac=0.2, seed=0):
    """Return train/val/test sample indices; each vehicle is in exactly one split.

    test_frac of the vehicles are held out for testing; val_frac of the remaining vehicles are used for validation.
    """
    vehicles = np.random.default_rng(seed).permutation(np.unique(vehicle_id))
    n_test = max(1, round(test_frac * len(vehicles)))
    n_val = max(1, round(val_frac * (len(vehicles) - n_test)))
    groups = [vehicles[n_test + n_val:], vehicles[n_test:n_test + n_val], vehicles[:n_test]]
    return tuple(np.flatnonzero(np.isin(vehicle_id, g)) for g in groups)
