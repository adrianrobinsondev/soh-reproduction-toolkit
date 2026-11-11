"""Robustness experiments, separate from the paper-style pipeline."""
import argparse
import json
import os
import platform
import random
import time
import warnings

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

from liu_data import load_hi_dataset, split_by_sample
from models import LiuMultiModalNet

MODALITIES = ('hi_map', 'hi_seq', 'hi_points')
NUM_MODALITIES = len(MODALITIES)
NOISE_LEVELS = (0.0, 0.01, 0.03, 0.05)
MIN_BOOTSTRAP_VEHICLES = 5


def _warn_if_bootstrap_is_underpowered(vehicle_ids):
    vehicle_count = len(np.unique(vehicle_ids))
    if vehicle_count < MIN_BOOTSTRAP_VEHICLES:
        warnings.warn(
            f"vehicle-bootstrap confidence intervals are not reported: the held-out "
            f"test set has {vehicle_count} distinct vehicles; at least "
            f"{MIN_BOOTSTRAP_VEHICLES} are required",
            RuntimeWarning,
            stacklevel=2,
        )
        return False
    return True


def split_by_vehicle(vehicle_ids, seed=0):
    """Split whole vehicles into approximately 64/16/20% train/validation/test."""
    from sklearn.model_selection import GroupShuffleSplit

    vehicle_ids = np.asarray(vehicle_ids)
    if vehicle_ids.ndim != 1 or len(vehicle_ids) == 0:
        raise ValueError("vehicle_ids must be a non-empty one-dimensional array")
    unique_vehicles = np.unique(vehicle_ids)
    if len(unique_vehicles) < 3:
        raise ValueError(
            "vehicle-held-out extensions require at least 3 distinct vehicles; "
            "use a time-separated pilot for one-vehicle data"
        )
    all_indices = np.arange(len(vehicle_ids))
    test_split = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=seed)
    train_val, test = next(test_split.split(all_indices, groups=vehicle_ids))
    val_split = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=seed + 1)
    train_relative, val_relative = next(
        val_split.split(train_val, groups=vehicle_ids[train_val])
    )
    train, val = train_val[train_relative], train_val[val_relative]
    return train, val, test


def _split_extension_data(data, split_mode, seed):
    if split_mode == 'vehicle':
        return split_by_vehicle(data['vehicle_id'], seed)
    if split_mode == 'sample':
        train_val, test = split_by_sample(len(data['soh']), seed=seed)
        train_relative, val_relative = split_by_sample(len(train_val), seed=seed + 1)
        return train_val[train_relative], train_val[val_relative], test
    raise ValueError(f"unknown split mode: {split_mode}")


def _validate_extension_data(data, split_mode='vehicle'):
    """Validate labels, feature shapes, and vehicle metadata before a run."""
    if split_mode not in ('vehicle', 'sample'):
        raise ValueError(f"unknown split mode: {split_mode}")
    required = (*MODALITIES, 'soh')
    if split_mode == 'vehicle':
        required += ('vehicle_id',)
    missing = [key for key in required if key not in data]
    if missing:
        raise ValueError(f"extension data is missing required arrays: {missing}")

    soh = np.asarray(data['soh'])
    if soh.ndim != 1 or len(soh) == 0:
        raise ValueError(f"'soh' must have shape (N,), got {soh.shape}")
    sample_count = len(soh)
    expected_shapes = {
        'hi_map': (sample_count, 96, 96),
        'hi_seq': (sample_count, 2, None),
        'hi_points': (sample_count, 15),
    }
    if 'vehicle_id' in data:
        expected_shapes['vehicle_id'] = (sample_count,)
    for key, expected in expected_shapes.items():
        values = np.asarray(data[key])
        shape_matches = (
            values.ndim == 3 and values.shape[:2] == expected[:2]
            and values.shape[2] > 0
            if key == 'hi_seq' else values.shape == expected
        )
        if not shape_matches:
            expected_text = '(N, 2, L) with L > 0' if key == 'hi_seq' else str(expected)
            raise ValueError(
                f"'{key}' has shape {values.shape}, expected {expected_text}"
            )
        if key != 'vehicle_id' and not np.isfinite(values).all():
            raise ValueError(f"'{key}' contains NaN or infinite values")

    if np.any(soh <= 0) or not np.isfinite(soh).all():
        raise ValueError("'soh' labels must be finite and greater than zero")
    if not 0.3 < float(np.median(soh)) < 1.3:
        raise ValueError("'soh' must be a fraction (for example 0.93), not a percentage")

    if 'vehicle_id' in data:
        vehicle_ids = np.asarray(data['vehicle_id'])
        if pd.isna(vehicle_ids).any():
            raise ValueError("'vehicle_id' cannot contain missing values")
        if split_mode == 'vehicle' and len(np.unique(vehicle_ids)) < 3:
            raise ValueError("vehicle-held-out extensions require at least 3 distinct vehicles")


def _fit_input_normalizer(train_inputs):
    """Fit modality normalization statistics from training samples only."""
    train_map, train_seq, train_points = [
        np.asarray(value, dtype=np.float32) for value in train_inputs
    ]
    map_mean, map_std = train_map.mean(), train_map.std() + 1e-8
    seq_mean = train_seq.mean(axis=(0, 2), keepdims=True)
    seq_std = train_seq.std(axis=(0, 2), keepdims=True) + 1e-8
    point_mean = train_points.mean(axis=0)
    point_std = train_points.std(axis=0) + 1e-8
    return {
        'hi_map': {'mean': map_mean, 'std': map_std},
        'hi_seq': {'mean': seq_mean, 'std': seq_std},
        'hi_points': {'mean': point_mean, 'std': point_std},
    }


def _apply_input_normalizer(inputs, stats):
    normalized = []
    for maps, sequences, points in inputs:
        normalized.append((
            (
                (np.asarray(maps, dtype=np.float32) - stats['hi_map']['mean'])
                / stats['hi_map']['std']
            ),
            (
                (np.asarray(sequences, dtype=np.float32) - stats['hi_seq']['mean'])
                / stats['hi_seq']['std']
            ),
            (
                (np.asarray(points, dtype=np.float32) - stats['hi_points']['mean'])
                / stats['hi_points']['std']
            ),
        ))
    return normalized


def normalize_inputs(train_inputs, inputs):
    """Normalize maps, sequences, and points using training samples only."""
    stats = _fit_input_normalizer(train_inputs)
    return _apply_input_normalizer(inputs, stats)


def apply_missing_stream(inputs, missing):
    """Mean-impute a normalized modality (zero) and return its availability flags."""
    if missing not in MODALITIES:
        raise ValueError(f"unknown modality: {missing}")
    corrupted = [np.array(value, copy=True) for value in inputs]
    availability = np.ones((len(corrupted[0]), NUM_MODALITIES), dtype=np.float32)
    modality_index = MODALITIES.index(missing)
    corrupted[modality_index].fill(0.0)
    availability[:, modality_index] = 0.0
    return tuple(corrupted), availability


def smooth_voltage_maps(maps):
    """Smooth each cell's voltage profile along charging time (map rows)."""
    tensor = torch.as_tensor(np.asarray(maps, dtype=np.float32))[:, None]
    smoothed = F.avg_pool2d(
        F.pad(tensor, (0, 0, 1, 1), mode='replicate'), (3, 1), stride=1
    )
    return smoothed[:, 0].cpu().numpy()


class ExtensionFusionNet(nn.Module):
    """Liu model with the original fusion head and optional availability inputs."""

    def __init__(self, use_indicators):
        super().__init__()
        self.backbone = LiuMultiModalNet()
        original_fusion = self.backbone.fusion
        if use_indicators:
            self.fusion = nn.Sequential(
                nn.Linear(
                    original_fusion[0].in_features + NUM_MODALITIES,
                    original_fusion[0].out_features,
                ),
                nn.ReLU(),
                nn.Linear(
                    original_fusion[2].in_features,
                    original_fusion[2].out_features,
                ),
            )
        else:
            self.fusion = original_fusion
        self.backbone.fusion = nn.Identity()
        self.use_indicators = use_indicators

    def forward(self, maps, sequences, points, availability=None):
        branches = (
            self.backbone.map_branch(maps),
            self.backbone.seq_branch(sequences),
            self.backbone.point_branch(points),
        )
        fused = torch.cat(branches, dim=1)
        if self.use_indicators:
            if availability is None:
                raise ValueError("availability indicators are required by this model")
            fused = torch.cat((fused, availability), dim=1)
        return self.fusion(fused)


class ResidualDenoiser(nn.Module):
    """Three-layer residual CNN that predicts a correction to a voltage map."""

    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(1, 32, 3, padding=1)
        self.conv2 = nn.Conv2d(32, 32, 3, padding=1)
        self.conv3 = nn.Conv2d(32, 1, 3, padding=1)
        nn.init.zeros_(self.conv3.weight)
        nn.init.zeros_(self.conv3.bias)

    def forward(self, maps):
        residual = self.conv3(F.relu(self.conv2(F.relu(self.conv1(maps)))))
        return maps + residual


def _tensor_inputs(inputs, device):
    maps, sequences, points = inputs
    return (
        torch.as_tensor(maps[:, None], dtype=torch.float32, device=device),
        torch.as_tensor(sequences, dtype=torch.float32, device=device),
        torch.as_tensor(points, dtype=torch.float32, device=device),
    )


def _training_batches(sample_count, batch_size):
    """Shuffle indices and merge a final singleton into the previous batch."""
    if sample_count < 2:
        raise ValueError("training requires at least two samples for BatchNorm layers")
    batches = list(torch.randperm(sample_count).split(batch_size))
    if len(batches) > 1 and len(batches[-1]) == 1:
        batches[-2] = torch.cat((batches[-2], batches[-1]))
        batches.pop()
    return batches


def _set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _fit_soh_model(
    train_inputs, train_targets, val_inputs, val_targets, seed, epochs, batch_size,
    use_indicators=False, dropout=False, train_availability=None,
):
    """Train an SOH model and return its best validation checkpoint."""
    _set_seed(seed)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    train_tensors = _tensor_inputs(train_inputs, torch.device('cpu'))
    val_tensors = _tensor_inputs(val_inputs, torch.device('cpu'))

    # Standardize targets using training statistics so the model trains on a stable scale.
    target_mean = float(np.mean(train_targets))
    target_std = float(np.std(train_targets) + 1e-8)
    y_train = torch.as_tensor(
        (train_targets - target_mean) / target_std, dtype=torch.float32
    ).view(-1, 1)
    y_val = torch.as_tensor(
        (val_targets - target_mean) / target_std, dtype=torch.float32
    ).view(-1, 1)
    if use_indicators:
        train_availability = torch.as_tensor(
            train_availability, dtype=torch.float32
        )
        val_availability = torch.ones(
            (len(val_targets), NUM_MODALITIES), dtype=torch.float32
        )
    model = ExtensionFusionNet(use_indicators).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    criterion = nn.MSELoss()
    # Keep the parameter values from the epoch with the lowest validation error.
    best_loss, best_state = float('inf'), None

    for _ in range(epochs):
        model.train()
        # Shuffle training samples each epoch, then group them into mini-batches.
        for indices in _training_batches(len(y_train), batch_size):
            batch = [tensor[indices].to(device) for tensor in train_tensors]
            availability = (
                train_availability[indices].to(device) if use_indicators else None
            )
            if dropout:
                # Randomly hide one modality for selected samples to practice missing-input prediction.
                dropped = torch.rand(len(indices), device=device) >= 0.5
                selected = torch.randint(
                    0, NUM_MODALITIES, (len(indices),), device=device
                )
                for modality_index in range(NUM_MODALITIES):
                    rows = dropped & (selected == modality_index)
                    batch[modality_index][rows] = 0.0
                    availability[rows, modality_index] = 0.0

            # Update the model to reduce prediction error on this training batch.
            optimizer.zero_grad()
            prediction = model(*batch, availability=availability)
            loss = criterion(prediction, y_train[indices].to(device))
            loss.backward()
            optimizer.step()

        model.eval()
        with torch.no_grad():
            val_loss_total = 0.0
            for start in range(0, len(y_val), batch_size):
                end = min(start + batch_size, len(y_val))
                val_batch = [tensor[start:end].to(device) for tensor in val_tensors]
                val_indicators = (
                    val_availability[start:end].to(device) if use_indicators else None
                )
                val_prediction = model(*val_batch, availability=val_indicators)
                val_loss_total += criterion(
                    val_prediction, y_val[start:end].to(device)
                ).item() * (end - start)
            val_loss = val_loss_total / len(y_val)
        if val_loss < best_loss:
            # Save the best epoch, rather than automatically using the final one.
            best_loss = val_loss
            best_state = {
                name: value.detach().clone()
                for name, value in model.state_dict().items()
            }
    if best_state is None:
        raise RuntimeError("SOH model training did not produce a validation checkpoint")
    # Restore the best checkpoint and return the scaling values needed for predictions.
    model.load_state_dict(best_state)
    return model, target_mean, target_std, device, best_loss


def _predict(model, inputs, availability, target_mean, target_std, device):
    model.eval()
    tensors = _tensor_inputs(inputs, torch.device('cpu'))
    indicators = None if availability is None else torch.as_tensor(
        availability, dtype=torch.float32
    )
    predictions = []
    with torch.no_grad():
        for start in range(0, len(tensors[0]), 64):
            end = start + 64
            batch = [tensor[start:end].to(device) for tensor in tensors]
            batch_indicators = (
                None if indicators is None else indicators[start:end].to(device)
            )
            predictions.append(
                model(*batch, availability=batch_indicators).cpu().numpy().reshape(-1)
            )
    output = np.concatenate(predictions)
    return output * target_std + target_mean


def _basic_metrics(y_true, prediction):
    """Return regression metrics, with MAE/RMSE expressed in SOH percentage points."""
    y_true = np.asarray(y_true, dtype=float)
    prediction = np.asarray(prediction, dtype=float)
    error = (y_true - prediction) * 100.0
    nonzero = y_true != 0
    return {
        'MAPE': float(np.mean(np.abs(error[nonzero] / (100 * y_true[nonzero]))) * 100),
        'MAE': float(np.mean(np.abs(error))),
        'RMSE': float(np.sqrt(np.mean(error ** 2))),
        'R2': float(1 - np.sum(error ** 2) / np.sum((100 * (y_true - np.mean(y_true))) ** 2))
        if np.var(y_true) > 0 else float('nan'),
    }


def _metrics(y_true, prediction, vehicle_ids, seed):
    y_true, prediction = np.asarray(y_true), np.asarray(prediction)
    metrics = _basic_metrics(y_true, prediction)
    low_soh = y_true < 0.85
    metrics.update({
        'SOH_below_85_count': int(low_soh.sum()),
        'SOH_below_85_MAPE': (
            _basic_metrics(y_true[low_soh], prediction[low_soh])['MAPE']
            if np.any(low_soh) else float('nan')
        ),
        'SOH_below_85_MAE': (
            _basic_metrics(y_true[low_soh], prediction[low_soh])['MAE']
            if np.any(low_soh) else float('nan')
        ),
        'SOH_below_85_RMSE': (
            _basic_metrics(y_true[low_soh], prediction[low_soh])['RMSE']
            if np.any(low_soh) else float('nan')
        ),
    })
    if vehicle_ids is None:
        metrics.update({
            key: float('nan') for key in (
                'Vehicle_level_MAPE', 'Vehicle_level_MAE', 'Vehicle_level_RMSE',
                'MAPE_CI_low', 'MAPE_CI_high', 'MAE_CI_low', 'MAE_CI_high',
                'RMSE_CI_low', 'RMSE_CI_high',
            )
        })
        return metrics
    vehicle_ids = np.asarray(vehicle_ids)
    unique_vehicles = np.unique(vehicle_ids)
    vehicle_y = np.array([y_true[vehicle_ids == vehicle].mean() for vehicle in unique_vehicles])
    vehicle_prediction = np.array([
        prediction[vehicle_ids == vehicle].mean() for vehicle in unique_vehicles
    ])
    vehicle_metrics = _basic_metrics(vehicle_y, vehicle_prediction)
    metrics['Vehicle_level_MAPE'] = vehicle_metrics['MAPE']
    metrics['Vehicle_level_MAE'] = vehicle_metrics['MAE']
    metrics['Vehicle_level_RMSE'] = vehicle_metrics['RMSE']
    if not _warn_if_bootstrap_is_underpowered(unique_vehicles):
        metrics.update({
            'MAPE_CI_low': float('nan'),
            'MAPE_CI_high': float('nan'),
            'MAE_CI_low': float('nan'),
            'MAE_CI_high': float('nan'),
            'RMSE_CI_low': float('nan'),
            'RMSE_CI_high': float('nan'),
        })
        return metrics
    rng = np.random.default_rng(seed)
    bootstrap_mape, bootstrap_mae, bootstrap_rmse = [], [], []
    for _ in range(1000):
        sampled_vehicles = rng.choice(unique_vehicles, size=len(unique_vehicles), replace=True)
        sampled = np.concatenate([
            np.flatnonzero(vehicle_ids == vehicle) for vehicle in sampled_vehicles
        ])
        sampled_metrics = _basic_metrics(y_true[sampled], prediction[sampled])
        bootstrap_mape.append(sampled_metrics['MAPE'])
        bootstrap_mae.append(sampled_metrics['MAE'])
        bootstrap_rmse.append(sampled_metrics['RMSE'])
    metrics.update({
        'MAPE_CI_low': float(np.percentile(bootstrap_mape, 2.5)),
        'MAPE_CI_high': float(np.percentile(bootstrap_mape, 97.5)),
        'MAE_CI_low': float(np.percentile(bootstrap_mae, 2.5)),
        'MAE_CI_high': float(np.percentile(bootstrap_mae, 97.5)),
        'RMSE_CI_low': float(np.percentile(bootstrap_rmse, 2.5)),
        'RMSE_CI_high': float(np.percentile(bootstrap_rmse, 97.5)),
    })
    return metrics


def _write_rows(rows, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    pd.DataFrame(rows).to_csv(path, index=False)


def _checkpoint_normalization(stats):
    return {
        modality: {
            'mean': np.asarray(values['mean']).tolist(),
            'std': np.asarray(values['std']).tolist(),
        }
        for modality, values in stats.items()
    }


def _save_checkpoint(payload, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    if 'model_state_dict' in payload:
        payload = dict(payload)
        payload['model_state_dict'] = {
            name: value.detach().cpu() for name, value in payload['model_state_dict'].items()
        }
    torch.save(payload, path)


def _prediction_rows(
    sample_indices, vehicle_ids, reference_soh, prediction, seed,
    model_variant, test_condition, **extra,
):
    if vehicle_ids is None:
        vehicle_ids = [None] * len(sample_indices)
    return [
        {
            'sample_index': int(sample_index),
            'vehicle_id': vehicle_id,
            'reference_soh': float(reference),
            'predicted_soh': float(estimate),
            'seed': seed,
            'model_variant': model_variant,
            'test_condition': test_condition,
            **extra,
        }
        for sample_index, vehicle_id, reference, estimate in zip(
            sample_indices, vehicle_ids, reference_soh, prediction
        )
    ]


def _missing_summary(rows):
    frame = pd.DataFrame(rows)
    missing = frame[frame['condition'].str.startswith('missing_')]
    summary = missing.groupby(['seed', 'variant'])['MAPE'].mean().rename(
        'mean_single_stream_loss_MAPE'
    ).reset_index()
    complete = frame[frame['condition'] == 'complete'][
        ['seed', 'variant', 'MAPE']
    ].rename(columns={'MAPE': 'complete_input_MAPE'})
    summary = summary.merge(complete, on=['seed', 'variant'])
    original = summary[summary['variant'] == 'original'][
        ['seed', 'mean_single_stream_loss_MAPE', 'complete_input_MAPE']
    ].rename(columns={
        'mean_single_stream_loss_MAPE': 'original_mean_single_stream_loss_MAPE',
        'complete_input_MAPE': 'original_complete_input_MAPE',
    })
    summary = summary.merge(original, on='seed')
    original_mape = summary['original_mean_single_stream_loss_MAPE']
    relative_reduction = np.divide(
        100 * (
            original_mape - summary['mean_single_stream_loss_MAPE']
        ),
        original_mape,
        out=np.full(len(summary), np.nan),
        where=original_mape.to_numpy() != 0,
    )
    summary['single_stream_loss_MAPE_reduction_percent'] = (
        relative_reduction
    )
    summary['complete_input_MAPE_change_pp'] = (
        summary['complete_input_MAPE'] - summary['original_complete_input_MAPE']
    )
    summary['H1_pass'] = (
        (summary['single_stream_loss_MAPE_reduction_percent'] >= 10)
        & (summary['complete_input_MAPE_change_pp'] <= 0.20)
    )
    return summary


def _prediction_cache(predictions):
    frame = pd.DataFrame(predictions)
    variant_column = 'processing' if 'processing' in frame else 'model_variant'
    cache = {}
    for (seed, variant, condition), group in frame.groupby(
        ['seed', variant_column, 'test_condition']
    ):
        cache[(seed, variant, condition)] = {
            vehicle: (
                vehicle_rows['reference_soh'].to_numpy(),
                vehicle_rows['predicted_soh'].to_numpy(),
            )
            for vehicle, vehicle_rows in group.groupby('vehicle_id')
        }
    return cache


def _resampled_metrics(rows, sampled_vehicles):
    truth = np.concatenate([rows[vehicle][0] for vehicle in sampled_vehicles])
    prediction = np.concatenate([rows[vehicle][1] for vehicle in sampled_vehicles])
    return _basic_metrics(truth, prediction)


def _paired_h1_bootstrap_intervals(predictions, replicate_count=1000):
    """Bootstrap paired H1 differences using the same vehicle draws per comparison."""
    cache = _prediction_cache(predictions)
    seeds = sorted({key[0] for key in cache})
    variants = sorted({key[1] for key in cache} - {'original', 'training_mean'})
    vehicles = list(cache[(seeds[0], 'original', 'complete')])
    if not _warn_if_bootstrap_is_underpowered(vehicles):
        return {
            variant: {
                column: float('nan')
                for column in (
                    'paired_vehicle_bootstrap_MAPE_reduction_CI_low',
                    'paired_vehicle_bootstrap_MAPE_reduction_CI_high',
                    'paired_vehicle_bootstrap_complete_MAPE_change_CI_low',
                    'paired_vehicle_bootstrap_complete_MAPE_change_CI_high',
                )
            }
            for variant in variants
        }
    rng = np.random.default_rng(42)
    reductions = {variant: [] for variant in variants}
    complete_changes = {variant: [] for variant in variants}

    for _ in range(replicate_count):
        sampled_vehicles = rng.choice(vehicles, size=len(vehicles), replace=True)
        for variant in variants:
            seed_reductions, seed_changes = [], []
            for seed in seeds:
                original_complete = _resampled_metrics(
                    cache[(seed, 'original', 'complete')], sampled_vehicles
                )['MAPE']
                candidate_complete = _resampled_metrics(
                    cache[(seed, variant, 'complete')], sampled_vehicles
                )['MAPE']
                original_missing = np.mean([
                    _resampled_metrics(
                        cache[(seed, 'original', f'missing_{modality}')],
                        sampled_vehicles,
                    )['MAPE']
                    for modality in MODALITIES
                ])
                candidate_missing = np.mean([
                    _resampled_metrics(
                        cache[(seed, variant, f'missing_{modality}')],
                        sampled_vehicles,
                    )['MAPE']
                    for modality in MODALITIES
                ])
                seed_reductions.append(
                    100 * (original_missing - candidate_missing) / original_missing
                    if original_missing else float('nan')
                )
                seed_changes.append(candidate_complete - original_complete)
            reductions[variant].append(float(np.mean(seed_reductions)))
            complete_changes[variant].append(float(np.mean(seed_changes)))

    return {
        variant: {
            'paired_vehicle_bootstrap_MAPE_reduction_CI_low': float(
                np.nanpercentile(reductions[variant], 2.5)
            ),
            'paired_vehicle_bootstrap_MAPE_reduction_CI_high': float(
                np.nanpercentile(reductions[variant], 97.5)
            ),
            'paired_vehicle_bootstrap_complete_MAPE_change_CI_low': float(
                np.nanpercentile(complete_changes[variant], 2.5)
            ),
            'paired_vehicle_bootstrap_complete_MAPE_change_CI_high': float(
                np.nanpercentile(complete_changes[variant], 97.5)
            ),
        }
        for variant in variants
    }


def _aggregate_missing_summary(summary, predictions=None):
    """Aggregate paired H1 results across the seeds present in the run."""
    aggregate = summary.groupby('variant', as_index=False).agg(
        seed_count=('seed', 'nunique'),
        single_stream_loss_MAPE_mean=('mean_single_stream_loss_MAPE', 'mean'),
        single_stream_loss_MAPE_std=('mean_single_stream_loss_MAPE', 'std'),
        complete_input_MAPE_mean=('complete_input_MAPE', 'mean'),
        complete_input_MAPE_std=('complete_input_MAPE', 'std'),
        paired_MAPE_reduction_percent_mean=(
            'single_stream_loss_MAPE_reduction_percent', 'mean'
        ),
        paired_MAPE_reduction_percent_std=(
            'single_stream_loss_MAPE_reduction_percent', 'std'
        ),
        paired_complete_input_MAPE_change_pp_mean=(
            'complete_input_MAPE_change_pp', 'mean'
        ),
        paired_complete_input_MAPE_change_pp_std=(
            'complete_input_MAPE_change_pp', 'std'
        ),
        H1_pass_count=('H1_pass', 'sum'),
        H1_pass_rate=('H1_pass', 'mean'),
    )
    aggregate['H1_aggregate_pass'] = (
        (aggregate['paired_MAPE_reduction_percent_mean'] >= 10)
        & (aggregate['paired_complete_input_MAPE_change_pp_mean'] <= 0.20)
    )
    aggregate['H1_aggregate_pass'] = aggregate['H1_aggregate_pass'].astype(object)
    aggregate.loc[aggregate['variant'] == 'training_mean', 'H1_pass_count'] = np.nan
    aggregate.loc[aggregate['variant'] == 'training_mean', 'H1_pass_rate'] = np.nan
    aggregate.loc[aggregate['variant'] == 'training_mean', 'H1_aggregate_pass'] = None
    if predictions is not None:
        intervals = _paired_h1_bootstrap_intervals(predictions)
        for column in next(iter(intervals.values()), {}):
            aggregate[column] = aggregate['variant'].map({
                variant: values[column] for variant, values in intervals.items()
            })
    else:
        for column in (
            'paired_vehicle_bootstrap_MAPE_reduction_CI_low',
            'paired_vehicle_bootstrap_MAPE_reduction_CI_high',
            'paired_vehicle_bootstrap_complete_MAPE_change_CI_low',
            'paired_vehicle_bootstrap_complete_MAPE_change_CI_high',
        ):
            aggregate[column] = np.nan
    return aggregate


def _denoising_summary(rows):
    frame = pd.DataFrame(rows)
    wide = frame.pivot(
        index='seed', columns=['noise_level_training_std', 'processing'], values='RMSE'
    )
    result = []
    for seed in wide.index:
        native_baseline = wide.loc[seed, (0.0, 'none')]
        native_denoised = wide.loc[seed, (0.0, 'learned_denoiser')]
        native_change = native_denoised - native_baseline
        for level in NOISE_LEVELS:
            baseline = wide.loc[seed, (level, 'none')]
            denoised = wide.loc[seed, (level, 'learned_denoiser')]
            result.append({
                'seed': seed,
                'noise_level_training_std': level,
                'no_processing_RMSE': baseline,
                'denoised_RMSE': denoised,
                'denoising_RMSE_reduction_percent': (
                    100 * (baseline - denoised) / baseline if baseline else float('nan')
                ),
                'native_RMSE_change_pp': native_change,
                'H2_pass_at_0.03': (
                    100 * (baseline - denoised) / baseline >= 10
                    and native_change <= 0.20
                    if level == 0.03 else None
                ),
            })
    return pd.DataFrame(result)


def _paired_h2_bootstrap_intervals(predictions, replicate_count=1000):
    """Bootstrap paired H2 RMSE differences using identical vehicle draws."""
    cache = _prediction_cache(predictions)
    seeds = sorted({key[0] for key in cache})
    vehicles = list(cache[(seeds[0], 'none', 'noise_0.00')])
    if not _warn_if_bootstrap_is_underpowered(vehicles):
        return {
            level: {
                column: float('nan')
                for column in (
                    'paired_vehicle_bootstrap_RMSE_reduction_CI_low',
                    'paired_vehicle_bootstrap_RMSE_reduction_CI_high',
                    'paired_vehicle_bootstrap_native_RMSE_change_CI_low',
                    'paired_vehicle_bootstrap_native_RMSE_change_CI_high',
                )
            }
            for level in NOISE_LEVELS
        }
    rng = np.random.default_rng(43)
    results = {level: {'reductions': [], 'native_changes': []} for level in NOISE_LEVELS}

    for _ in range(replicate_count):
        sampled_vehicles = rng.choice(vehicles, size=len(vehicles), replace=True)
        per_level_reductions = {level: [] for level in NOISE_LEVELS}
        native_changes = []
        for seed in seeds:
            native_baseline = _resampled_metrics(
                cache[(seed, 'none', 'noise_0.00')], sampled_vehicles
            )['RMSE']
            native_denoised = _resampled_metrics(
                cache[(seed, 'learned_denoiser', 'noise_0.00')], sampled_vehicles
            )['RMSE']
            native_changes.append(native_denoised - native_baseline)
            for level in NOISE_LEVELS:
                baseline = _resampled_metrics(
                    cache[(seed, 'none', f'noise_{level:.2f}')], sampled_vehicles
                )['RMSE']
                denoised = _resampled_metrics(
                    cache[(seed, 'learned_denoiser', f'noise_{level:.2f}')],
                    sampled_vehicles,
                )['RMSE']
                per_level_reductions[level].append(
                    100 * (baseline - denoised) / baseline
                    if baseline else float('nan')
                )
        for level in NOISE_LEVELS:
            results[level]['reductions'].append(
                float(np.nanmean(per_level_reductions[level]))
            )
            results[level]['native_changes'].append(float(np.mean(native_changes)))

    return {
        level: {
            'paired_vehicle_bootstrap_RMSE_reduction_CI_low': float(
                np.nanpercentile(values['reductions'], 2.5)
            ),
            'paired_vehicle_bootstrap_RMSE_reduction_CI_high': float(
                np.nanpercentile(values['reductions'], 97.5)
            ),
            'paired_vehicle_bootstrap_native_RMSE_change_CI_low': float(
                np.nanpercentile(values['native_changes'], 2.5)
            ),
            'paired_vehicle_bootstrap_native_RMSE_change_CI_high': float(
                np.nanpercentile(values['native_changes'], 97.5)
            ),
        }
        for level, values in results.items()
    }


def _aggregate_denoising_summary(summary, predictions=None):
    """Aggregate paired H2 metrics across seeds at each noise level."""
    result = summary.groupby(
        'noise_level_training_std', as_index=False
    ).agg(
        seed_count=('seed', 'nunique'),
        no_processing_RMSE_mean=('no_processing_RMSE', 'mean'),
        no_processing_RMSE_std=('no_processing_RMSE', 'std'),
        denoised_RMSE_mean=('denoised_RMSE', 'mean'),
        denoised_RMSE_std=('denoised_RMSE', 'std'),
        paired_RMSE_reduction_percent_mean=(
            'denoising_RMSE_reduction_percent', 'mean'
        ),
        paired_RMSE_reduction_percent_std=(
            'denoising_RMSE_reduction_percent', 'std'
        ),
        native_RMSE_change_pp_mean=('native_RMSE_change_pp', 'mean'),
        native_RMSE_change_pp_std=('native_RMSE_change_pp', 'std'),
    )
    result['H2_pass_count'] = None
    result['H2_pass_rate'] = None
    result['H2_aggregate_pass'] = None
    target_rows = result['noise_level_training_std'] == 0.03
    target_seed_results = summary[
        summary['noise_level_training_std'] == 0.03
    ]['H2_pass_at_0.03'].astype(bool)
    result.loc[target_rows, 'H2_pass_count'] = int(target_seed_results.sum())
    result.loc[target_rows, 'H2_pass_rate'] = float(target_seed_results.mean())
    result.loc[target_rows, 'H2_aggregate_pass'] = (
        (result.loc[target_rows, 'paired_RMSE_reduction_percent_mean'] >= 10)
        & (result.loc[target_rows, 'native_RMSE_change_pp_mean'] <= 0.20)
    )
    if predictions is not None:
        intervals = _paired_h2_bootstrap_intervals(predictions)
        for column in next(iter(intervals.values()), {}):
            result[column] = result['noise_level_training_std'].map({
                level: values[column] for level, values in intervals.items()
            })
    else:
        for column in (
            'paired_vehicle_bootstrap_RMSE_reduction_CI_low',
            'paired_vehicle_bootstrap_RMSE_reduction_CI_high',
            'paired_vehicle_bootstrap_native_RMSE_change_CI_low',
            'paired_vehicle_bootstrap_native_RMSE_change_CI_high',
        ):
            result[column] = np.nan
    return result


def _dataset_summary(data, split_seed, data_path, split_mode='vehicle'):
    """Describe data provenance, partition counts, and SOH ranges."""
    partitions = _split_extension_data(data, split_mode, split_seed)
    summary = {
        'dataset_path': os.path.abspath(data_path) if data_path else None,
        'split_mode': split_mode,
        'provenance': {},
        'partitions': {},
    }
    for key in (
        'soh_label_method', 'dataset_provenance', 'source', 'observation_origin'
    ):
        if key in data:
            value = np.asarray(data[key])
            summary['provenance'][key] = (
                value.item() if value.ndim == 0 else value.tolist()
            )
    summary['observation_origin'] = summary['provenance'].get(
        'observation_origin',
        'not specified in dataset metadata',
    )

    vehicle_ids = np.asarray(data['vehicle_id']) if 'vehicle_id' in data else None
    soh = np.asarray(data['soh'], dtype=float)
    for name, indices in zip(('train', 'validation', 'test'), partitions):
        partition_soh = soh[indices]
        summary['partitions'][name] = {
            'sample_count': int(len(indices)),
            'soh_fraction': {
                'min': float(np.min(partition_soh)),
                'q25': float(np.percentile(partition_soh, 25)),
                'median': float(np.median(partition_soh)),
                'mean': float(np.mean(partition_soh)),
                'q75': float(np.percentile(partition_soh, 75)),
                'max': float(np.max(partition_soh)),
                'std': float(np.std(partition_soh)),
            },
        }
        if vehicle_ids is not None:
            counts = pd.Series(vehicle_ids[indices]).value_counts().sort_index()
            summary['partitions'][name].update({
                'vehicle_count': int(counts.size),
                'samples_per_vehicle': {
                    str(vehicle): int(count) for vehicle, count in counts.items()
                },
                'samples_per_vehicle_min': int(counts.min()),
                'samples_per_vehicle_median': float(counts.median()),
                'samples_per_vehicle_max': int(counts.max()),
            })
    return summary


def run_missing_stream(data, output_dir, seeds, epochs, batch_size, split_seed=0,
                       split_mode='vehicle'):
    """Compare SOH prediction when an input modality is unavailable."""
    _validate_extension_data(data, split_mode)

    train, val, test = _split_extension_data(data, split_mode, split_seed)
    if len(train) < 2:
        raise ValueError("the training partition needs at least two samples for BatchNorm")
    test_vehicles = data['vehicle_id'][test] if 'vehicle_id' in data else None
    train_inputs = tuple(data[key][train] for key in MODALITIES)
    val_inputs = tuple(data[key][val] for key in MODALITIES)
    test_inputs = tuple(data[key][test] for key in MODALITIES)

    # 2. Normalize every split using statistics computed from training inputs only.
    normalization = _fit_input_normalizer(train_inputs)
    normalized = _apply_input_normalizer(
        (train_inputs, val_inputs, test_inputs), normalization
    )
    train_x, val_x, test_x = normalized

    # 3. Compare the baseline with indicator-aware models, including modality dropout.
    variants = (
        ('original', False, False),
        ('indicators_only', True, False),
        ('indicators_modality_dropout', True, True),
    )
    test_conditions = [('complete', test_x, None)]
    for modality in MODALITIES:
        corrupted_inputs, availability = apply_missing_stream(test_x, modality)
        test_conditions.append(
            (f'missing_{modality}', corrupted_inputs, availability)
        )

    rows, predictions = [], []
    for seed in seeds:
        for variant, use_indicators, use_modality_dropout in variants:
            train_availability = np.ones(
                (len(train), NUM_MODALITIES), dtype=np.float32
            )

            # 4. Train on complete inputs and select the checkpoint using validation loss.
            model, target_mean, target_std, device, best_val_loss = _fit_soh_model(
                train_x, data['soh'][train], val_x, data['soh'][val], seed,
                epochs, batch_size, use_indicators, use_modality_dropout,
                train_availability,
            )
            checkpoint_path = os.path.join(
                output_dir, 'checkpoints', 'missing_stream',
                f'seed_{seed}_{variant}.pt',
            )
            _save_checkpoint({
                'checkpoint_type': 'soh_model',
                'model_state_dict': model.state_dict(),
                'seed': seed,
                'split_seed': split_seed,
                'split_mode': split_mode,
                'model_variant': variant,
                'use_indicators': use_indicators,
                'best_validation_loss': float(best_val_loss),
                'target_mean': target_mean,
                'target_std': target_std,
                'input_normalization': _checkpoint_normalization(normalization),
                'test_sample_indices': test.tolist(),
            }, checkpoint_path)

            # 5. Evaluate complete inputs and each case with one modality removed.
            for condition, inputs, test_availability in test_conditions:
                availability = test_availability
                if use_indicators and availability is None:
                    availability = np.ones(
                        (len(test), NUM_MODALITIES), dtype=np.float32
                    )
                prediction = _predict(
                    model, inputs, availability, target_mean, target_std, device
                )
                predictions.extend(_prediction_rows(
                    test, test_vehicles, data['soh'][test], prediction,
                    seed, variant, condition,
                ))
                rows.append({
                    'seed': seed,
                    'variant': variant,
                    'condition': condition,
                    'sample_count': len(test),
                    'vehicle_count': len(np.unique(test_vehicles)) if test_vehicles is not None else None,
                    **_metrics(
                        data['soh'][test], prediction, test_vehicles, seed
                    ),
                })
            print(f"Missing-stream: seed={seed}, variant={variant} complete")

        # 6. Record a training-mean baseline for the same test conditions.
        for condition, _, _ in test_conditions:
            prediction = np.full(len(test), np.mean(data['soh'][train]))
            predictions.extend(_prediction_rows(
                test, test_vehicles, data['soh'][test], prediction,
                seed, 'training_mean', condition,
            ))
            rows.append({
                'seed': seed,
                'variant': 'training_mean',
                'condition': condition,
                'sample_count': len(test),
                'vehicle_count': len(np.unique(test_vehicles)) if test_vehicles is not None else None,
                **_metrics(data['soh'][test], prediction, test_vehicles, seed),
            })

    # 7. Save per-run results and the H1 summary, then return rows and split indices.
    _write_rows(rows, os.path.join(output_dir, 'missing_stream_runs.csv'))
    pd.DataFrame(predictions).to_csv(
        os.path.join(output_dir, 'missing_stream_predictions.csv'), index=False
    )
    summary = _missing_summary(rows)
    summary.to_csv(os.path.join(output_dir, 'missing_stream_summary.csv'), index=False)
    _aggregate_missing_summary(summary, predictions if test_vehicles is not None else None).to_csv(
        os.path.join(output_dir, 'missing_stream_aggregate.csv'), index=False
    )
    return rows, {'train': train, 'validation': val, 'test': test}


def _noisy_maps(maps, sigma, rng):
    return np.asarray(maps, dtype=np.float32) + rng.normal(
        0.0, sigma, np.asarray(maps).shape
    ).astype(np.float32)


def _fit_denoiser(train_maps, val_maps, sigma, seed, epochs, batch_size, device):
    _set_seed(seed)
    model = ResidualDenoiser().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    criterion = nn.MSELoss()
    train_clean = torch.as_tensor(train_maps, dtype=torch.float32)[:, None]
    val_clean = torch.as_tensor(val_maps, dtype=torch.float32)[:, None]

    # 1. Prepare fixed noisy validation maps at each noise level for checkpoint selection.
    rng = np.random.default_rng(seed)
    validation_inputs = []
    for level in NOISE_LEVELS:
        validation_inputs.append(torch.as_tensor(
            _noisy_maps(val_maps, level * sigma, rng),
            dtype=torch.float32,
        )[:, None])
    best_loss, best_state = float('inf'), None
    for _ in range(epochs):
        model.train()
        # 2. Train on clean maps corrupted with a randomly selected noise level.
        for indices in _training_batches(len(train_clean), batch_size):
            levels = torch.randint(0, len(NOISE_LEVELS), (len(indices),), device=device)
            scales = torch.as_tensor(NOISE_LEVELS, dtype=torch.float32, device=device)[levels]
            clean_batch = train_clean[indices].to(device)
            noise = torch.randn_like(clean_batch) * scales[:, None, None, None] * sigma
            corrupted = clean_batch + noise
            optimizer.zero_grad()
            loss = criterion(model(corrupted), clean_batch)
            loss.backward()
            optimizer.step()

        # 3. Validate across all noise levels and retain the best-performing weights.
        model.eval()
        with torch.no_grad():
            noise_level_losses = []
            for noisy in validation_inputs:
                level_loss_total = 0.0
                for start in range(0, len(val_clean), batch_size):
                    end = min(start + batch_size, len(val_clean))
                    noisy_batch = noisy[start:end].to(device)
                    clean_batch = val_clean[start:end].to(device)
                    level_loss_total += criterion(
                        model(noisy_batch), clean_batch
                    ).item() * (end - start)
                noise_level_losses.append(level_loss_total / len(val_clean))
            validation_loss = float(np.mean(noise_level_losses))
        if validation_loss < best_loss:
            best_loss = validation_loss
            best_state = {
                name: value.detach().clone()
                for name, value in model.state_dict().items()
            }
    if best_state is None:
        raise RuntimeError("Denoiser training did not produce a validation checkpoint")
    # 4. Restore the best validation checkpoint before returning the denoiser.
    model.load_state_dict(best_state)
    return model, best_loss


def _denoise(model, maps, device):
    model.eval()
    tensor = torch.as_tensor(maps, dtype=torch.float32)[:, None]
    output = []
    with torch.no_grad():
        for start in range(0, len(tensor), 64):
            output.append(model(tensor[start:start + 64].to(device))[:, 0].cpu())
    return torch.cat(output).numpy()


def run_denoising(data, output_dir, seeds, epochs, batch_size, split_seed=0,
                  split_mode='vehicle'):
    _validate_extension_data(data, split_mode)

    # 1. Split the data and normalize model inputs using training data only.
    train, val, test = _split_extension_data(data, split_mode, split_seed)
    if len(train) < 2:
        raise ValueError("the training partition needs at least two samples for BatchNorm")
    test_vehicles = data['vehicle_id'][test] if 'vehicle_id' in data else None
    train_inputs = tuple(data[key][train] for key in MODALITIES)
    val_inputs = tuple(data[key][val] for key in MODALITIES)
    test_inputs = tuple(data[key][test] for key in MODALITIES)
    normalization = _fit_input_normalizer(train_inputs)
    train_x, val_x, test_x = _apply_input_normalizer(
        (train_inputs, val_inputs, test_inputs), normalization
    )

    # 2. Set the test-noise scale from the training maps' standard deviation.
    sigma = float(np.std(train_inputs[0]))
    rows, predictions = [], []
    for seed in seeds:
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

        # 3. Train the SOH predictor and a denoiser using only train/validation vehicles.
        model, target_mean, target_std, device, soh_val_loss = _fit_soh_model(
            train_x, data['soh'][train], val_x, data['soh'][val],
            seed, epochs, batch_size,
        )
        soh_checkpoint_path = os.path.join(
            output_dir, 'checkpoints', 'denoising', f'seed_{seed}_soh.pt'
        )
        _save_checkpoint({
            'checkpoint_type': 'soh_model',
            'model_state_dict': model.state_dict(),
            'seed': seed,
            'split_seed': split_seed,
            'split_mode': split_mode,
            'model_variant': 'denoising_soh_predictor',
            'use_indicators': False,
            'best_validation_loss': float(soh_val_loss),
            'target_mean': target_mean,
            'target_std': target_std,
            'input_normalization': _checkpoint_normalization(normalization),
            'test_sample_indices': test.tolist(),
        }, soh_checkpoint_path)

        denoiser, denoiser_val_loss = _fit_denoiser(
            train_inputs[0], val_inputs[0], sigma, seed, epochs, batch_size, device
        )
        denoiser_checkpoint_path = os.path.join(
            output_dir, 'checkpoints', 'denoising', f'seed_{seed}_denoiser.pt'
        )
        _save_checkpoint({
            'checkpoint_type': 'residual_map_denoiser',
            'model_state_dict': denoiser.state_dict(),
            'seed': seed,
            'split_seed': split_seed,
            'split_mode': split_mode,
            'best_validation_loss': float(denoiser_val_loss),
            'noise_sigma': sigma,
            'test_noise_seed': seed + 100_000,
            'input_normalization': _checkpoint_normalization(normalization),
            'test_sample_indices': test.tolist(),
        }, denoiser_checkpoint_path)
        rng = np.random.default_rng(seed + 100_000)
        test_maps = test_inputs[0]
        for level in NOISE_LEVELS:
            # 4. Corrupt test maps, then compare raw, learned-denoised, and smoothed inputs.
            noisy = _noisy_maps(test_maps, level * sigma, rng)
            processed_maps = [('none', noisy)]
            start = time.perf_counter()
            processed_maps.append(('learned_denoiser', _denoise(denoiser, noisy, device)))
            cnn_seconds = time.perf_counter() - start
            start = time.perf_counter()
            processed_maps.append(('moving_average', smooth_voltage_maps(noisy)))
            smoothing_seconds = time.perf_counter() - start
            for processing, maps in processed_maps:
                # 5. Normalize each processed test set, predict SOH, and record its metrics.
                processed_inputs = normalize_inputs(
                    train_inputs,
                    ((maps, test_inputs[1], test_inputs[2]),),
                )[0]
                prediction = _predict(
                    model, processed_inputs, None, target_mean, target_std, device
                )
                predictions.extend(_prediction_rows(
                    test, test_vehicles, data['soh'][test], prediction,
                    seed, 'denoising_soh_predictor', f'noise_{level:.2f}',
                    noise_level_training_std=level, processing=processing,
                ))
                rows.append({
                    'seed': seed,
                    'noise_level_training_std': level,
                    'processing': processing,
                    'sample_count': len(test),
                    'vehicle_count': len(np.unique(test_vehicles)) if test_vehicles is not None else None,
                    'processing_seconds': (
                        cnn_seconds if processing == 'learned_denoiser'
                        else smoothing_seconds if processing == 'moving_average'
                        else 0.0
                    ),
                    **_metrics(
                        data['soh'][test], prediction, test_vehicles, seed
                    ),
                })
            print(f"Denoising: seed={seed}, noise={level:.2f} training std")

    # 6. Save individual runs and the summary comparing denoising with no processing.
    _write_rows(rows, os.path.join(output_dir, 'denoising_runs.csv'))
    pd.DataFrame(predictions).to_csv(
        os.path.join(output_dir, 'denoising_predictions.csv'), index=False
    )
    summary = _denoising_summary(rows)
    summary.to_csv(os.path.join(output_dir, 'denoising_summary.csv'), index=False)
    _aggregate_denoising_summary(summary, predictions if test_vehicles is not None else None).to_csv(
        os.path.join(output_dir, 'denoising_aggregate.csv'), index=False
    )
    return rows, {'train': train, 'validation': val, 'test': test}


EXTENSION_DEFAULTS = {
    'seeds': [0, 1, 2, 3, 4],
    'batch_size': 64,
    'split_seed': 0,
    'split_mode': 'vehicle',
}
EXPERIMENTS = ('missing-stream', 'denoising', 'all')


def add_extension_arguments(parser, suppress_defaults=False):
    defaults = {
        key: argparse.SUPPRESS if suppress_defaults else value
        for key, value in EXTENSION_DEFAULTS.items()
    }
    parser.add_argument('--seeds', type=int, nargs='+', default=defaults['seeds'])
    parser.add_argument('--batch-size', type=int, default=defaults['batch_size'])
    parser.add_argument('--split-seed', type=int, default=defaults['split_seed'])
    parser.add_argument(
        '--split-mode', choices=('vehicle', 'sample'), default=defaults['split_mode'],
        help="Split by vehicle (default) or by sample, as in the baseline.",
    )


def run_from_args(args, parser):
    """Run extensions using the shared CLI configuration."""
    if args.epochs < 1 or args.batch_size < 2:
        parser.error('--epochs must be positive and --batch-size must be at least 2')
    if not args.seeds:
        parser.error('at least one seed is required')
    if len(set(args.seeds)) != len(args.seeds):
        parser.error('--seeds must not contain duplicates')
    data = load_hi_dataset(args.data)
    if args.split_mode == 'vehicle' and 'vehicle_id' not in data:
        parser.error('prepared data must include vehicle_id for held-out-vehicle evaluation')
    os.makedirs(args.out, exist_ok=True)
    _validate_extension_data(data, args.split_mode)
    if args.split_mode == 'sample':
        print("Warning: sample-level splits do not test generalization to unseen vehicles.")
    if 'vehicle_id' not in data:
        print("Vehicle-level metrics and vehicle-bootstrap intervals are unavailable without vehicle IDs.")
    dataset_summary = _dataset_summary(data, args.split_seed, args.data, args.split_mode)
    with open(
        os.path.join(args.out, 'extension_dataset_summary.json'),
        'w',
        encoding='utf-8',
    ) as file:
        json.dump(dataset_summary, file, indent=2)
    print("Dataset summary before training:")
    print(json.dumps(dataset_summary, indent=2))
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    started = time.perf_counter()
    results = {}
    if args.experiment in ('missing-stream', 'all'):
        _, results['missing_stream'] = run_missing_stream(
            data, args.out, args.seeds, args.epochs, args.batch_size, args.split_seed,
            args.split_mode,
        )
    if args.experiment in ('denoising', 'all'):
        _, results['denoising'] = run_denoising(
            data, args.out, args.seeds, args.epochs, args.batch_size, args.split_seed,
            args.split_mode,
        )
    metadata = {
        'experiment': args.experiment,
        'seeds': args.seeds,
        'epochs': args.epochs,
        'batch_size': args.batch_size,
        'split_seed': args.split_seed,
        'split_mode': args.split_mode,
        'partition_vehicle_ids': {
            name: sorted(np.unique(data['vehicle_id'][indices]).tolist())
            for result in results.values()
            for name, indices in result.items()
        } if 'vehicle_id' in data else None,
        'device': 'cuda' if torch.cuda.is_available() else 'cpu',
        'python': platform.python_version(),
        'numpy': np.__version__,
        'pandas': pd.__version__,
        'torch': torch.__version__,
        'runtime_seconds': time.perf_counter() - started,
        'cuda_available': torch.cuda.is_available(),
        'cuda_peak_memory_allocated_bytes': (
            torch.cuda.max_memory_allocated() if torch.cuda.is_available() else None
        ),
        'cuda_peak_memory_reserved_bytes': (
            torch.cuda.max_memory_reserved() if torch.cuda.is_available() else None
        ),
        'dataset_summary_file': 'extension_dataset_summary.json',
    }
    if torch.cuda.is_available():
        metadata['cuda_device'] = torch.cuda.get_device_name()
        metadata['peak_cuda_memory_bytes'] = torch.cuda.max_memory_allocated()
    with open(os.path.join(args.out, 'extension_metadata.json'), 'w', encoding='utf-8') as file:
        json.dump(metadata, file, indent=2)
    print(f"Extension outputs saved to {args.out}")


def main(argv=None):
    parser = argparse.ArgumentParser(description="Run robustness extensions.")
    parser.add_argument('--data', required=True, help="Prepared NPZ dataset.")
    parser.add_argument('--experiment', choices=EXPERIMENTS, default='all')
    parser.add_argument('--out', default='extension_results')
    parser.add_argument('--epochs', type=int, default=100)
    add_extension_arguments(parser)
    run_from_args(parser.parse_args(argv), parser)


if __name__ == '__main__':
    main()
