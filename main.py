import argparse
import os
import numpy as np
import pandas as pd
import torch
from sklearn.preprocessing import StandardScaler

from data_engine import build_prepared_dataset
from evaluator import SOHValidator
from liu_data import load_hi_dataset, split_by_sample, validate
from models import SOHModelZoo

MODELS = [
    'SVR',
    'RFR',
    'GPR',
    'multi-modal',
    'multi-modal-points',
    'multi-modal-seq',
    'liu-multi-modal',
    'liu-multi-modal-map-seq',
    'liu-multi-modal-map-points',
    'liu-multi-modal-map-only'
]


def _liu_inputs(data, indices):
    return (
        data['hi_map'][indices],
        data['hi_seq'][indices],
        data['hi_points'][indices]
    )


def _fit_predict(name, data, train, test, epochs, seed):
    """Fit one model and return predictions for held-out samples."""

    # 1. Classical Models
    if name in ['SVR', 'RFR', 'GPR']:
        model = SOHModelZoo(name, seed=seed)
        scaler = StandardScaler().fit(data['hi_points'][train])
        train_pts = scaler.transform(data['hi_points'][train]).astype(np.float32)
        test_pts = scaler.transform(data['hi_points'][test]).astype(np.float32)
        model.train(train_pts, data['soh'][train])
        return model.predict(test_pts), model

    # 2. Setup for models using point features
    point_scaler = StandardScaler().fit(data['hi_points'][train])
    train_points = point_scaler.transform(data['hi_points'][train]).astype(np.float32)
    test_points = point_scaler.transform(data['hi_points'][test]).astype(np.float32)

    # 3. Deep Learning Models
    model = SOHModelZoo(name, epochs=epochs, seed=seed)

    # Pre-calculate sequence scaling for all models that use hi_seq
    # Reshape (N, C, L) -> (N, L, C) -> (N*L, C)
    N, C, L = data['hi_seq'].shape
    seq_full = data['hi_seq'].transpose(0, 2, 1).reshape(-1, C)
    seq_scaler = StandardScaler().fit(seq_full)
    seq_full_scaled = seq_scaler.transform(seq_full).reshape(N, L, C).transpose(0, 2, 1)

    # Liu-series (3-branch and ablations)
    if name == 'liu-multi-modal':
        train_seq = seq_full_scaled[train]
        test_seq = seq_full_scaled[test]
        model.train((data['hi_map'][train], train_seq, train_points), data['soh'][train])
        return model.predict((data['hi_map'][test], test_seq, test_points)), model

    elif name == 'liu-multi-modal-map-seq':
        train_seq = seq_full_scaled[train]
        test_seq = seq_full_scaled[test]
        model.train((data['hi_map'][train], train_seq), data['soh'][train])
        return model.predict((data['hi_map'][test], test_seq)), model

    elif name == 'liu-multi-modal-map-points':
        model.train((data['hi_map'][train], train_points), data['soh'][train])
        return model.predict((data['hi_map'][test], test_points)), model

    elif name == 'liu-multi-modal-map-only':
        model.train(data['hi_map'][train], data['soh'][train])
        return model.predict(data['hi_map'][test]), model

    # Multi-modal DL
    elif name == 'multi-modal':
        train_seq = seq_full_scaled[train]
        test_seq = seq_full_scaled[test]
        model.train((train_points, train_seq), data['soh'][train])
        return model.predict((test_points, test_seq)), model

    # Multi-modal-points
    elif name == 'multi-modal-points':
        model.train((train_points, None), data['soh'][train])
        return model.predict(test_points), model

    # Multi-modal-seq
    elif name == 'multi-modal-seq':
        train_seq = seq_full_scaled[train]
        test_seq = seq_full_scaled[test]
        model.train(train_seq, data['soh'][train])
        return model.predict(test_seq), model

    raise ValueError(f"Unknown model name: {name}")


def _save_plots(name, y_test, y_pred, model, out):
    SOHValidator.plot_prediction_scatter(
        y_test, y_pred, title=f"{name} estimation",
        path=os.path.join(out, f"{name.lower()}_estimation.png"),
    )
    if name == 'liu-multi-modal':
        SOHValidator.plot_learning_curves(
            model.history, model.best_epoch,
            os.path.join(out, 'learning_curves.png'),
        )
    elif name in ['multi-modal-points', 'multi-modal-seq', 'liu-multi-modal-map-seq', 'liu-multi-modal-map-points', 'liu-multi-modal-map-only']:
        SOHValidator.plot_prediction_scatter(
            y_test, y_pred, title=f"{name} estimation (Ablation)",
            path=os.path.join(out, f"{name.lower()}_estimation.png"),
        )


def run_pipeline(data_path, models=None, repeats=10, epochs=100, out='images'):
    """Evaluate all models using repeated random sample-level splits."""
    if repeats < 1:
        raise ValueError("repeats must be at least 1")
    if epochs < 1:
        raise ValueError("epochs must be at least 1")
    data = load_hi_dataset(data_path)
    models = models or MODELS
    label_method = (
        str(data['soh_label_method'].item())
        if 'soh_label_method' in data
        else 'provided_dataset'
    )
    print(f"SOH label method: {label_method}")
    if label_method == 'bms_soc_approximation':
        print("Warning: these labels are approximate and are not OCV-corrected paper labels.")
    vehicle_count = len(np.unique(data['vehicle_id'])) if 'vehicle_id' in data else None
    dataset_summary = f"Loaded {len(data['soh'])} samples"
    if vehicle_count is not None:
        dataset_summary += f" from {vehicle_count} vehicles"
    print(dataset_summary)
    os.makedirs(out, exist_ok=True)
    rows = []

    for repeat in range(repeats):
        train, test = split_by_sample(len(data['soh']), seed=repeat)
        print(
            f"Repeat {repeat + 1}/{repeats}: {len(train)} train / {len(test)} test"
        )
        for name in models:
            try:
                y_pred, model = _fit_predict(name, data, train, test, epochs, repeat)
                y_test = data['soh'][test]
                metrics = SOHValidator.calculate_metrics(y_test, y_pred)
                rows.append({
                    'repeat': repeat + 1,
                    'model': name,
                    'soh_label_method': label_method,
                    **metrics,
                })
                print(
                    f"  {name:25s} MAPE={metrics['MAPE']:.2f}%  "
                    f"RMSE={metrics['RMSE']:.2f}  max={metrics['MaxError']:.2f}"
                )
                if repeat == 0:
                    _save_plots(name, y_test, y_pred, model, out)
            except Exception as e:
                print(f"  Error evaluating {name}: {e}")

    runs = pd.DataFrame(rows)
    runs.to_csv(os.path.join(out, 'model_runs.csv'), index=False)
    print("\nTest results (mean/std over repeats):")
    if not runs.empty:
        print(runs.groupby('model')[['MAPE', 'RMSE', 'MaxError']].agg(['mean', 'std']).round(3).to_string())
    else:
        print("No results were collected.")
    print(f"Saved results and charts to {out}/")


def main(argv=None):
    parser = argparse.ArgumentParser(description="Train and evaluate SOH models.")
    input_group = parser.add_mutually_exclusive_group(required=True)
    input_group.add_argument('--data', type=str, help="Path to a prepared dataset.")
    input_group.add_argument(
        '--raw-csv',
        type=str,
        nargs='+',
        help="Raw CSV file(s) or folder(s) to convert to a prepared dataset.",
    )
    parser.add_argument(
        '--prepared-out',
        type=str,
        default='hi_dataset.npz',
        help="Output path when converting raw CSV data.",
    )
    parser.add_argument(
        '--rated-capacity-ah',
        type=float,
        default=155.0,
        help="Rated pack capacity used for approximate SOH labels (default: 155 Ah).",
    )
    parser.add_argument(
        '--vehicle-id',
        type=str,
        help="Optional vehicle identifier stored with prepared samples.",
    )
    parser.add_argument('--models', type=str, nargs='+', default=MODELS, help="List of models to evaluate.")
    parser.add_argument('--repeats', type=int, default=10, help="Number of repeats for evaluation.")
    parser.add_argument('--epochs', type=int, default=100, help="Number of training epochs.")
    parser.add_argument('--out', type=str, default='images', help="Output directory for results and plots.")
    args = parser.parse_args(argv)
    if args.raw_csv:
        prepared_data = build_prepared_dataset(
            args.raw_csv,
            rated_capacity_ah=args.rated_capacity_ah,
            vehicle_id=args.vehicle_id,
        )
        validate(prepared_data)
        np.savez_compressed(args.prepared_out, **prepared_data)
        print(
            f"Prepared {len(prepared_data['soh'])} charging samples at "
            f"{args.prepared_out} using approximate BMS-SOC labels."
        )
        print(
            "These labels are not OCV-corrected paper labels; use them for "
            "pipeline testing, not a claim of exact metric reproduction."
        )
        return
    run_pipeline(args.data, models=args.models, repeats=args.repeats, epochs=args.epochs, out=args.out)


if __name__ == "__main__":
    main()
