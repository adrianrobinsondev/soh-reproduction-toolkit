"""Prepare data, evaluate baseline models, or run robustness experiments."""
import argparse
import os
import datetime

import numpy as np
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

import extensions
from data_engine import build_prepared_dataset
from evaluator import SOHValidator
from liu_data import load_hi_dataset, split_by_sample, validate
from models import SOHModelZoo

MODELS = ['SVR', 'RFR', 'GPR', 'multi-modal', 'liu-multi-modal']


def _liu_inputs(data, indices):
    return data['hi_map'][indices], data['hi_seq'][indices], data['hi_points'][indices]


def _fit_predict(name, data, train, test, epochs, seed):
    """Fit one model and return predictions for held-out samples."""
    if name == 'liu-multi-modal':
        model = SOHModelZoo(name, epochs=epochs, seed=seed)
        model.train(_liu_inputs(data, train), data['soh'][train])
        return model.predict(_liu_inputs(data, test)), model

    point_scaler = StandardScaler().fit(data['hi_points'][train])
    train_points = point_scaler.transform(data['hi_points'][train])
    test_points = point_scaler.transform(data['hi_points'][test])
    model = SOHModelZoo(name, seed=seed)

    if name == 'multi-modal':
        def sequence_features(indices):
            return data['hi_seq'][indices].transpose(0, 2, 1)

        train_sequences = sequence_features(train)
        test_sequences = sequence_features(test)
        sequence_scaler = StandardScaler().fit(train_sequences.reshape(-1, train_sequences.shape[-1]))
        train_sequences = sequence_scaler.transform(
            train_sequences.reshape(-1, train_sequences.shape[-1])
        ).reshape(train_sequences.shape)
        test_sequences = sequence_scaler.transform(
            test_sequences.reshape(-1, test_sequences.shape[-1])
        ).reshape(test_sequences.shape)
        model.train((train_points, train_sequences), data['soh'][train])
        return model.predict((test_points, test_sequences)), model

    model.train(train_points, data['soh'][train])
    return model.predict(test_points), model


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
                f"  {name:12s} MAPE={metrics['MAPE']:.2f}%  "
                f"RMSE={metrics['RMSE']:.2f}  max={metrics['MaxError']:.2f}"
            )
            if repeat == 0:
                _save_plots(name, y_test, y_pred, model, out)

    runs = pd.DataFrame(rows)
    runs.to_csv(os.path.join(out, 'model_runs.csv'), index=False)
    print("\nTest results (mean/std over repeats):")
    print(runs.groupby('model')[['MAPE', 'RMSE', 'MaxError']].agg(['mean', 'std']).round(3).to_string())
    print(f"Saved results and charts to {out}/")


def main(argv=None):
    parser = argparse.ArgumentParser(description="Prepare data or evaluate SOH models.")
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
    parser.add_argument('--models', type=str, nargs='+', help="Baseline models to evaluate.")
    parser.add_argument('--repeats', type=int, help="Number of baseline evaluation repeats (default: 10).")
    parser.add_argument('--epochs', type=int, default=100, help="Number of training epochs.")
    parser.add_argument('--out', type=str, help="Output directory (default: images or extension_results).")
    parser.add_argument(
        '--experiment', choices=extensions.EXPERIMENTS,
        help="Run robustness experiments instead of the baseline.",
    )
    extensions.add_extension_arguments(parser, suppress_defaults=True)
    args = parser.parse_args(argv)
    if args.experiment:
        if args.raw_csv:
            parser.error('--experiment requires --data; prepare raw CSV data first')
        if args.models is not None or args.repeats is not None:
            parser.error('--models and --repeats apply only to baseline runs')
        for key, value in extensions.EXTENSION_DEFAULTS.items():
            if not hasattr(args, key):
                setattr(args, key, value)

        # Create unique folder for experiments
        timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        exp_name = args.out if args.out is not None else 'extension_results'
        args.out = os.path.join('outputs', 'experiments', f"exp_{timestamp}_{exp_name}")

        extensions.run_from_args(args, parser)
        return
    if any(hasattr(args, key) for key in extensions.EXTENSION_DEFAULTS):
        parser.error('--seeds, --batch-size, --split-seed and --split-mode require --experiment')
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
    # For baseline runs, create a unique timestamped directory in outputs/baseline
    baseline_out = args.out if args.out is not None else 'images'
    timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    final_out = os.path.join('outputs', 'baseline', f"run_{timestamp}_{baseline_out.replace('/', '_')}")

    run_pipeline(
        args.data, models=args.models, repeats=10 if args.repeats is None else args.repeats,
        epochs=args.epochs, out=final_out,
    )

if __name__ == "__main__":
    main()
