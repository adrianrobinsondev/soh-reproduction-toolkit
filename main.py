"""Train the existing SOH models and Liu baseline on prepared data."""
import argparse
import os

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

from evaluator import SOHValidator
from liu_data import load_hi_dataset, split_by_vehicle
from models import SOHModelZoo

MODELS = ['SVR', 'RFR', 'GPR', 'multi-modal', 'liu-multi-modal']


def _liu_inputs(data, indices):
    return data['hi_map'][indices], data['hi_seq'][indices], data['hi_points'][indices]


def _fit_predict(name, data, train, validation, test, epochs, seed):
    """Fit one model and return predictions for the held-out vehicles."""
    if name == 'liu-multi-modal':
        model = SOHModelZoo(name, epochs=epochs, seed=seed)
        model.train(
            _liu_inputs(data, train), data['soh'][train],
            _liu_inputs(data, validation), data['soh'][validation],
        )
        return model.predict(_liu_inputs(data, test)), model

    point_scaler = StandardScaler().fit(data['hi_points'][train])
    train_points = point_scaler.transform(data['hi_points'][train])
    test_points = point_scaler.transform(data['hi_points'][test])
    model = SOHModelZoo(name)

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
    """Evaluate all models using the same vehicle-wise splits."""
    data = load_hi_dataset(data_path)
    models = models or MODELS
    print(f"Loaded {len(data['soh'])} samples from {len(np.unique(data['vehicle_id']))} vehicles")
    os.makedirs(out, exist_ok=True)
    rows = []

    for repeat in range(repeats):
        train, validation, test = split_by_vehicle(data['vehicle_id'], seed=repeat)
        print(
            f"Repeat {repeat + 1}/{repeats}: "
            f"{len(train)} train / {len(validation)} val / {len(test)} test"
        )
        for name in models:
            y_pred, model = _fit_predict(name, data, train, validation, test, epochs, repeat)
            y_test = data['soh'][test]
            metrics = SOHValidator.calculate_metrics(y_test, y_pred)
            rows.append({'repeat': repeat + 1, 'model': name, **metrics})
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
    parser = argparse.ArgumentParser(description="Train and evaluate SOH models.")
    parser.add_argument('--data', type=str, required=True, help="Path to the prepared data.")
    parser.add_argument('--models', type=str, nargs='+', default=MODELS, help="List of models to evaluate.")
    parser.add_argument('--repeats', type=int, default=10, help="Number of repeats for evaluation.")
    parser.add_argument('--epochs', type=int, default=100, help="Number of training epochs.")
    parser.add_argument('--out', type=str, default='images', help="Output directory for results and plots.")
    args = parser.parse_args(argv)
    run_pipeline(args.data, models=args.models, repeats=args.repeats, epochs=args.epochs, out=args.out)

if __name__ == "__main__":
    main()
