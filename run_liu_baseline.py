"""Train and test the Liu et al. baseline (and SVR/RFR/GPR) on a real, labelled dataset.

    python run_liu_baseline.py --data hi_dataset.npz

Each repeat: split by vehicle -> normalize with training data only -> train every model on the same
training set -> score on the held-out test set. The validation set only picks the neural network's best epoch.
See liu_data.py for the required .npz contents.
"""
import argparse
import os
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from evaluator import LIU_TABLE2, SOHValidator
from liu_data import load_hi_dataset, split_by_vehicle
from models import SOHModelZoo

MODELS = ['SVR', 'RFR', 'GPR', 'liu_baseline']

def inputs(data, idx):
    return data['hi_map'][idx], data['hi_seq'][idx], data['hi_points'][idx]

def fit_predict(name, data, train, val, test, args, seed):
    """Train one model and return its test-set predictions."""
    if name == 'liu_baseline':
        model = SOHModelZoo(name, epochs=args.epochs, seed=seed)
        model.train(inputs(data, train), data['soh'][train], inputs(data, val), data['soh'][val])
        return model.predict(inputs(data, test)), model
    scaler = StandardScaler().fit(data['hi_points'][train])
    model = SOHModelZoo(name)
    model.train(scaler.transform(data['hi_points'][train]), data['soh'][train])
    return model.predict(scaler.transform(data['hi_points'][test])), model

def save_first_repeat_plots(name, y_test, y_pred, model, out):
    SOHValidator.plot_prediction_scatter(y_test, y_pred, title=f"{name} estimation")
    plot = f"{name.lower()}_estimation.png"
    os.replace(plot, os.path.join(out, plot))
    if name == 'liu_baseline':
        SOHValidator.plot_learning_curves(model.trainer.history, model.trainer.best_epoch, os.path.join(out, 'learning_curves.png'))

def main(args):
    data = load_hi_dataset(args.data)
    print(f"Loaded {len(data['soh'])} samples from {len(np.unique(data['vehicle_id']))} vehicles")
    os.makedirs(args.out, exist_ok=True)
    rows = []
    for repeat in range(args.repeats):
        train, val, test = split_by_vehicle(data['vehicle_id'], seed=repeat)
        print(f"Repeat {repeat + 1}/{args.repeats}: {len(train)} train / {len(val)} val / {len(test)} test")
        for name in args.models:
            y_pred, model = fit_predict(name, data, train, val, test, args, seed=repeat)
            y_test = data['soh'][test]
            metrics = SOHValidator.calculate_liu_metrics(y_test, y_pred)
            rows.append({'repeat': repeat + 1, 'model': name, **metrics})
            print(f"  {name:12s} MAPE={metrics['MAPE']:.2f}%  RMSE={metrics['RMSE']:.2f}  max={metrics['MaxError']:.2f}")
            if repeat == 0:
                save_first_repeat_plots(name, y_test, y_pred, model, args.out)
    runs = pd.DataFrame(rows)
    runs.to_csv(os.path.join(args.out, 'liu_baseline_runs.csv'), index=False)
    print("\nOur test results (mean/std over repeats):")
    print(runs.groupby('model')[['MAPE', 'RMSE', 'MaxError']].agg(['mean', 'std']).round(3).to_string())
    print("Liu et al. Table 2 (MAPE / RMSE):", {m: (LIU_TABLE2[m][0], LIU_TABLE2[m][2]) for m in args.models})
    SOHValidator.plot_liu_comparison({m: runs[runs.model == m] for m in args.models}, os.path.join(args.out, 'liu_baseline_comparison.png'))
    print(f"Saved results and charts to {args.out}/")

if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--data', required=True, help='.npz with hi_map, hi_seq, hi_points, soh, vehicle_id')
    p.add_argument('--models', nargs='+', default=MODELS, choices=MODELS)
    p.add_argument('--repeats', type=int, default=10, help='the paper repeats each test 10 times')
    p.add_argument('--epochs', type=int, default=100)
    p.add_argument('--out', default='images')
    main(p.parse_args())
