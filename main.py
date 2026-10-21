import numpy as np
import pandas as pd
import torch
from data_engine import EVDataProcessor, MockEVGenerator
from models import SOHModelZoo
from evaluator import SOHValidator

def run_reproduction_pipeline():
    print("🚀 Starting SOH Reproduction Pipeline...")
    mock_gen = MockEVGenerator()
    raw_df, y_true, mileage_map = mock_gen.generate_dataset(n_sessions=200)
    processor = EVDataProcessor()
    point_features_df, seq_features = processor.process_dataset(raw_df, mileage_map)
    X_point, X_seq = point_features_df.values, np.array(seq_features)
    def fix_seq_len(seqs, length=100):
        return np.array([s[:length] if len(s)>length else np.pad(s, ((0, length-len(s)), (0, 0)), mode='constant') for s in seqs])
    X_seq_fixed = fix_seq_len(X_seq)
    split = int(0.8 * len(y_true))
    X_p_train, X_p_test, X_s_train, X_s_test, y_train, y_test = X_point[:split], X_point[split:], X_seq_fixed[:split], X_seq_fixed[split:], y_true[:split], y_true[split:]
    model_types, all_errors = ['SVR', 'RFR', 'GPR', 'multi-modal'], []
    for m_type in model_types:
        print(f"Training {m_type} model...")
        zoo = SOHModelZoo(model_type=m_type)
        if m_type == 'multi-modal':
            zoo.train((X_p_train, X_s_train), y_train)
            y_pred = zoo.predict((X_p_test, X_s_test))
        else:
            zoo.train(X_p_train, y_train)
            y_pred = zoo.predict(X_p_test)
        metrics = SOHValidator.calculate_metrics(y_test, y_pred)
        print(f"  {m_type} -> MAE: {metrics['MAE']:.4f}, RMSE: {metrics['RMSE']:.4f}, MAPE: {metrics['MAPE']:.2f}%")
        for e in np.abs(y_test - y_pred): all_errors.append({'model': m_type, 'error': e})
        SOHValidator.plot_prediction_scatter(y_test, y_pred, title=f"{m_type} Estimation")
    SOHValidator.plot_error_violin(pd.DataFrame(all_errors))
    print("\n✅ Pipeline Complete. Results saved as PNG files.")

if __name__ == "__main__":
    run_reproduction_pipeline()
