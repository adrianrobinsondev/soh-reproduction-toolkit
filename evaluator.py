import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import mean_absolute_error, mean_squared_error

class SOHValidator:
    @staticmethod
    def calculate_metrics(y_true, y_pred):
        mae = mean_absolute_error(y_true, y_pred)
        rmse = np.sqrt(mean_squared_error(y_true, y_pred))
        
        # Calculate MAPE: mean of |(true-pred)/true| * 100
        # Ensure no division by zero
        mask = y_true != 0
        mape = np.mean(np.abs((y_true[mask] - y_pred[mask]) / y_true[mask])) * 100 if np.any(mask) else 0
        
        return {'MAE': mae, 'RMSE': rmse, 'MAPE': mape}

    @staticmethod
    def plot_prediction_scatter(y_true, y_pred, title="SOH Estimation"):
        plt.figure(figsize=(4, 4), dpi=150)
        plt.plot(y_true, y_true, 'k--')
        plt.plot(y_true, y_pred, 'o', markersize=3, color='#22BABB')
        plt.xlabel('SOH labels'); plt.ylabel('SOH estimations'); plt.title(title); plt.grid(True, alpha=0.3); plt.tight_layout()
        plt.savefig(f"{title.replace(' ', '_').lower()}.png"); plt.close()

    @staticmethod
    def plot_error_violin(results_df):
        plt.figure(figsize=(8, 4), dpi=150)
        sns.violinplot(x='model', y='error', data=results_df, palette='Set2')
        plt.xlabel('Models'); plt.ylabel('Absolute Error'); plt.title('Model Performance Comparison'); plt.tight_layout()
        plt.savefig("error_comparison_violin.png"); plt.close()
