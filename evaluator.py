import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import mean_absolute_error, mean_squared_error

# Table 2 of the paper: (MAPE mean, MAPE std, RMSE mean, RMSE std), all in % of SOH
LIU_TABLE2 = {
    'SVR': (3.34, 0.114, 3.74, 0.145),
    'RFR': (3.10, 0.264, 3.54, 0.193),
    'GPR': (3.11, 0.129, 3.47, 0.139),
    'liu_baseline': (2.83, 0.093, 3.26, 0.090),
}

class SOHValidator:
    @staticmethod
    def calculate_liu_metrics(y_true, y_pred):
        """MAPE (%), RMSE (SOH percentage points) and max error (SOH percentage points) for SOH given as fractions."""
        y_true, y_pred = np.asarray(y_true, dtype=float), np.asarray(y_pred, dtype=float)
        return {'MAPE': float(np.mean(np.abs(y_true - y_pred) / y_true) * 100),
                'RMSE': float(np.sqrt(np.mean((100 * (y_true - y_pred)) ** 2))),
                'MaxError': float(np.max(np.abs(y_true - y_pred)) * 100)}
    @staticmethod
    def plot_liu_comparison(results, path="images/liu_baseline_comparison.png"):
        """results: {model: DataFrame of per-run metrics with MAPE and RMSE columns}; drawn next to the paper's Table 2."""
        models = [m for m in LIU_TABLE2 if m in results]
        fig, axes = plt.subplots(1, 2, figsize=(9, 4), dpi=150)
        x, w = np.arange(len(models)), 0.38
        for ax, metric, (i_mean, i_std) in zip(axes, ('MAPE', 'RMSE'), ((0, 1), (2, 3))):
            ax.bar(x - w / 2, [LIU_TABLE2[m][i_mean] for m in models], w, yerr=[LIU_TABLE2[m][i_std] for m in models], label='Liu et al. (Table 2)', color='#9aa5b1', capsize=3)
            ax.bar(x + w / 2, [results[m][metric].mean() for m in models], w, yerr=[results[m][metric].std(ddof=0) for m in models], label='This reproduction', color='#22BABB', capsize=3)
            ax.set_xticks(x); ax.set_xticklabels(models); ax.set_ylabel(f'{metric} (%)'); ax.set_title(metric); ax.grid(True, axis='y', alpha=0.3)
        axes[0].legend(); plt.tight_layout(); plt.savefig(path); plt.close()
    @staticmethod
    def plot_learning_curves(history, best_epoch=None, path="images/learning_curves.png"):
        """Training vs fixed-validation loss (standardized-target MSE) and the learning-rate schedule."""
        h = pd.DataFrame(history)
        fig, (ax, ax_lr) = plt.subplots(1, 2, figsize=(9, 3.5), dpi=150)
        ax.plot(h['epoch'], h['train_loss'], label='train'); ax.plot(h['epoch'], h['val_loss'], label='validation')
        if best_epoch: ax.axvline(best_epoch, color='gray', ls='--', label=f'best epoch ({best_epoch})')
        ax.set_xlabel('Epoch'); ax.set_ylabel('MSE (standardized SOH)'); ax.set_yscale('log'); ax.grid(True, alpha=0.3); ax.legend()
        ax_lr.plot(h['epoch'], h['lr']); ax_lr.set_xlabel('Epoch'); ax_lr.set_ylabel('Learning rate'); ax_lr.set_title('Warm-up + exponential decay'); ax_lr.grid(True, alpha=0.3)
        plt.tight_layout(); plt.savefig(path); plt.close()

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
