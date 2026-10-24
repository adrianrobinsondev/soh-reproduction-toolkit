# https://doi.org/10.1038/s41467-025-56485-7
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

class SOHValidator:
    @staticmethod
    def calculate_metrics(y_true, y_pred):
        """Return MAPE (%) and RMSE/max error in SOH percentage points for fractional SOH values."""
        y_true, y_pred = np.asarray(y_true, dtype=float).flatten(), np.asarray(y_pred, dtype=float).flatten()
        nonzero = y_true != 0
        mape = np.mean(np.abs(y_true[nonzero] - y_pred[nonzero]) / np.abs(y_true[nonzero])) * 100 if np.any(nonzero) else 0
        return {'MAPE': float(mape),
                'RMSE': float(np.sqrt(np.mean((100 * (y_true - y_pred)) ** 2))),
                'MaxError': float(np.max(np.abs(y_true - y_pred)) * 100)}

    @staticmethod
    def plot_learning_curves(history, best_epoch=None, path="images/learning_curves.png"):
        """Training vs per-epoch validation loss (standardized-target MSE) and learning rate."""
        if not history:
            return
        h = pd.DataFrame(history)
        if 'epoch' not in h.columns:
            h['epoch'] = np.arange(len(h))
        fig, (ax, ax_lr) = plt.subplots(1, 2, figsize=(9, 3.5), dpi=150)
        ax.plot(h['epoch'], h['train_loss'], label='train'); ax.plot(h['epoch'], h['val_loss'], label='validation')
        if best_epoch: ax.axvline(best_epoch, color='gray', ls='--', label=f'best epoch ({best_epoch})')
        ax.legend()
        ax.set_xlabel('Epoch'); ax.set_ylabel('MSE (standardized SOH)'); ax.set_yscale('log'); ax.grid(True, alpha=0.3)

        if 'lr' in h.columns:
            ax_lr.plot(h['epoch'], h['lr'])
        else:
            ax_lr.text(0.5, 0.5, 'No LR data', ha='center', va='center')
        ax_lr.set_xlabel('Epoch'); ax_lr.set_ylabel('Learning rate'); ax_lr.set_title('Warm-up + exponential decay'); ax_lr.grid(True, alpha=0.3)
        plt.tight_layout(); plt.savefig(path); plt.close()

    @staticmethod
    def plot_prediction_scatter(y_true, y_pred, title="SOH Estimation", path=None):
        y_true, y_pred = np.asarray(y_true).flatten(), np.asarray(y_pred).flatten()
        plt.figure(figsize=(4, 4), dpi=150)
        plt.plot(y_true, y_true, 'k--')
        plt.plot(y_true, y_pred, 'o', markersize=3, color='#22BABB')
        plt.xlabel('SOH labels'); plt.ylabel('SOH estimations'); plt.title(title); plt.grid(True, alpha=0.3); plt.tight_layout()
        path = path or f"{title.replace(' ', '_').lower()}.png"
        plt.savefig(path); plt.close()

    @staticmethod
    def plot_error_violin(results_df, path="error_comparison_violin.png"):
        plt.figure(figsize=(8, 4), dpi=150)
        sns.violinplot(x='model', y='error', data=results_df, palette='Set2')
        plt.xlabel('Models'); plt.ylabel('Absolute Error'); plt.title('Model Performance Comparison'); plt.tight_layout()
        plt.savefig(path); plt.close()