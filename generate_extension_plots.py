import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os
from evaluator import SOHValidator

def generate_plots(exp_dir):
    output_dir = os.path.join(exp_dir, 'plots')
    os.makedirs(output_dir, exist_ok=True)

    # 1. Load Data
    try:
        pred_df = pd.read_csv(os.path.join(exp_dir, 'missing_stream_predictions.csv'))
        denoise_df = pd.read_csv(os.path.join(exp_dir, 'denoising_predictions.csv'))
        missing_sum = pd.read_csv(os.path.join(exp_dir, 'missing_stream_summary.csv'))
        denoise_sum = pd.read_csv(os.path.join(exp_dir, 'denoising_summary.csv'))
    except FileNotFoundError as e:
        print(f"Error: Could not find required CSVs in {exp_dir}. {e}")
        return

    validator = SOHValidator()

    # --- MODALITY ROBUSTNESS VISUALS ---
    print("Generating Modality Robustness plots...")

    # A. Prediction Scatters
    for modality in ['missing_hi_map', 'missing_hi_seq', 'missing_hi_points']:
        plt.figure(figsize=(6, 6), dpi=150)

        # Original Model (Missing)
        orig_data = pred_df[(pred_df['model_variant'] == 'original') & (pred_df['test_condition'] == modality)]
        if not orig_data.empty:
            plt.scatter(orig_data['reference_soh'], orig_data['predicted_soh'],
                        alpha=0.4, label=f'Original ({modality})', color='red', s=10)

        # Dropout Model (Missing)
        drop_data = pred_df[(pred_df['model_variant'] == 'indicators_modality_dropout') & (pred_df['test_condition'] == modality)]
        if not drop_data.empty:
            plt.scatter(drop_data['reference_soh'], drop_data['predicted_soh'],
                        alpha=0.4, label=f'Modality-Dropout ({modality})', color='green', s=10)

        plt.plot([0, 1], [0, 1], 'k--', alpha=0.7)
        plt.xlabel('Reference SOH'); plt.ylabel('Predicted SOH')
        plt.title(f'SOH Prediction: {modality}')
        plt.legend(); plt.grid(True, alpha=0.3)
        plt.savefig(os.path.join(output_dir, f'scatter_{modality}.png'))
        plt.close()

    # B. Error Violin Plot
    # We use a representative seed (seed 0) for the distribution
    seed0_data = pred_df[pred_df['seed'] == 0]
    violin_rows = []
    for variant in ['original', 'indicators_modality_dropout']:
        # Complete
        comp = seed0_data[(seed0_data['model_variant'] == variant) & (seed0_data['test_condition'] == 'complete')]
        for _, r in comp.iterrows():
            violin_rows.append({'model': f"{variant} (Complete)", 'error': abs(r['reference_soh'] - r['predicted_soh']) * 100})

        # Missing (Average of 3 modalities)
        for mod in ['missing_hi_map', 'missing_hi_seq', 'missing_hi_points']:
            miss = seed0_data[(seed0_data['model_variant'] == variant) & (seed0_data['test_condition'] == mod)]
            for _, r in miss.iterrows():
                violin_rows.append({'model': f"{variant} (Missing)", 'error': abs(r['reference_soh'] - r['predicted_soh']) * 100})

    violin_df = pd.DataFrame(violin_rows)
    validator.plot_error_violin(violin_df, path=os.path.join(output_dir, 'robustness_error_violin.png'))

    # --- DENOISING VISUALS ---
    print("Generating Denoising plots...")
    plt.figure(figsize=(6, 4), dpi=150)

    noise_levels = sorted(denoise_sum['noise_level_training_std'].unique())
    no_proc_rmse = [denoise_sum[denoise_sum['noise_level_training_std'] == nl]['no_processing_RMSE'].mean() for nl in noise_levels]
    denoised_rmse = [denoise_sum[denoise_sum['noise_level_training_std'] == nl]['denoised_RMSE'].mean() for nl in noise_levels]

    plt.plot(noise_levels, no_proc_rmse, 'o-', label='No Processing', color='gray')
    plt.plot(noise_levels, denoised_rmse, 'o-', label='Learned Denoiser', color='blue')
    plt.xlabel('Noise Level (sigma)'); plt.ylabel('Mean RMSE (SOH %)')
    plt.title('Impact of Denoising on SOH Estimation Accuracy')
    plt.legend(); plt.grid(True, alpha=0.3)
    plt.savefig(os.path.join(output_dir, 'denoising_rmse_curve.png'))
    plt.close()

    print(f"Visuals successfully saved to {output_dir}")

if __name__ == '__main__':
    exp_path = 'outputs/experiments/exp_20261119_190208_extension_results'
    generate_plots(exp_path)
