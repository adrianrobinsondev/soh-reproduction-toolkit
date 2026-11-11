# Multi-modal SOH Estimation Framework

This repository provides an evaluation workflow inspired by the study **"Multi-modal framework for battery state of health evaluation using open-source electric vehicle data"** (Nature Communications, 2025). It does not yet reproduce the paper's OCV-corrected labels or full 300-vehicle evaluation.

## 📌 Overview

The goal of this framework is to estimate the State of Health (SOH) of electric vehicle batteries by fusing multiple modalities of data:
1. **Operational Modality**: Mileage, use intensity, and average speed.
2. **Electrical/Thermal Modality**: Voltage, current, and temperature profiles during charging.
3. **Capacity Modality**: Partial charging capacity and SOC dynamics.

## 🛠️ Installation

### Prerequisites
- Python 3.8+
- Git

### Setup
1. Clone the repository:
   ```bash
   git clone https://github.com/adrianrobinsondev/soh-reproduction-toolkit.git
   cd soh-reproduction-toolkit
   ```

2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

## 🚀 Usage

### Running the Models
Run all models on one prepared, labelled dataset:
```bash
python main.py --data hi_dataset.npz
```

### Data Preparation
To prepare an NPZ from the authors' extracted raw CSV files:
```bash
python main.py --raw-csv path/to/raw-data --vehicle-id sample-ev --prepared-out hi_dataset.npz
python main.py --data hi_dataset.npz --out images
```
The `raw-data` path may be a folder of CSVs, one CSV, or multiple CSV paths. CSVs supplied together must be chunks from the same vehicle; use a consistent `--vehicle-id`. RAR archives must be extracted first. The authors' public files are available in the [source-data repository](https://github.com/HoraceLiu1010/Multi-modal-SOH-estimation-framework). The full dataset can also be downloaded from the [State Key Laboratory of Intelligent Vehicle Safety Technology Scientific research website](https://ivstskl.changan.com.cn/?p=2697).

#### Batch Processing (for large datasets)
If the raw CSV directory is too large to process at once (which can cause memory exhaustion), use the `batch_process.py` utility. This tool processes the data in small, manageable chunks and aggregates them into a final dataset.

```bash
python batch_process.py path/to/raw-data --batch_size 5 --output hi_dataset.npz
```
*   `--batch_size`: The number of CSV files to process per iteration (e.g., 5 or 10).
*   `--output`: The name of the final combined `.npz` file.

The `.npz` must contain `hi_map`, `hi_seq`, `hi_points`, and `soh` (see `liu_data.py`); `vehicle_id` and `soh_label_method` are optional metadata. Invalid or incomplete files are rejected. Normalization is fitted on the training samples only. Per-run metrics, including label provenance in `model_runs.csv`, and prediction charts are saved to `images/`. The default run compares the five configured models.

**Important limitation:** these are approximate BMS-SOC labels, not the paper's OCV-corrected labels. The authors state that the OCV lookup table is unavailable and recommend a wider SOC range with BMS SOC as a substitute. The converter uses that fallback, but its outputs should not be presented as exact reproduction metrics. Prepared files and the results CSV include the SOH label method so this limitation remains visible. The public sample covers one EV, while the reported study used 300 EVs. The paper reports TensorFlow 2.10; this implementation uses PyTorch, and its fully connected widths are approximate.

### Robustness experiments

Run the missing-stream and denoising experiments instead of the baseline:

```bash
python main.py --data multi_vehicle_dataset.npz --experiment all --out extension_results
```

Without `--experiment`, `main.py` continues to run the baseline. The standalone `extensions.py` command remains available with the same options. Experiments default to `extension_results/`, separate from the baseline's `images/`.

By default, the prepared dataset must include `vehicle_id` for every sample and at least three distinct vehicles. Before training, the run reports and saves `extension_dataset_summary.json` with dataset provenance, partition vehicle/sample counts, samples per vehicle, and SOH distributions. Extension runs keep vehicles together in approximately 64/16/20% train/validation/test partitions. The missing-stream experiment compares the original model, indicators-only training, indicators with modality dropout, and a training-mean predictor. The denoising experiment compares unprocessed noisy maps, a learned residual CNN, and three-point smoothing along charging-time rows. Detailed metrics include MAPE, MAE and RMSE (with MAE/RMSE expressed in SOH percentage points), R², SOH-below-85% subgroup counts and errors, vehicle-level errors, and vehicle-bootstrap intervals. Per-seed metrics, predictions, and hypothesis summaries are saved as `missing_stream_runs.csv`, `missing_stream_predictions.csv`, `missing_stream_summary.csv`, `denoising_runs.csv`, `denoising_predictions.csv`, and `denoising_summary.csv`. Five-seed aggregate tables with paired decisions and vehicle-bootstrap intervals are saved as `missing_stream_aggregate.csv` and `denoising_aggregate.csv`; reloadable model checkpoints and train-only preprocessing statistics are stored under `checkpoints/`. Use `--experiment missing-stream` or `--experiment denoising` to run only one extension; `--seeds`, `--epochs`, and `--batch-size` can be set for smaller pilot runs.

To use a random sample-level split like the baseline instead, including with datasets without vehicle IDs:

```bash
python main.py --data hi_dataset.npz --experiment all --split-mode sample --out extension_results_sample
```

Sample-level runs use the baseline's 80/20 train-and-validation/test split for the same split seed, then split the training portion again for validation. A single split is shared across experiment seeds. Samples from the same vehicle may occur in multiple partitions, so results do not establish generalization to unseen vehicles. Vehicle-level metrics and vehicle-bootstrap intervals are unavailable when IDs are absent; their output fields are empty. The split mode is recorded in the dataset summary, metadata, and checkpoints.

The CNN is trained to reconstruct observed maps, which are not assumed to be noise-free. Noise is synthetic and scaled using the training maps only. These results test the specified input perturbations and do not establish robustness to every real-world sensor or processing failure. One-vehicle data cannot support vehicle-held-out evaluation.

## 📐 Methodology

### Feature Engineering (`data_engine.py`)
The raw-data converter creates a sample from each eligible charging event. It uses the maximum cell voltage to select the fixed 3.900–4.050 V HI segment, interpolates capacity and average probe temperature onto the 151 one-millivolt voltage points, and uniformly resamples the segment in time into the 96×96 cell-voltage map. It then calculates the 15 point features listed in Table 1 of the paper: mileage, average temperature, four capacity-sequence statistics, four cell-voltage-imbalance statistics, max/average charging current, charge-ending voltage, minimum temperature, and average minimum temperature. The article's table does not give the exact dV point-feature formula; the converter uses the raw maximum-minus-minimum cell-voltage fields in the HI segment. Its SOH targets use the documented BMS-SOC fallback and are approximate.

Run the focused raw-feature test with `python -m unittest discover -s tests -v`.

### Model Zoo (`models.py`)
- **Classical Regressors**: Support Vector Regression (SVR), Random Forest (RFR), and Gaussian Process (GPR).
- **Original Multi-modal Fusion Model**: A PyTorch architecture combining an MLP for point features and an LSTM for cell-level sequences.
- **Liu multi-modal model**: A three-branch ResNet/MLP model inspired by the paper architecture.

## 📊 Outputs
The pipeline generates the following visualizations in the `images/` folder:
- **SOH Scatter Plots**: Comparison of labels vs. predictions for each model.
- **Error Violin Plot**: A distribution of absolute errors across all evaluated models.
- **Learning Curves**: Training/validation loss over epochs.
