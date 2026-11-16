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
Evaluate all baseline models on a prepared dataset:
```bash
python main.py --data hi_dataset.npz
```
Baseline results and charts are saved to `outputs/baseline/run_<timestamp>/` by default.

### Data Preparation
To prepare a dataset (`.npz`) from raw CSV files:
```bash
python main.py --raw-csv path/to/raw-data --prepared-out hi_dataset.npz
```
- **Input**: `path/to/raw-data` can be a folder of CSVs, a single CSV, or multiple paths. 
- **VIN Extraction**: Vehicle IDs are automatically extracted from the filenames.
- **Memory Efficiency**: The pipeline processes files iteratively to prevent memory exhaustion (OOM) when handling large datasets.
- **Data Sources**: Raw files can be found in the [source-data repository](https://github.com/HoraceLiu1010/Multi-modal-SOH-estimation-framework) or the [State Key Laboratory of Intelligent Vehicle Safety Technology Scientific research website](https://ivstskl.changan.com.cn/?p=2697).

**Important limitation:** These targets use approximate BMS-SOC labels, not the paper's OCV-corrected labels. Outputs should not be presented as exact reproduction metrics.

### Robustness Experiments
Run the missing-stream and denoising experiments to test the model's resilience:

```bash
python main.py --data multi_vehicle_dataset.npz --experiment all
```
Results are saved to `outputs/experiments/exp_<timestamp>/` by default.

- **Modality-Dropout**: Tests if training with randomly dropped modalities prevents performance collapse when a data stream is lost.
- **Denoising**: Evaluates if a learned residual CNN can clean noise from voltage maps to improve SOH accuracy.
- **VHO Validation**: When the dataset includes vehicle IDs, the experiments use **Vehicle Held-Out (VHO)** splits (approx. 64/16/20%) to ensure generalization to unseen vehicles.

To use a random sample-level split (e.g., for datasets without vehicle IDs):
```bash
python main.py --data hi_dataset.npz --experiment all --split-mode sample
```

## 📐 Methodology

### Feature Engineering (`data_engine.py`)
The converter extracts a sample from each eligible charging event using the maximum cell voltage to select the fixed 3.900–4.050 V HI segment. It interpolates capacity and average probe temperature onto 151 one-millivolt voltage points and resamples the segment in time into a 96x96 cell-voltage map. It then calculates 15 point features (mileage, temperature, capacity-sequence stats, voltage-imbalance stats, current, and voltage).

### Model Zoo (`models.py`)
- **Classical Regressors**: Support Vector Regression (SVR), Random Forest (RFR), and Gaussian Process (GPR).
- **Original Multi-modal Fusion Model**: A PyTorch architecture combining an MLP for point features and an LSTM for cell-level sequences.
- **Liu multi-modal model**: A three-branch ResNet/MLP model inspired by the paper architecture.

## 📊 Outputs
The pipeline generates the following in the output directories:
- **SOH Scatter Plots**: Comparison of labels vs. predictions.
- **Error Violin Plot**: Distribution of absolute errors across models.
- **Learning Curves**: Training/validation loss for deep learning models.
- **Metrics CSVs**: Detailed performance tables including MAPE, RMSE, and R².
