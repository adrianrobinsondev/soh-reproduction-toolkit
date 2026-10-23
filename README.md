# Multi-modal SOH Estimation Framework

This repository provides a complete reproduction toolkit for the study **"Multi-modal framework for battery state of health evaluation using open-source electric vehicle data"** (Nature Communications, 2025).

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
   \`\`\`bash
   git clone https://github.com/adrianrobinsondev/soh-reproduction-toolkit.git
   cd soh-reproduction-toolkit
   \`\`\`

2. Install dependencies:
   \`\`\`bash
   pip install -r requirements.txt
   \`\`\`

## 🚀 Usage

### Running the Models
Run all models on one prepared, labelled dataset:
\`\`\`bash
python main.py --data hi_dataset.npz
\`\`\`

By default, this trains the existing SVR, RFR, GPR, and \`multi-modal\` models together with \`liu-multi-modal\`, using the same vehicle-wise splits. The Liu model uses a 2D ResNet for the 96×96 cell-voltage map, a 1D ResNet for charge-capacity and temperature sequences, and an MLP for the 15 point features. To run only selected models, use for example \`--models liu-multi-modal SVR RFR GPR\`. Adjust \`--repeats\`, \`--epochs\`, and \`--out\` as needed.

The \`.npz\` must contain \`hi_map\`, \`hi_seq\`, \`hi_points\`, \`soh\` and \`vehicle_id\` (see \`liu_data.py\`); invalid or incomplete files are rejected. Splits are by vehicle, and normalization is fitted on training data only. Per-run metrics and prediction charts are saved to \`images/\`; the comparison is between the five configured models only.

No labelled dataset is bundled, and building one from raw EV records (extraction of the maps, sequences and features, plus SOH labels) is not implemented yet.

## 📐 Methodology

### Feature Engineering (\`data_engine.py\`)
The framework extracts 15 key features from each charging session:
- **Operational**: Mileage, Average Temp, Min Temp, and Mean of lowest 10% Temp.
- **Capacity (Q)**: Mean, Median, Std, and Total $\\Delta Q$ of the charging session.
- **Voltage Dynamics (dV)**: Mean, Median, Std, and Total $\\Delta (dV/dQ)$ of the voltage curve.
- **State**: Mean Current, Max Current, and Final Charging Voltage.

### Model Zoo (\`models.py\`)
- **Classical Regressors**: Support Vector Regression (SVR), Random Forest (RFR), and Gaussian Process (GPR).
- **Original Multi-modal Fusion Model**: A PyTorch architecture combining an MLP for point features and an LSTM for cell-level sequences.
- **Liu baseline**: A three-branch ResNet/MLP model following the paper architecture.

## 📊 Outputs
The pipeline generates the following visualizations in the \`images/\` folder:
- **SOH Scatter Plots**: Comparison of labels vs. predictions for each model.
- **Error Violin Plot**: A distribution of absolute errors across all evaluated models.
