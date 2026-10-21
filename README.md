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

### Running the Pipeline
The toolkit includes a synthetic data generator to verify the installation. Run the full pipeline with:
\`\`\`bash
python main.py
\`\`\`

This will:
1. Generate mock EV logs.
2. Extract multi-modal features.
3. Train baseline models (SVR, RFR, GPR) and the proposed Multi-modal Fusion Network.
4. Save evaluation plots in the \`images/\` directory.

### Using Real Raw Data
To use actual EV field data:
1. Place your raw CSV files in the project directory.
2. Update the \`run_reproduction_pipeline\` function in \`main.py\` to load your CSVs instead of using \`MockEVGenerator\`.

### Liu et al. Baseline (reproduced network)
\`liu_baseline\` is a separate model that follows the paper's architecture: a 2D ResNet on a 96×96 cell-voltage map, a 1D ResNet on charge-capacity and temperature sequences, and an MLP on 15 engineered features (about 2.94M parameters; paper: ~2.9M). It does not run in \`main.py\`, because the synthetic data has no voltage maps or vehicle IDs. Run it on a real dataset with:
\`\`\`bash
python run_liu_baseline.py --data hi_dataset.npz
\`\`\`
The \`.npz\` must contain \`hi_map\`, \`hi_seq\`, \`hi_points\`, \`soh\` and \`vehicle_id\` (see \`liu_data.py\`); invalid or incomplete files are rejected. The runner splits by vehicle into train/validation/test sets, fits normalization on training data only, trains \`liu_baseline\` alongside SVR, RFR and GPR, and reports test MAPE and RMSE against the paper's Table 2. Results and charts are saved to \`images/\`.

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
- **Proposed Fusion Model**: A PyTorch architecture combining an MLP for point features and an LSTM for cell-level sequences.

## 📊 Outputs
The pipeline generates the following visualizations in the \`images/\` folder:
- **SOH Scatter Plots**: Comparison of labels vs. predictions for each model.
- **Error Violin Plot**: A distribution of absolute errors across all evaluated models.
