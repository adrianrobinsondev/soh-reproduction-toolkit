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

To prepare an NPZ from the authors' extracted raw CSV files:
\`\`\`powershell
python main.py --raw-csv .\\raw-data --vehicle-id sample-ev --prepared-out hi_dataset.npz
python main.py --data hi_dataset.npz --out images
\`\`\`
The raw-data path may be a folder of CSVs, one CSV, or multiple CSV paths. CSVs supplied together must be chunks from the same vehicle; use a consistent \`--vehicle-id\`. RAR archives must be extracted first. The source repository's sample contains one EV; the paper's reported study used 300 EVs.
The authors' public files are available in the [source-data repository](https://github.com/HoraceLiu1010/Multi-modal-SOH-estimation-framework).

By default, this trains the existing SVR, RFR, GPR, and \`multi-modal\` models together with \`liu-multi-modal\`. Each repeat randomly holds out 20% of samples for testing; the Liu model randomly uses 20% of its training samples for validation in each epoch. This follows the paper's stated sample-level split protocol. The Liu model uses a 2D ResNet for the 96×96 cell-voltage map, a 1D ResNet for charge-capacity and temperature sequences, and an MLP for the 15 point features. To run only selected models, use for example \`--models liu-multi-modal SVR RFR GPR\`. Adjust \`--repeats\`, \`--epochs\`, and \`--out\` as needed.

To also run the paper's modality and sequence-backbone comparisons:
\`\`\`powershell
python main.py --data hi_dataset.npz --liu-comparisons --out images
\`\`\`
This adds the 1-modality (points only), 2-modalities (sequence plus points), CNN, RNN, LSTM, and feedforward-sequence (FNN) variants. These variants are implemented to reflect the described comparisons; unpublished layer details are approximations and are not claimed to match the authors' exact models.

The \`.npz\` must contain \`hi_map\`, \`hi_seq\`, \`hi_points\`, and \`soh\` (see \`liu_data.py\`); \`vehicle_id\` and \`soh_label_method\` are optional metadata. Invalid or incomplete files are rejected. Normalization is fitted on the training samples only. Per-run metrics, including label provenance in \`model_runs.csv\`, and prediction charts are saved to \`images/\`. The default run compares five models; \`--liu-comparisons\` adds six architecture variants.

Raw CSV preparation identifies charge-status 1 events, keeps events starting below 60% BMS SOC and reaching at least 99%, integrates charging current, and divides the estimated full capacity by the rated capacity (155 Ah by default). It extracts the 96×96 cell-voltage map, the two 151-point sequences over 3.900–4.050 V, and the 15 HI points described by the paper. The map is uniformly sampled over time; capacity and temperature sequences are interpolated over maximum cell voltage. The four dV points use the reported maximum-minus-minimum cell-voltage fields in the same voltage window. Pass \`--rated-capacity-ah\` if the vehicle's rated capacity differs.

**Important limitation:** these are approximate BMS-SOC labels, not the paper's OCV-corrected labels. The authors state that the OCV lookup table is unavailable and recommend a wider SOC range with BMS SOC as a substitute. The converter uses that fallback, but its outputs should not be presented as exact reproduction metrics. Prepared files and the results CSV include the SOH label method so this limitation remains visible. The public sample covers one EV, while the reported study used 300 EVs. The paper reports TensorFlow 2.10; this implementation uses PyTorch, and its fully connected widths are approximate.

## 📐 Methodology

### Feature Engineering (\`data_engine.py\`)
The raw-data converter creates a sample from each eligible charging event. It uses the maximum cell voltage to select the fixed 3.900–4.050 V HI segment, interpolates capacity and average probe temperature onto the 151 one-millivolt voltage points, and uniformly resamples the segment in time into the 96×96 cell-voltage map. It then calculates the 15 point features listed in Table 1 of the paper: mileage, average temperature, four capacity-sequence statistics, four cell-voltage-imbalance statistics, max/average charging current, charge-ending voltage, minimum temperature, and average minimum temperature. The article's table does not give the exact dV point-feature formula; the converter uses the raw maximum-minus-minimum cell-voltage fields in the HI segment. Its SOH targets use the documented BMS-SOC fallback and are approximate.

Run the focused raw-feature test with \`python -m unittest discover -s tests -v\`.

### Model Zoo (\`models.py\`)
- **Classical Regressors**: Support Vector Regression (SVR), Random Forest (RFR), and Gaussian Process (GPR).
- **Original Multi-modal Fusion Model**: A PyTorch architecture combining an MLP for point features and an LSTM for cell-level sequences.
- **Liu multi-modal model**: A three-branch ResNet/MLP model inspired by the paper architecture.
- **Liu comparison variants**: Optional modality and sequence-backbone ablations, enabled with \`--liu-comparisons\`.

## 📊 Outputs
The pipeline generates the following visualizations in the \`images/\` folder:
- **SOH Scatter Plots**: Comparison of labels vs. predictions for each model.
- **Error Violin Plot**: A distribution of absolute errors across all evaluated models.
