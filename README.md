# Deep Learning Optimization and Time-Series Forecasting

This repository contains implementations and experimental evaluations for the Introduction to Machine Learning (`503044`) Final Assignment at Ton Duc Thang University (TDTU):

1. **Question 1 — MLP Optimization and Regularization (`01-mlp-optimization-dry-bean/`)**: PyTorch implementation and analysis of Multilayer Perceptron (MLP) training via Backpropagation on the UCI Dry Bean dataset (`13,611` raw samples, `13,543` after duplicate removal, `16` geometric features, `7` classes). Experiments compare five optimizers (Gradient Descent, Pure/Mini-batch SGD, SGD with Momentum, RMSprop, Adam) and overfitting prevention techniques (L1, L2, Inverted Dropout, Early Stopping, and Combined).
2. **Question 2 — Oil Temperature Forecasting with CNN / LSTM (`02-ettm1-cnn-lstm/`)**: TensorFlow/Keras comparative evaluation of deep learning sequence models (`1D-CNN`, `LSTM`, `BiLSTM`, `CNN-LSTM`) against traditional machine learning baselines (`Ridge`, `Random Forest`, `XGBoost`, plus `Naive` persistence) on the `ETTm1` electricity transformer dataset (24h-ahead / 96-step `OT` forecasting from 7 multivariate 15-minute series), including improvement ablations and error analysis.

## Repository Structure

```text
├── 01-mlp-optimization-dry-bean/   # Question 1: MLP study notebook and output figures
├── 02-ettm1-cnn-lstm/                   # Question 2: ETTm1 scripts, data, models, and results
│   ├── data/raw/ETTm1.arff         # Multivariate transformer dataset (57,600 rows used)
│   ├── src/                        # Modular config, data, features, models, train, utils
│   ├── results/                    # Generated figures, tables, histories, predictions
│   ├── 01_eda.py ... 05_analysis.py
│   ├── run_all.py                  # Full end-to-end runner for Question 2
│   ├── requirements.txt            # Question 2 dependencies (TensorFlow >= 2.16, XGBoost)
│   └── README.md                   # Detailed protocol for Question 2
├── docs/                           # Technical report blueprints for Question 1 (EN & VI)
├── requirements.txt                # Shared dependencies for Question 1 (PyTorch, ucimlrepo)
└── README.md
```

## Data Acquisition

1. **Question 1 — Dry Bean Dataset (UCI ID: 602):**
   - Loaded automatically via `ucimlrepo` inside `01-mlp-optimization-dry-bean/mlp_optimization_study.ipynb`, or downloaded manually from [UCI Dry Bean Dataset](https://archive.ics.uci.edu/dataset/602/dry+bean+dataset).
2. **Question 2 — ETTm1 Dataset:**
   - Already included at `02-ettm1-cnn-lstm/data/raw/ETTm1.arff` (69,680 total rows; the first `57,600` rows are used for the fixed `12 / 4 / 4` month split).

## Environment Setup & Execution

- **Python**: `3.12+`

### Question 1 (PyTorch — `01-mlp-optimization-dry-bean/`)

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
# Install PyTorch (CUDA 12.4 or CPU), then:
pip install -r requirements.txt
```

Open and run `01-mlp-optimization-dry-bean/mlp_optimization_study.ipynb` from top to bottom (also compatible with Google Colab T4 GPU by running `pip install ucimlrepo`).

### Question 2 (TensorFlow >= 2.16 — `02-ettm1-cnn-lstm/`)

```powershell
cd 02-ettm1-cnn-lstm
pip install -r requirements.txt
python run_all.py          # Full run (3 seeds, up to 40 epochs)
# python run_all.py --fast # Quick smoke test
```

Individual steps can also be run sequentially: `01_eda.py` -> `02_ml_baselines.py` -> `03_deep_learning.py` -> `04_improvements.py` -> `05_analysis.py`.

## Reproducibility Protocol

- **Question 1 (Dry Bean)**:
  - Fixed `SEED = 42` across `random`, `numpy`, and `torch`.
  - Stratified `70% Train / 15% Validation / 15% Test` split after exact duplicate removal (`StandardScaler` fitted on Train only).
  - Model selection performed exclusively on Validation; final evaluation run once on Test.
- **Question 2 (ETTm1)**:
  - Chronological `12 / 4 / 4` month split (`34,560` Train / `11,520` Validation / `11,520` Test rows; scaler fitted on Train only).
  - Model and improvement selection uses Validation RMSE only; final Test metrics (`MAE`, `RMSE`, `R²`) are evaluated once and reported as `mean ± std` over 3 seeds.

## References

- **Dry Bean Dataset**: Koklu, M., & Ozkan, I. A. (2020). Multiclass classification of dry beans using computer vision and machine learning techniques. *Computers and Electronics in Agriculture*, 174, 105507.
- **ETTm1 Dataset**: Zhou, H., Zhang, S., Peng, J., Zhang, S., Li, J., Xiong, H., & Zhang, W. (2021). Informer: Beyond Efficient Transformer for Long Sequence Time-Series Forecasting. *Proceedings of the AAAI Conference on Artificial Intelligence*, 35(12), 11106–11115.

## Contributors

- **Do Quoc Trung (524H0132)**: Question 1 — MLP Backpropagation theory, optimizer & regularization experiments, and repository integration.
- **Le Hoang Tri (524H0199) & Nguyen Quoc Huy (524H0159)**: Question 2 — ETTm1 EDA, traditional ML baselines, CNN/LSTM architectures, improvement ablations, and error analysis.
