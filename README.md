<div align="center">

# ✈️ AeroGuard AI

### Turbofan Engine Remaining Useful Life Prediction

**Know when an engine needs maintenance, before it fails.**

![Python](https://img.shields.io/badge/Python-3.9%2B-3776AB?logo=python&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-App-FF4B4B?logo=streamlit&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-Preprocessing-F7931E?logo=scikitlearn&logoColor=white)
![Dataset](https://img.shields.io/badge/NASA-C--MAPSS%20FD004-0B3D91)

<img src="docs/banner.png" alt="AeroGuard AI dashboard" width="900">

</div>

---

## 🛰️ Overview

**AeroGuard AI** is a predictive maintenance dashboard. It reads a turbofan engine's operating settings and sensor telemetry, then estimates its **Remaining Useful Life (RUL)**: the number of flight cycles left before failure.

## ✨ Features

| Feature | Description |
|---|---|
| ✍️ **Manual input** | Enter a single reading and get an instant prediction |
| 📤 **Batch upload** | Upload a CSV or TXT file, score every engine and download the results |
| 🧪 **Built-in demo** | Pick any engine from `test_FD004` and view its RUL trend |
| 🚦 **Health status** | Clear Healthy / Warning / Critical assessment |
| 🌙 **Mission-control UI** | Dark, aerospace-inspired design |

## 📊 Dataset

The project uses **FD004** from the NASA C-MAPSS turbofan degradation simulation, the most complex of its four subsets.

| Property | Value |
|---|---|
| Training engines (`train_FD004.txt`) | 248 |
| Test engines (`test_FD004.txt`) | 249 |
| Operating conditions | 6 |
| Fault modes | 2 (HPC degradation, fan degradation) |
| Columns | Engine ID, cycle, 3 operating settings, 21 sensors |

## ⚙️ How It Works

```mermaid
flowchart LR
    A[Raw readings] --> B[Operating regime<br/>KMeans]
    B --> C[Per-regime<br/>normalization]
    C --> D[Rolling mean<br/>and std]
    D --> E[Trained model]
    E --> F[Clipped RUL<br/>and health status]
```

1. **Regime detection:** the operating settings are scaled and clustered to identify the flight condition.
2. **Normalization:** sensors are standardized within their regime, so condition changes are not mistaken for wear.
3. **Feature engineering:** rolling statistics capture each sensor's recent behaviour per engine.
4. **Prediction:** the model's output is limited to the range between 0 and the RUL cap.

## 🚦 Health Levels

| Status | Condition | Action |
|---|---|---|
| 🔴 **Critical** | RUL < threshold | Immediate maintenance |
| 🟡 **Warning** | threshold ≤ RUL < 2 × threshold | Monitor closely |
| 🟢 **Healthy** | RUL ≥ 2 × threshold | Normal operation |

The threshold is set by `critical_rul_threshold` in `config.py`.

## 🚀 Getting Started

### 1. Install dependencies

```bash
pip install streamlit pandas numpy joblib scikit-learn altair
```

If your trained model uses another library (such as XGBoost or LightGBM), install it too.

### 2. Check the required files

- The model bundle, at the location set by `PATHS.bundle_path` in `config.py`
- `test_FD004.txt`, at the location set by `PATHS.test_file` (needed for the demo tab)

### 3. Run the app

```bash
streamlit run app/app.py
```

## 📁 Project Structure

```text
aeroguard-ai/
├── app/
│   └── app.py                               # Interactive Streamlit dashboard (Manual, Upload, Demo)
├── data/
│   └── raw/                                 # C-MAPSS FD004 raw files (test_FD004.txt, RUL_FD004.txt)
├── models/                                  # Reserved directory for versioned model exports
├── notebooks/
│   ├── artifacts/
│   │   └── lgb_aeroguard_bundle.joblib      # Production bundle (LightGBM, scaler, K-Means, regime stats)
│   ├── 01_eda_fd004.ipynb                   # Exploratory data analysis & regime profiling
│   └── 02_shap_exploration.ipynb            # Feature importance & explainability
├── reports/                                 # Evaluation summaries & visual artifacts
├── mlruns/                                  # MLflow experiment tracking logs
├── mlflow.db                                # Local SQLite backend for MLflow
├── config.py                                # Centralized paths, column schemas & model constants
├── requirements.txt                         # Runtime dependencies for app & container
├── Dockerfile                               # Container build definition
├── .dockerignore                            # Excludes notebooks, logs & cache from image
└── README.md
```

## 📥 Input Format

| Format | Requirements |
|---|---|
| `.txt` | Space-separated, no header, standard C-MAPSS column order |
| `.csv` | Header with the same column names as `COL_NAMES` in `config.py` |

## 📚 Reference

A. Saxena, K. Goebel, D. Simon and N. Eklund, *"Damage Propagation Modeling for Aircraft Engine Run-to-Failure Simulation"*, International Conference on Prognostics and Health Management, 2008.

---

<div align="center">

**AeroGuard AI** · Built with Streamlit and NASA C-MAPSS data

</div>
