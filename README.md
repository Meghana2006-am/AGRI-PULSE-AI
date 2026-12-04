# AGRI-PULSE AI

**Official Project Title:**  
**AGRICULTURE REAL-TIME DATA ANALYSIS USING A NAIVE BAYES CLASSIFIER AND BIG DATA TOOLS**

> **B.Tech CSE (AI & ML) Mini Project** — Domain: Big Data Technologies + Machine Learning + Smart Agriculture

---

## 1. Introduction

**AGRI-PULSE AI** is an end-to-end agricultural analytics and crop recommendation platform built in Python. It integrates **Apache Spark (PySpark)** for structured agricultural data processing with a **Gaussian Naive Bayes** classifier (`scikit-learn`) to recommend optimal crops based on soil macronutrients and environmental conditions, presented through an interactive **Streamlit** dashboard.

## 2. Abstract

Selecting the right crop for a given soil and climate profile is critical for agricultural productivity and resource sustainability. AGRI-PULSE AI processes multi-parameter farm records containing **Nitrogen (N)**, **Phosphorus (P)**, **Potassium (K)**, **Temperature**, **Humidity**, **Soil pH**, and **Rainfall** across 22 crop categories. Using PySpark in lightweight local execution mode (`local[2]`), the system performs schema validation, cleaning, filtering, and crop-wise aggregations. A Scikit-learn Gaussian Naive Bayes classifier is trained on an 80/20 stratified split, evaluated dynamically on held-out test records, serialized with Joblib, and served inside a multi-page Streamlit dashboard featuring Plotly visualizations and clearly labeled **simulated sensor telemetry**.

## 3. Problem Statement

Traditional crop selection often relies on guesswork or historical habits without systematically evaluating soil nutrient ratios (`N, P, K`), soil pH, and local weather trends (`temperature, humidity, rainfall`). This causes mismatched crop selection, reduced yields, and inefficient fertilizer use.

## 4. Objectives

1. Ingest, validate, and clean agricultural CSV datasets (supporting custom CSV uploads).
2. Execute genuine **Apache Spark (PySpark)** DataFrame ETL operations and aggregations locally on an 8 GB RAM Windows laptop.
3. Train and evaluate a **Gaussian Naive Bayes** classifier with dynamically computed metrics (Accuracy, Precision, Recall, F1-Score, Confusion Matrix).
4. Provide an interactive crop recommendation UI with input validation, probability rankings, and plain-language explanations.
5. Simulate real-time agricultural sensor telemetry with time-series charts and threshold status indicators.

## 5. Existing System vs. Proposed System

| Aspect | Existing / Traditional Approach | Proposed System (AGRI-PULSE AI) |
| :--- | :--- | :--- |
| **Decision Basis** | Manual guesswork or single-factor rules | Multi-feature probabilistic Naive Bayes classification |
| **Data Handling** | Manual spreadsheets without quality checks | Automated missing, duplicate, and range validation + PySpark aggregations |
| **Interpretability** | No confidence score or justification | Class probabilities + comparison against learned crop averages |
| **Monitoring** | Static tables without trend visibility | Interactive time-series simulated monitoring with status alerts |

## 6. Key Features

- **Module A — Data Management:** CSV loading, custom upload, schema check, missing/duplicate/non-numeric detection, cleaning strategies (`drop` or `median`), and descriptive statistics.
- **Module B — Big Data Processing (PySpark):** Local `SparkSession` (`local[2]`), schema inspection, null checks, Spark `.filter()`, `.groupBy("label").agg(...)`, soil pH categorization, and `.summary()`.
- **Module C — Gaussian Naive Bayes ML:** Stratified 80/20 split, `GaussianNB` training, real test metrics, confusion matrix, classification report, and Joblib persistence.
- **Module D — Smart Crop Prediction:** Validated user form, preset scenarios, top-5 probabilities, and learned-average alignment explanation.
- **Module E — Simulated Monitoring:** Clearly labeled **SIMULATED SENSOR DATA** generator, historical log persistence, status badges, and interactive Plotly time-series graphs.
- **Module F & G — Analytics & Dashboard:** 7-section Streamlit web application with agriculture green, white, and earthy styling.

## 7. Technologies Used

- **Language:** Python 3.10 – 3.13
- **Big Data Engine:** Apache Spark (`pyspark`)
- **Machine Learning:** `scikit-learn` (`GaussianNB`), `joblib`
- **Data Processing:** `pandas`, `numpy`
- **Dashboard & Charts:** `streamlit`, `plotly`, `matplotlib`
- **Testing:** `pytest`

## 8. Dataset Description

- **Required Columns:** `N`, `P`, `K`, `temperature`, `humidity`, `ph`, `rainfall`, `label`
- **Default Dataset (`data/crop_recommendation.csv`):** A **Synthetic Demonstration Dataset** containing **2,200 records across 22 crops** (100 samples per crop) generated deterministically by `scripts/generate_sample_data.py` using realistic agronomic parameter ranges. It is strictly synthetic demonstration data and never claimed as real-world farm measurements.
- **Sensor Log (`data/sensor_data.csv`):** Locally generated **SIMULATED SENSOR DATA** (`data_source = SIMULATED`) for monitoring demonstrations.

## 9. System Architecture

```text
Agricultural Dataset (CSV / Uploaded)
       │
       ▼
Data Collection & Quality Inspection (src/data_loader.py)
       │
       ▼
Data Cleaning & Validation (src/preprocessing.py)
       │
       ├───────────────────────────────┐
       ▼                               ▼
Apache Spark / PySpark          Gaussian Naive Bayes Training
(src/spark_processing.py)       (src/model_training.py)
       │                               │
       ▼                               ▼
Big Data Aggregations           Saved Model (models/naive_bayes_model.pkl)
       │                               │
       │                               ▼
       │                        Smart Crop Prediction (src/prediction.py)
       │                               │
       └───────────────┬───────────────┘
                       ▼
           Streamlit Dashboard (app.py + pages/)
                       ▲
                       │
     Simulated Sensor Monitoring (src/monitoring.py)
```

Detailed documentation is available in:
- [`docs/project_overview.md`](docs/project_overview.md)
- [`docs/system_architecture.md`](docs/system_architecture.md)
- [`docs/project_workflow.md`](docs/project_workflow.md)
- [`docs/viva_questions.md`](docs/viva_questions.md)

## 10. Windows PowerShell Installation & Setup

> **Java Prerequisite for PySpark:** PySpark requires **Java 17 or Java 21**. `src/spark_processing.py` automatically detects installed JDK 21/17 on Windows and configures `JAVA_HOME` and `PYSPARK_PYTHON` for the active process.

### 1. Check Python Version
```powershell
python --version
```

### 2. Create a Virtual Environment
```powershell
python -m venv .venv
```

### 3. Activate the Virtual Environment
```powershell
.\.venv\Scripts\Activate.ps1
```

### 4. Install Dependencies
```powershell
pip install -r requirements.txt
```

### 5. Generate Sample Dataset (Optional — already included in `data/`)
```powershell
python scripts/generate_sample_data.py
```

### 6. Train the Gaussian Naive Bayes Model
```powershell
python scripts/train_model.py
```

### 7. Run Automated Tests
```powershell
pytest -v
```

### 8. Launch the Streamlit Dashboard
```powershell
streamlit run app.py
```

Then open **http://localhost:8501** in your browser.

## 11. Spark Processing Explanation (Local Mode vs. Cluster)

AGRI-PULSE AI configures PySpark with `.master("local[2]")`, `spark.driver.memory=1g`, `spark.sql.shuffle.partitions=4`, and `spark.ui.enabled=false`.
- **Local Mode (`local[2]`):** Runs inside a single JVM using 2 local threads on your laptop—**no multi-node cluster is running**.
- **Cluster Portability:** Production Spark clusters (YARN/Kubernetes/Standalone) distribute partitions across multiple worker nodes, while executing the exact same PySpark DataFrame code implemented in `src/spark_processing.py`.

## 12. Model Training & Crop Prediction Explanation

1. **Training (`src/model_training.py`):** Cleaned records are split 80/20 (stratified, `random_state=42`). `GaussianNB` estimates each crop's per-feature mean ($\mu$) and variance ($\sigma^2$).
2. **Prediction (`src/prediction.py`):** User inputs are validated against physical bounds, passed to the Joblib-loaded `GaussianNB` model, and returned with top-5 posterior probabilities (`predict_proba`) plus a plain-language comparison against the predicted crop's learned averages (`model.theta_`).

## 13. Dashboard Guide

1. **Home Dashboard (`app.py`):** KPIs (records, crop count, model accuracy, Spark status), quick links, and latest simulated snapshot.
2. **Data Analysis (`pages/1_Data_Analysis.py`):** CSV upload, missing/duplicate audit, descriptive stats, box plots, correlation heatmap, and quick Spark summary.
3. **Crop Prediction (`pages/2_Crop_Prediction.py`):** Parameter form, presets, predicted crop card, probability bar chart, and feature comparison.
4. **Real-Time Monitoring (`pages/3_Real_Time_Monitoring.py`):** Clearly labeled simulated telemetry, status cards, time-series plots, and one-click forwarding to Prediction.
5. **Big Data Analytics (`pages/4_Big_Data_Analytics.py`):** PySpark filters, schema inspection, crop aggregations, soil pH bands, and crop comparison charts.
6. **Model Performance (`pages/5_Model_Performance.py`):** Retraining controls, test metrics, confusion matrix heatmap, classification report, and learned class means.
7. **About Project (`pages/6_About_Project.py`):** Problem statement, architecture, tech stack, academic transparency, and future scope.

## 14. Observed Model Results, Verification & Limitations

- **Automated Test Suite (`pytest -v`):** `19 passed` across `tests/test_data_loader.py`, `tests/test_preprocessing.py`, `tests/test_spark_processing.py`, and `tests/test_prediction.py`.
- **Baseline Evaluation (Synthetic Demonstration Dataset, 2,200 rows, 1,760 train / 440 test):**
  - **Accuracy:** `98.64%`
  - **Precision (Weighted):** `98.66%`
  - **Recall (Weighted):** `98.64%`
  - **F1-Score (Weighted):** `98.64%`
- **Limitations:**
  - Default dataset is synthetic demonstration data rather than field-collected lab trials.
  - Sensor monitoring generates simulated telemetry rather than connecting to physical IoT sensors.
  - Spark executes locally on one machine (`local[2]`), not on a distributed multi-node cluster.

## 15. Future Scope

- Connect live ESP32/LoRaWAN soil NPK and weather sensors via MQTT or REST APIs.
- Integrate Spark Structured Streaming for continuous multi-farm telemetry ingestion.
- Add soil amendment dosage calculators, regional market-price awareness, and multilingual farmer support.
