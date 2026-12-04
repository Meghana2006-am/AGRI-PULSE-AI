# System Architecture — AGRI-PULSE AI

## High-Level Architecture Diagram

```text
               ┌─────────────────────────────────────┐
               │ Agricultural CSV Dataset / Upload   │
               │ (N, P, K, temp, humidity, ph, rain) │
               └──────────────────┬──────────────────┘
                                  │
                                  ▼
               ┌─────────────────────────────────────┐
               │ Module A: Data Collection & Loader  │
               │ (src/data_loader.py)                │
               │ Schema check, missing/dup detection │
               └──────────────────┬──────────────────┘
                                  │
                                  ▼
               ┌─────────────────────────────────────┐
               │ Cleaning & Preprocessing            │
               │ (src/preprocessing.py)              │
               │ Coercion, imputation/drop, bounds   │
               └──────────┬───────────────┬──────────┘
                          │               │
                          ▼               ▼
    ┌───────────────────────────┐   ┌─────────────────────────────────┐
    │ Module B: PySpark Engine  │   │ Module C: Gaussian Naive Bayes  │
    │ (src/spark_processing.py) │   │ (src/model_training.py)         │
    │ SparkSession local[2]     │   │ Stratified 80/20 split          │
    │ filter, groupBy, agg      │   │ Accuracy, Precision, Recall, F1 │
    └─────────────┬─────────────┘   └────────────────┬────────────────┘
                  │                                  │
                  │                                  ▼
                  │                 ┌─────────────────────────────────┐
                  │                 │ Saved Model (.pkl) + Metadata   │
                  │                 │ (models/naive_bayes_model.pkl)  │
                  │                 └────────────────┬────────────────┘
                  │                                  │
                  │                                  ▼
                  │                 ┌─────────────────────────────────┐
                  │                 │ Module D: Crop Prediction       │
                  │                 │ (src/prediction.py)             │
                  │                 │ Input validation + predict_proba│
                  │                 └────────────────┬────────────────┘
                  │                                  │
                  └───────────────┬──────────────────┘
                                  ▼
               ┌─────────────────────────────────────┐
               │ Module G: Streamlit Web Dashboard   │
               │ (app.py + pages/1..6_*.py)          │
               │ Plotly Visualizations & Analytics   │
               └──────────────────▲──────────────────┘
                                  │
               ┌──────────────────┴──────────────────┐
               │ Module E: Simulated Telemetry Feed  │
               │ (src/monitoring.py)                 │
               │ Local synthetic NPK & weather logs  │
               └─────────────────────────────────────┘
```

## Local Spark vs. Distributed Cluster Clarification
- **AGRI-PULSE AI Execution Mode:** `local[2]` inside one JVM (`spark.driver.memory=1g`, `spark.sql.shuffle.partitions=4`, `spark.ui.enabled=false`).
- **Cluster Execution Mode:** In production clusters (YARN, Kubernetes, Spark Standalone), a driver orchestrates multiple remote worker executors over distributed storage (HDFS/S3).
- **Portability:** All PySpark DataFrame transformations (`read.csv`, `filter`, `groupBy`, `agg`, `summary`) follow standard Spark SQL APIs and scale directly to clusters without changing analytical logic.
