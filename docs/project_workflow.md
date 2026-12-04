# Project Workflow — AGRI-PULSE AI

## Step-by-Step Operational Workflow

1. **Dataset Preparation (`scripts/generate_sample_data.py` or CSV Upload)**
   - Generates `data/crop_recommendation.csv` (2,200 synthetic rows, 22 crops) and `data/sensor_data.csv` (36 simulated sensor readings), or ingests a user-uploaded CSV via the Streamlit Data Analysis page.

2. **Data Validation & Cleaning (`src/data_loader.py` & `src/preprocessing.py`)**
   - Verifies required columns (`N, P, K, temperature, humidity, ph, rainfall, label`).
   - Audits missing values, duplicate rows, non-numeric strings, and out-of-range measurements.
   - Normalizes crop labels and drops or median-imputes invalid records.

3. **Big Data Processing (`src/spark_processing.py`)**
   - Automatically configures Windows `PYSPARK_PYTHON` and compatible JDK 17/21 `JAVA_HOME`.
   - Creates a lightweight `SparkSession` (`local[2]`).
   - Loads CSV into a Spark DataFrame, displays schema and sample records, cleans/filters data, runs `groupBy("label").agg(...)`, categorizes soil pH bands, and exports `data/spark_crop_summary.csv`.

4. **Model Training & Evaluation (`src/model_training.py` / `scripts/train_model.py`)**
   - Splits cleaned features and crop labels into stratified 80% training and 20% testing subsets.
   - Fits `sklearn.naive_bayes.GaussianNB`.
   - Computes real accuracy, precision, recall, F1-score, confusion matrix, and classification report on the test split.
   - Saves the trained model (`models/naive_bayes_model.pkl`) and metrics (`models/model_metadata.json`).

5. **Intelligent Crop Prediction (`src/prediction.py`)**
   - Validates user-submitted soil and weather values against configured agronomic bounds.
   - Loads the persisted Joblib `GaussianNB` model.
   - Predicts the optimal crop, returns top probability candidates via `predict_proba`, and explains alignment using learned Gaussian class means (`theta_`).

6. **Simulated Sensor Monitoring (`src/monitoring.py`)**
   - Reads and appends locally generated **SIMULATED SENSOR DATA** readings across selectable field zones and weather scenarios.
   - Evaluates simple threshold status indicators and renders Plotly time-series charts.
   - Allows one-click forwarding of simulated readings into the Smart Crop Prediction form.
