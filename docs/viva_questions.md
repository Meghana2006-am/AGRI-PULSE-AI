# Viva Questions & Answers — AGRI-PULSE AI

## 1. What is the main objective of AGRI-PULSE AI?
**Answer:** AGRI-PULSE AI analyzes soil macronutrients (`N, P, K`), soil `pH`, and climatic parameters (`temperature, humidity, rainfall`) using Apache Spark (PySpark) for structured data processing and a Gaussian Naive Bayes classifier to recommend suitable crops through an interactive Streamlit dashboard.

## 2. Why did you choose Gaussian Naive Bayes for crop recommendation?
**Answer:** Crop features like temperature, rainfall, pH, and NPK are continuous numeric variables. **Gaussian Naive Bayes** assumes each feature within a crop class follows a normal (Gaussian) distribution $\mathcal{N}(\mu, \sigma^2)$. It trains very fast, works well on multi-class tabular datasets (22 crops), outputs calibrated posterior probabilities (`predict_proba`), and is easy to interpret using learned class means (`theta_`).

## 3. What is the "naive" assumption in Naive Bayes?
**Answer:** It assumes that all input features are conditionally independent given the target crop label. Even when real agricultural parameters have mild correlations (such as humidity and rainfall), Naive Bayes often achieves strong classification accuracy with minimal computational overhead.

## 4. How does Gaussian Naive Bayes make a prediction mathematically?
**Answer:** Using Bayes' theorem:
$$P(C_k \mid x) \propto P(C_k) \prod_{i=1}^{n} \frac{1}{\sqrt{2\pi\sigma_{k,i}^2}} \exp\left(-\frac{(x_i - \mu_{k,i})^2}{2\sigma_{k,i}^2}\right)$$
For each crop class $C_k$, it multiplies the class prior $P(C_k)$ by the Gaussian likelihood of each feature value $x_i$, then picks the crop with the highest posterior probability.

## 5. Why use Apache Spark (PySpark) if the dataset fits in Pandas?
**Answer:** In real precision agriculture platforms, data comes from thousands of farms, weather stations, and IoT logs that grow beyond single-machine memory. Using PySpark demonstrates a scalable Big Data ETL pipeline (`spark.read.csv`, schema inference, Spark cleaning, `.filter()`, `.groupBy().agg()`, `.summary()`). Even though our project executes in local mode (`local[2]`), the same Spark DataFrame code scales to distributed clusters without rewriting the processing logic.

## 6. What is the difference between PySpark Local Mode (`local[2]`) and a Distributed Cluster?
**Answer:**
- **Local Mode (`local[2]`):** Runs both the Spark Driver and Executors inside a single local JVM using 2 threads on one laptop. No multi-node cluster or HDFS is running.
- **Distributed Cluster:** Uses a cluster manager (YARN, Kubernetes, or Standalone) to distribute partitions and tasks across multiple networked worker machines.

## 7. Why did you set `spark.sql.shuffle.partitions = 4` and `spark.driver.memory = 1g`?
**Answer:** By default, Spark creates 200 shuffle partitions, which creates unnecessary scheduling overhead on an 8 GB RAM laptop with moderate datasets. Setting `shuffle.partitions=4` and `driver.memory=1g` keeps execution fast and memory-safe on Windows laptops.

## 8. How does AGRI-PULSE AI handle missing values, duplicates, and invalid inputs?
**Answer:**
- **Dataset Level:** `src/data_loader.py` and `src/preprocessing.py` detect missing cells, coerce non-numeric strings, validate ranges, remove or median-impute missing rows, and drop duplicates. Spark also runs `dropna`, range `filter`, and `dropDuplicates`.
- **Prediction Input Level:** `validate_single_input()` verifies every user input is numeric, finite, and within configured physical bounds (e.g., pH between 0 and 14, humidity between 0 and 100%) before passing data to the model.

## 9. How are model evaluation metrics computed?
**Answer:** We split cleaned records into an 80% training set and a 20% stratified test set (`random_state=42`). All metrics—Accuracy, Weighted Precision, Weighted Recall, Weighted F1-Score, and the 22×22 Confusion Matrix—are dynamically computed on the unseen test split using `sklearn.metrics`, never hardcoded.

## 10. Why do we use Joblib to save the model?
**Answer:** Joblib efficiently serializes Scikit-learn models containing NumPy arrays (`theta_`, `var_`, `class_prior_`) to disk (`models/naive_bayes_model.pkl`), allowing the prediction module and Streamlit dashboard to load the trained model instantly without retraining on every query.

## 11. Is the Real-Time Monitoring module connected to physical hardware sensors?
**Answer:** No. It is clearly labeled as **SIMULATED SENSOR DATA** generated locally (`src/monitoring.py` and `data/sensor_data.csv`) using a stochastic mean-reverting drift model across selectable field zones and weather scenarios.

## 12. How could this project be extended for real-world deployment?
**Answer:** By connecting ESP32/LoRaWAN soil NPK and weather sensors via an MQTT broker or REST API, storing streaming telemetry in cloud storage/Kafka, running Spark Structured Streaming on a multi-node cluster, and adding regional soil-type and crop-price datasets.
