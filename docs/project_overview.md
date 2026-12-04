# AGRI-PULSE AI — Project Overview

**Official Project Title:**  
**AGRICULTURE REAL-TIME DATA ANALYSIS USING A NAIVE BAYES CLASSIFIER AND BIG DATA TOOLS**

## 1. Introduction
AGRI-PULSE AI is a B.Tech CSE (AI & ML) mini project demonstrating how Big Data processing (Apache Spark / PySpark) and probabilistic machine learning (Gaussian Naive Bayes) can work together in a practical, locally executable precision-agriculture web application.

## 2. Problem Statement
Farmers and agriculture students frequently rely on heuristic rules or regional traditions when choosing crops, overlooking complex multi-factor interactions among soil macronutrients (Nitrogen, Phosphorus, Potassium), soil pH, ambient temperature, relative humidity, and seasonal rainfall. Poor crop-soil matching reduces yield potential and wastes fertilizer and water.

## 3. Objectives
- Build an automated CSV ingestion and data-quality validation pipeline (`N, P, K, temperature, humidity, ph, rainfall, label`).
- Process and aggregate agricultural data using genuine **Apache Spark (PySpark)** DataFrame operations configured for lightweight local execution (`local[2]`, 8 GB RAM friendly).
- Train and evaluate a **Gaussian Naive Bayes** crop classifier using Scikit-learn and persist it with Joblib.
- Provide an intuitive **Streamlit** dashboard for interactive crop prediction, Big Data visualizations, model metrics inspection, and **simulated sensor telemetry monitoring**.

## 4. Honest Academic Scope
- **Dataset:** Uses a locally generated **synthetic demonstration dataset** (2,200 records across 22 crop categories) modeled on standard agronomic parameter ranges, clearly labeled as synthetic. Users can also upload any custom CSV following the required schema.
- **Monitoring:** Displays **SIMULATED SENSOR DATA** generated locally (`src/monitoring.py`) with zero physical IoT hardware or external paid APIs.
- **Big Data Execution:** Runs PySpark in **local mode (`local[2]`)** on a single JVM rather than a distributed multi-node cluster.
