"""Central configuration, paths, validation rules, and agronomic profiles for AGRI-PULSE AI."""

from pathlib import Path

# Project paths resolved dynamically relative to repository root
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
MODELS_DIR = BASE_DIR / "models"
DOCS_DIR = BASE_DIR / "docs"

DEFAULT_DATASET_PATH = DATA_DIR / "crop_recommendation.csv"
SENSOR_DATA_PATH = DATA_DIR / "sensor_data.csv"
SPARK_OUTPUT_PATH = DATA_DIR / "spark_crop_summary.csv"
MODEL_PATH = MODELS_DIR / "naive_bayes_model.pkl"
MODEL_METADATA_PATH = MODELS_DIR / "model_metadata.json"

PROJECT_NAME = "AGRI-PULSE AI"
OFFICIAL_PROJECT_TITLE = (
    "AGRICULTURE REAL-TIME DATA ANALYSIS USING A NAIVE BAYES CLASSIFIER "
    "AND BIG DATA TOOLS"
)

DATASET_SOURCE_LABEL = (
    "Synthetic Demonstration Dataset (2,200 records across 22 crop categories) "
    "generated locally via scripts/generate_sample_data.py"
)

FEATURE_COLUMNS = ["N", "P", "K", "temperature", "humidity", "ph", "rainfall"]
TARGET_COLUMN = "label"
REQUIRED_COLUMNS = FEATURE_COLUMNS + [TARGET_COLUMN]

# Agricultural parameter specifications: limits, units, defaults, and descriptions
FEATURE_SPECS = {
    "N": {
        "display_name": "Nitrogen (N)",
        "unit": "kg/ha",
        "min": 0.0,
        "max": 200.0,
        "default": 50.0,
        "step": 1.0,
        "help": "Ratio of Nitrogen content in soil (0 to 200 kg/ha).",
    },
    "P": {
        "display_name": "Phosphorus (P)",
        "unit": "kg/ha",
        "min": 0.0,
        "max": 200.0,
        "default": 50.0,
        "step": 1.0,
        "help": "Ratio of Phosphorus content in soil (0 to 200 kg/ha).",
    },
    "K": {
        "display_name": "Potassium (K)",
        "unit": "kg/ha",
        "min": 0.0,
        "max": 250.0,
        "default": 45.0,
        "step": 1.0,
        "help": "Ratio of Potassium content in soil (0 to 250 kg/ha).",
    },
    "temperature": {
        "display_name": "Temperature",
        "unit": "°C",
        "min": -5.0,
        "max": 55.0,
        "default": 25.0,
        "step": 0.5,
        "help": "Ambient temperature in degrees Celsius (-5 to 55 °C).",
    },
    "humidity": {
        "display_name": "Relative Humidity",
        "unit": "%",
        "min": 0.0,
        "max": 100.0,
        "default": 70.0,
        "step": 0.5,
        "help": "Relative atmospheric humidity percentage (0 to 100%).",
    },
    "ph": {
        "display_name": "Soil pH",
        "unit": "pH",
        "min": 0.0,
        "max": 14.0,
        "default": 6.5,
        "step": 0.1,
        "help": "Soil pH acidity/alkalinity value (0.0 to 14.0).",
    },
    "rainfall": {
        "display_name": "Rainfall",
        "unit": "mm",
        "min": 0.0,
        "max": 600.0,
        "default": 110.0,
        "step": 1.0,
        "help": "Seasonal rainfall in millimeters (0 to 600 mm).",
    },
}

# Theme palette (Agriculture green, crisp white, earthy neutrals)
THEME_COLORS = {
    "primary": "#2E7D32",
    "primary_dark": "#1B5E20",
    "primary_light": "#66BB6A",
    "accent_earth": "#8D6E63",
    "accent_sand": "#D4A373",
    "accent_teal": "#00897B",
    "bg_light": "#F8FAF6",
    "card_bg": "#FFFFFF",
    "text_dark": "#1B2A1E",
    "text_muted": "#546E5A",
    "chart_palette": [
        "#2E7D32",
        "#66BB6A",
        "#00897B",
        "#8D6E63",
        "#D4A373",
        "#43A047",
        "#558B2F",
        "#9E9D24",
        "#00695C",
        "#A1887F",
    ],
}

# Agronomic crop profiles used ONLY for:
#   1) Generating realistic synthetic demonstration data (scripts/generate_sample_data.py)
#   2) Displaying human-readable farming advice AFTER GaussianNB predicts a crop
# Note: Never used for hardcoded prediction decisions.
CROP_PROFILES = {
    "rice": {
        "N": (80, 11), "P": (48, 7), "K": (40, 5),
        "temperature": (23.7, 2.0), "humidity": (82.3, 3.0),
        "ph": (6.4, 0.5), "rainfall": (236.0, 32.0),
        "season": "Kharif (Monsoon)",
        "advice": "Thrives in warm, humid conditions with high water availability and clayey/loamy soil.",
    },
    "maize": {
        "N": (78, 12), "P": (48, 7), "K": (20, 4),
        "temperature": (22.4, 2.5), "humidity": (65.0, 5.5),
        "ph": (6.2, 0.45), "rainfall": (84.8, 15.0),
        "season": "Kharif / Zaid",
        "advice": "Prefers well-drained fertile loamy soil with moderate rainfall and warm sunlight.",
    },
    "chickpea": {
        "N": (40, 10), "P": (68, 8), "K": (80, 7),
        "temperature": (18.9, 2.1), "humidity": (16.9, 2.5),
        "ph": (7.3, 0.5), "rainfall": (80.0, 12.0),
        "season": "Rabi (Winter)",
        "advice": "Cool-season legume suited to low-humidity climates and neutral to mildly alkaline soils.",
    },
    "kidneybeans": {
        "N": (21, 8), "P": (68, 7), "K": (20, 4),
        "temperature": (20.1, 2.2), "humidity": (21.6, 3.0),
        "ph": (5.7, 0.35), "rainfall": (105.9, 18.0),
        "season": "Kharif / Hill Regions",
        "advice": "Grows best in cool to moderate temperatures, well-drained acidic soil, and steady moisture.",
    },
    "pigeonpeas": {
        "N": (21, 8), "P": (68, 7), "K": (20, 4),
        "temperature": (27.7, 3.5), "humidity": (48.0, 8.0),
        "ph": (5.8, 0.65), "rainfall": (149.5, 28.0),
        "season": "Kharif",
        "advice": "Drought-tolerant pulse crop suited to warm tropical regions with moderate-to-high rainfall.",
    },
    "mothbeans": {
        "N": (21, 8), "P": (48, 7), "K": (20, 4),
        "temperature": (28.2, 2.5), "humidity": (53.2, 6.0),
        "ph": (6.8, 0.9), "rainfall": (51.2, 12.0),
        "season": "Kharif (Arid/Semi-Arid)",
        "advice": "Highly drought-resistant arid legume that performs well under warm temperatures and low rainfall.",
    },
    "mungbean": {
        "N": (21, 8), "P": (48, 7), "K": (20, 4),
        "temperature": (28.5, 1.5), "humidity": (85.5, 3.5),
        "ph": (6.7, 0.35), "rainfall": (48.4, 8.0),
        "season": "Kharif / Summer",
        "advice": "Short-duration pulse crop suited to warm, humid weather with light, well-drained soils.",
    },
    "blackgram": {
        "N": (40, 10), "P": (68, 7), "K": (19, 4),
        "temperature": (29.9, 2.2), "humidity": (65.1, 4.0),
        "ph": (7.1, 0.45), "rainfall": (67.9, 9.0),
        "season": "Kharif / Summer",
        "advice": "Warm-weather pulse preferring neutral soils, moderate humidity, and light-to-moderate rain.",
    },
    "lentil": {
        "N": (19, 7), "P": (68, 7), "K": (19, 4),
        "temperature": (24.5, 2.8), "humidity": (64.8, 4.0),
        "ph": (6.9, 0.45), "rainfall": (45.7, 8.0),
        "season": "Rabi",
        "advice": "Requires modest nitrogen (nitrogen-fixing legume), neutral pH, and low seasonal rainfall.",
    },
    "pomegranate": {
        "N": (19, 7), "P": (19, 6), "K": (40, 5),
        "temperature": (21.8, 2.2), "humidity": (90.1, 3.0),
        "ph": (6.4, 0.5), "rainfall": (107.5, 11.0),
        "season": "Perennial (Semi-Arid)",
        "advice": "Thrives in well-drained soil with moderate pH and balanced potassium for fruit quality.",
    },
    "banana": {
        "N": (100, 10), "P": (82, 7), "K": (50, 5),
        "temperature": (27.4, 1.5), "humidity": (80.4, 3.0),
        "ph": (6.0, 0.35), "rainfall": (104.6, 12.0),
        "season": "Year-round (Tropical)",
        "advice": "Heavy nutrient feeder requiring high nitrogen/potassium, warm climate, and humid conditions.",
    },
    "mango": {
        "N": (20, 8), "P": (27, 6), "K": (30, 5),
        "temperature": (31.2, 2.5), "humidity": (50.2, 4.5),
        "ph": (5.8, 0.55), "rainfall": (94.7, 10.0),
        "season": "Perennial (Tropical/Subtropical)",
        "advice": "Prefers warm tropical temperatures, moderate rainfall, and slightly acidic deep soils.",
    },
    "grapes": {
        "N": (23, 8), "P": (132, 7), "K": (200, 6),
        "temperature": (23.8, 4.5), "humidity": (81.9, 3.0),
        "ph": (6.0, 0.35), "rainfall": (69.6, 8.0),
        "season": "Perennial",
        "advice": "Requires high phosphorus and potassium levels, moderate humidity, and well-drained soil.",
    },
    "watermelon": {
        "N": (99, 10), "P": (17, 6), "K": (50, 5),
        "temperature": (25.6, 1.4), "humidity": (85.2, 3.0),
        "ph": (6.5, 0.3), "rainfall": (50.8, 8.0),
        "season": "Zaid (Summer)",
        "advice": "Warm-season cucurbit growing best in sandy loam soil with high nitrogen and warm sun.",
    },
    "muskmelon": {
        "N": (100, 10), "P": (18, 6), "K": (50, 5),
        "temperature": (28.7, 1.5), "humidity": (92.3, 2.5),
        "ph": (6.4, 0.3), "rainfall": (24.7, 5.0),
        "season": "Zaid (Summer)",
        "advice": "Requires hot, humid conditions with minimal rainfall and fertile sandy-loam soil.",
    },
    "apple": {
        "N": (21, 8), "P": (134, 7), "K": (200, 6),
        "temperature": (22.6, 1.8), "humidity": (92.3, 2.5),
        "ph": (5.9, 0.35), "rainfall": (112.7, 10.0),
        "season": "Temperate Perennial",
        "advice": "High-phosphorus and high-potassium orchard crop thriving in cool-temperate regions.",
    },
    "orange": {
        "N": (20, 8), "P": (17, 6), "K": (10, 3),
        "temperature": (22.8, 3.5), "humidity": (92.2, 2.5),
        "ph": (7.0, 0.5), "rainfall": (110.5, 10.0),
        "season": "Perennial (Citrus)",
        "advice": "Citrus crop thriving in neutral soil pH, high humidity, and consistent moderate moisture.",
    },
    "papaya": {
        "N": (50, 10), "P": (59, 7), "K": (50, 5),
        "temperature": (33.7, 3.8), "humidity": (92.4, 2.5),
        "ph": (6.7, 0.3), "rainfall": (142.6, 40.0),
        "season": "Year-round (Tropical)",
        "advice": "Fast-growing tropical fruit preferring warm temperatures, high humidity, and good drainage.",
    },
    "coconut": {
        "N": (22, 8), "P": (17, 6), "K": (30, 5),
        "temperature": (27.4, 1.6), "humidity": (94.8, 2.5),
        "ph": (6.0, 0.35), "rainfall": (175.7, 28.0),
        "season": "Coastal Perennial",
        "advice": "Coastal palm requiring very high humidity, abundant rainfall, and warm temperatures.",
    },
    "cotton": {
        "N": (118, 11), "P": (46, 7), "K": (20, 4),
        "temperature": (24.0, 1.5), "humidity": (79.8, 3.0),
        "ph": (6.9, 0.55), "rainfall": (80.4, 12.0),
        "season": "Kharif",
        "advice": "High-nitrogen fiber crop best suited to black/alluvial soil, warm weather, and moderate rain.",
    },
    "jute": {
        "N": (78, 10), "P": (47, 7), "K": (40, 5),
        "temperature": (25.0, 1.4), "humidity": (79.6, 4.0),
        "ph": (6.7, 0.4), "rainfall": (174.8, 18.0),
        "season": "Kharif (Humid Delta)",
        "advice": "Fiber crop thriving in warm, humid alluvial plains with high seasonal rainfall.",
    },
    "coffee": {
        "N": (101, 10), "P": (29, 6), "K": (30, 4),
        "temperature": (25.5, 1.5), "humidity": (58.9, 4.0),
        "ph": (6.8, 0.4), "rainfall": (158.1, 22.0),
        "season": "Perennial (Highland Tropical)",
        "advice": "Requires high nitrogen, mildly acidic-to-neutral soil, moderate humidity, and high rainfall.",
    },
}
