
# config.py
"""
Central configuration for LFB analysis.
All parameters in one place — change here, not in code.
"""

# ─────────────────── DATA ───────────────────
DATA_PATH = '/content/drive/MyDrive/Dataset/LFB_2019_22(LFB_2019_22).csv'
BOROUGH = 'HAMMERSMITH AND FULHAM'
ENCODING = 'latin-1'

# ─────────────────── PREPROCESSING ───────────────────
OUTLIER_IQR_MULTIPLIER = 1.5
TARGET_COLUMN = 'FirstPumpArriving_AttendanceTime'
MAX_MISSING_PCT = 0.70

# ─────────────────── MODELS ───────────────────
RANDOM_STATE = 42
TEST_SIZE = 0.2
RANDOM_INIT = 10

# Q1: Resource Pre-positioning (Decision Tree)
Q1_DT_CONFIG = {
    'max_depth': 5,
    'min_samples_leaf': 20,
    'class_weight': 'balanced',
    'random_state': RANDOM_STATE,
}

# Q1: Resource Pre-positioning (Logistic Regression)
Q1_LR_CONFIG = {
    'class_weight': 'balanced',
    'max_iter': 1000,
    'random_state': RANDOM_STATE,
}

# Q2: AFA Prevention ROI (Decision Tree)
Q2_DT_CONFIG = {
    'max_depth': 5,
    'min_samples_leaf': 20,
    'class_weight': 'balanced',
    'random_state': RANDOM_STATE,
}

# Q2: AFA Prevention ROI (Logistic Regression)
Q2_LR_CONFIG = {
    'class_weight': 'balanced',
    'max_iter': 1000,
    'random_state': RANDOM_STATE,
}

# Q3: Temporal-Spatial Hotspots (K-Means)
Q3_OPTIMAL_K = 4
Q3_KMEANS_CONFIG = {
    'n_clusters': Q3_OPTIMAL_K,
    'n_init': RANDOM_INIT,
    'random_state': RANDOM_STATE,
}

# ─────────────────── AFA COST ANALYSIS ───────────────────
COST_PER_PUMP_HOUR = 333
RETROFIT_COST_DWELLING = 800
RETROFIT_COST_COMMERCIAL = 1200
ANNUAL_MAINTENANCE = 50
YEARS_OF_DATA = 4

# ─────────────────── VISUALIZATION ───────────────────
DARK_THEME = True
DPI = 300
FONT_SIZE = 11
FIGURE_SIZE = (14, 8)

# ─────────────────── OUTPUT ───────────────────
OUTPUT_DIR = '/content/lfb-incident-analysis/reports/'
SAVE_CHARTS = True
SAVE_DATA = True
VERBOSE = True

# ─────────────────── TESTING ───────────────────
TEST_DATA_PATH = '/content/lfb-incident-analysis/tests/test_data.csv'
TEST_SAMPLE_SIZE = 1000
