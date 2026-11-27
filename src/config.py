from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

RAW_FILE = ROOT / 'data' / 'raw' / 'household_power_consumption.txt'
HOURLY_FILE = ROOT / 'data' / 'processed' / 'hourly.csv'
PRED_FILE = ROOT / 'outputs' / 'predictions.csv'
METRICS_FILE = ROOT / 'outputs' / 'metrics.json'
EDA_FILE = ROOT / 'outputs' / 'eda_summary.json'
EVENTS_FILE = ROOT / 'outputs' / 'events.csv'
MODEL_FILE = ROOT / 'models' / 'xgb_model.json'
FIG_DIR = ROOT / 'outputs' / 'figures'

# Time-based split. Never shuffle a time series.
TRAIN_END = '2009-12-31 23:00'
VAL_START = '2010-01-01 00:00'
VAL_END = '2010-03-31 23:00'
TEST_START = '2010-04-01 00:00'

# Impact assumptions (all can be changed in the dashboard)
EMISSION_FACTOR = 0.675    # kg CO2 per kWh: CEA v22.0, FY2025-26 weighted average (verify in Part 7)
TARIFF = 8.0               # INR per kWh. ASSUMPTION, label it as one
PEAK_PREMIUM = 2.0         # extra INR per kWh in peak hours under a time-of-use tariff. ASSUMPTION
Z_THRESHOLD = 3.0          # anomaly threshold in standard deviations
SHIFTABLE_SHARE = 0.20     # share of flexible peak load assumed movable. ASSUMPTION
PREVENTABLE_SHARE = 0.50   # share of anomaly excess assumed avoidable with alerts. ASSUMPTION