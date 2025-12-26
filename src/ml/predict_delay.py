# predict_delay.py
import pandas as pd
import joblib
import os

# ===============================
# 1️. Configuration
# ===============================
MODEL_PATH = os.path.join("models", "delay_model_train_final.pkl")

# Default feature values for missing columns
DEFAULT_FEATURE_VALUES = {
    "order_dayofweek": 0,
    "order_hour": 12,
    "is_peak_hour": 0,
    "distance_km": 5.0,
    "traffic_index": 1.0,
    "orders_last_15min": 10,
    "active_riders_nearby": 5,
    "estimated_travel_time_min": 20,
    "rain_flag": 0,
}

# ===============================
# 2️. Load model
# ===============================
model = joblib.load(MODEL_PATH)

# ===============================
# 3️. Prepare input data
# ===============================
# Example: predict a single order manually
df = pd.DataFrame(
    [
        {
            "order_dayofweek": 2,
            "is_peak_hour": 1,
            "distance_km": 3.2,
            # other features can be omitted; defaults will fill them
        }
    ]
)

# Fill missing features with default values
for feature, value in DEFAULT_FEATURE_VALUES.items():
    if feature not in df.columns:
        df[feature] = value

# Ensure model feature order
MODEL_FEATURES = model.feature_name_
missing = [f for f in MODEL_FEATURES if f not in df.columns]
if missing:
    raise ValueError(f" Missing model features even after defaults: {missing}")

df = df[MODEL_FEATURES]

# ===============================
# 4️. Make predictions
# ===============================
preds = model.predict(df)
probs = model.predict_proba(df)[:, 1]  # probability of delay

# ===============================
# 5️. Output results
# ===============================
df["predicted_delay"] = preds
df["delay_probability"] = probs

print("Predictions complete")
print(df)
