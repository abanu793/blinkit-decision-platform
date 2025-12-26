import pandas as pd
import numpy as np
from sqlalchemy import create_engine
from sklearn.metrics import roc_auc_score
import lightgbm as lgb
import joblib

# -----------------------------
# DB CONNECTION
# -----------------------------
DB_URI = "mysql+pymysql://root:aira@localhost/blinkit_db"
engine = create_engine(DB_URI)

# -----------------------------
# LOAD BASE DATA
# -----------------------------
query = """
SELECT order_id, order_date
FROM orders
LIMIT 1061
"""
df = pd.read_sql(query, engine)

df["order_date"] = pd.to_datetime(df["order_date"])

# -----------------------------
# BASIC TIME FEATURES
# -----------------------------
df["order_hour"] = df["order_date"].dt.hour
df["order_dayofweek"] = df["order_date"].dt.dayofweek
df["is_peak_hour"] = (
    df["order_hour"].between(12, 14) | df["order_hour"].between(18, 21)
).astype(int)

# -----------------------------
# SYNTHETIC OPERATIONAL FEATURES
# -----------------------------
np.random.seed(42)

df["distance_km"] = np.round(np.random.uniform(0.5, 10, len(df)), 2)

df["traffic_index"] = np.clip(
    2
    + df["is_peak_hour"] * np.random.randint(3, 6, len(df))
    + np.random.randint(0, 4, len(df)),
    1,
    10,
)

df["orders_last_15min"] = np.clip(np.random.poisson(8 + df["traffic_index"]), 0, 40)

df["active_riders_nearby"] = np.clip(
    10 - (df["traffic_index"] // 2) - np.random.randint(0, 3, len(df)), 0, 10
)

df["rain_flag"] = np.random.binomial(1, 0.15, len(df))

df["estimated_travel_time_min"] = (
    df["distance_km"] * (2.8 + df["traffic_index"] / 3)
).round(1)

# -----------------------------
# SYNTHETIC TARGET (REALISTIC)
# -----------------------------
risk_score = (
    0.30 * df["distance_km"]
    + 0.45 * df["traffic_index"]
    + 0.35 * df["orders_last_15min"]
    - 0.60 * df["active_riders_nearby"]
    + 0.40 * df["rain_flag"]
    + 0.30 * df["is_peak_hour"]
)

risk_score = (risk_score - risk_score.min()) / (risk_score.max() - risk_score.min())

df["is_late_synthetic"] = (risk_score > 0.55).astype(int)

# LINE 1 — add noise (removes perfect rules)
df.loc[np.random.rand(len(df)) < 0.08, "is_late_synthetic"] ^= 1

# -----------------------------
# TIME-BASED SPLIT
# -----------------------------
split_date = df["order_date"].quantile(0.8)

train_df = df[df["order_date"] <= split_date]
test_df = df[df["order_date"] > split_date]

features = [
    "order_hour",
    "order_dayofweek",
    "is_peak_hour",
    "distance_km",
    "traffic_index",
    "orders_last_15min",
    "active_riders_nearby",
    "estimated_travel_time_min",
    "rain_flag",
]

X_train = train_df[features]
y_train = train_df["is_late_synthetic"]

X_test = test_df[features]
y_test = test_df["is_late_synthetic"]

# -----------------------------
# LIGHTGBM MODEL (CLEAN)
# -----------------------------
model = lgb.LGBMClassifier(
    n_estimators=500,
    learning_rate=0.05,
    max_depth=7,
    subsample=0.85,
    colsample_bytree=0.85,
    min_gain_to_split=0.01,
    verbosity=-1,
    random_state=42,
)

model.fit(X_train, y_train)

# -----------------------------
# EVALUATION
# -----------------------------
y_pred = model.predict_proba(X_test)[:, 1]
auc = roc_auc_score(y_test, y_pred)

print("Training completed (Synthetic System)")
print(f"ROC AUC: {auc:.4f}")

# -----------------------------
# SAVE MODEL
# -----------------------------
joblib.dump(
    model,
    "C:\\Users\\abanu\\Documents\\blinkit-ai-platform\\src\\ml\\models\\delay_model_final.pkl",
)
print("Model saved as delay_model_final.pkl")
