import lightgbm as lgb
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error
import numpy as np
import pandas as pd
from lightgbm import early_stopping, log_evaluation


train_path = "data/train.csv"
test_path = "data/test.csv"

train_df = pd.read_csv(train_path)
test_df = pd.read_csv(test_path)

X = train_df.drop(columns=["id", "SMILES", "Tm"])
X_test = test_df.drop(columns=["id", "SMILES"])

y = train_df["Tm"]   # <-- USE RAW TARGET, no log for now

# -----------------------------
# Train / Val split
# -----------------------------
X_train, X_val, y_train, y_val = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# -----------------------------
# LightGBM Dataset
# -----------------------------
train_set = lgb.Dataset(X_train, y_train)
val_set = lgb.Dataset(X_val, y_val, reference=train_set)

# -----------------------------
# Parameters (Chemistry-Optimized)
# -----------------------------
params = {
    "objective": "regression_l1",   # MAE
    "metric": "mae",
    "learning_rate": 0.03,
    "num_leaves": 64,
    "max_depth": -1,
    "min_data_in_leaf": 10,
    "feature_fraction": 0.9,
    "bagging_fraction": 0.9,
    "bagging_freq": 1,
    "verbosity": -1,
    "seed": 42
}

# -----------------------------
# Train with Early Stopping (WORKS HERE)
# -----------------------------
model = lgb.train(
    params,
    train_set,
    num_boost_round=3000,
    valid_sets=[val_set],
    callbacks=[
        early_stopping(stopping_rounds=100),
        log_evaluation(period=100)
    ]
)


# -----------------------------
# Validate
# -----------------------------
val_preds = model.predict(X_val, num_iteration=model.best_iteration)
mae = mean_absolute_error(y_val, val_preds)

print(f"\nValidation MAE: {mae:.2f} K")

# -----------------------------
# Train Full + Predict Test
# -----------------------------
full_set = lgb.Dataset(X, y)
final_model = lgb.train(
    params,
    full_set,
    num_boost_round=model.best_iteration
)

test_preds = final_model.predict(X_test)

submission = pd.DataFrame({
    "id": test_df["id"],
    "Tm": test_preds
})

submission.to_csv("submission.csv", index=False)
print("\nsubmission.csv created successfully ✅")
