import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error
from xgboost import XGBRegressor
from xgboost.callback import EarlyStopping

train_path = "data/train.csv"
test_path = "data/test.csv"

train_df = pd.read_csv(train_path)
test_df = pd.read_csv(test_path)

print("Train shape:", train_df.shape)
print("Test shape:", test_df.shape)


X = train_df.drop(columns=["id", "SMILES", "Tm"])
y = train_df["Tm"]

X_test = test_df.drop(columns=["id", "SMILES"])


X_train, X_val, y_train, y_val = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42
)


model = XGBRegressor(
    n_estimators=1000,
    learning_rate=0.03,
    max_depth=6,
    subsample=0.8,
    colsample_bytree=0.8,
    objective="reg:absoluteerror",
    random_state=42,
    n_jobs=-1
)

# -----------------------------
# 5. Train
# -----------------------------
model.fit(
    X_train,
    y_train,
    eval_set=[(X_val, y_val)],
    
)


val_preds = model.predict(X_val)
mae = mean_absolute_error(y_val, val_preds)

print(f"\nValidation MAE: {mae:.2f} K")

# -----------------------------
# 7. Train on Full Data
# -----------------------------
model.fit(X, y)

# -----------------------------
# 8. Predict Test
# -----------------------------
test_preds = model.predict(X_test)

# -----------------------------
# 9. Create Submission
# -----------------------------
submission = pd.DataFrame({
    "id": test_df["id"],
    "Tm": test_preds
})

submission.to_csv("submission.csv", index=False)
print("\nsubmission.csv created successfully ")
