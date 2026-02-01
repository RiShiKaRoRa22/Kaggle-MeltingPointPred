import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error
from xgboost import XGBRegressor
from xgboost.callback import EarlyStopping #why is this redundant??????

train_path = "data/train.csv"
test_path = "data/test.csv"

train_df = pd.read_csv(train_path)
test_df = pd.read_csv(test_path)

print("Train shape:", train_df.shape)
print("Test shape:", test_df.shape)


X = train_df.drop(columns=["id", "SMILES", "Tm"])
y = train_df["Tm"]

X_test = test_df.drop(columns=["id", "SMILES"])

# remove zero-variance columns
non_zero_cols = X.columns[X.var() > 0]
X = X[non_zero_cols]
X_test = X_test[non_zero_cols]

# Log transform target
y = np.log1p(train_df["Tm"])

X_train, X_val, y_train, y_val = train_test_split(
    X, y, test_size=0.2, random_state=42
)

model = XGBRegressor(
    n_estimators=1500,
    learning_rate=0.05,
    max_depth=8,
    min_child_weight=1,
    subsample=0.9,
    colsample_bytree=0.9,
    objective="reg:absoluteerror",
    random_state=42,
    n_jobs=-1
)

model.fit(X_train, y_train)

val_preds = np.expm1(model.predict(X_val))
y_val_true = np.expm1(y_val)

mae = mean_absolute_error(y_val_true, val_preds)
print(f"Validation MAE: {mae:.2f} K")


model.fit(X, y)

test_preds = model.predict(X_test)

submission = pd.DataFrame({
    "id": test_df["id"],
    "Tm": test_preds
})

submission.to_csv("submission.csv", index=False)
print("\nsubmission.csv created successfully ")
