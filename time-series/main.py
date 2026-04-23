import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error

# -----------------------------
# 1. LOAD DATA
# -----------------------------
df = pd.read_csv("Time-series.csv")

# -----------------------------
# 2. CLEAN DATE
# -----------------------------
df["Date"] = pd.to_datetime(df["Date"])
df = df.sort_values("Date")

# -----------------------------
# 3. CLEAN NUMERIC COLUMNS
# -----------------------------
for col in ["Price", "Open", "High", "Low"]:
    df[col] = (
        df[col]
        .astype(str)
        .str.replace(",", "", regex=False)
    )
    df[col] = pd.to_numeric(df[col], errors="coerce")

# Volume cleanup
df["Vol."] = (
    df["Vol."]
    .astype(str)
    .str.replace("M", "", regex=False)
)
df["Vol."] = pd.to_numeric(df["Vol."], errors="coerce") * 1e6

df["Vol."] = df["Vol."].ffill()

# -----------------------------
# 4. RENAME FOR CLARITY
# -----------------------------
df.rename(columns={"Price": "Close", "Vol.": "Volume"}, inplace=True)

# -----------------------------
# 5. FEATURE ENGINEERING
# -----------------------------
df["Return"] = df["Close"].pct_change()

df["MA_10"] = df["Close"].rolling(10).mean()
df["MA_20"] = df["Close"].rolling(20).mean()

# Lag features (VERY IMPORTANT for ML)
df["Lag1"] = df["Close"].shift(1)
df["Lag2"] = df["Close"].shift(2)

# Target = next day's Close
df["Target"] = df["Close"].shift(-1)

# -----------------------------
# 6. DROP NaN
# -----------------------------
df = df.dropna()

# -----------------------------
# 7. FEATURES & TARGET
# -----------------------------
features = ["Open", "High", "Low", "Close", "Volume", "Return", "MA_10", "MA_20", "Lag1", "Lag2"]

X = df[features]
y = df["Target"]

# -----------------------------
# 8. TRAIN-TEST SPLIT (NO SHUFFLE)
# -----------------------------
split = int(len(df) * 0.8)

X_train, X_test = X.iloc[:split], X.iloc[split:]
y_train, y_test = y.iloc[:split], y.iloc[split:]

# -----------------------------
# 9. RANDOM FOREST MODEL
# -----------------------------
model = RandomForestRegressor(
    n_estimators=200,
    random_state=42
)

model.fit(X_train, y_train)

# -----------------------------
# 10. PREDICTIONS
# -----------------------------
y_pred = model.predict(X_test)

# -----------------------------
# 11. EVALUATION
# -----------------------------
mae = mean_absolute_error(y_test, y_pred)
rmse = np.sqrt(mean_squared_error(y_test, y_pred))

print("MAE:", mae)
print("RMSE:", rmse)

# -----------------------------
# 12. VISUALIZATION
# -----------------------------
plt.figure()
plt.plot(y_test.values, label="Actual Price")
plt.plot(y_pred, label="Predicted Price")
plt.title("Random Forest Stock Prediction")
plt.legend()
plt.show()