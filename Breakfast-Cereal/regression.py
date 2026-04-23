import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error

# Data
X = np.array([[1], [2], [3]])
y = np.array([2, 4, 5])

# Model
model = LinearRegression()
model.fit(X, y)

# Results
print("Intercept:", model.intercept_)
print("Slope:", model.coef_[0])

# Prediction
y_pred = model.predict(X)
print("Predictions:", y_pred)

# MSE calculation
mse = mean_squared_error(y, y_pred)

# print("Predictions:", y_pred)
print("MSE:", mse)