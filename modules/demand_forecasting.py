
import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.model_selection import train_test_split
import joblib
import os

# 1. Load sales data
sales = pd.read_csv("data/sales.csv")
sales["date"] = pd.to_datetime(sales["date"])

sales = sales.sort_values(["product_id", "date"])

# 2. Create date-based features
sales["day"] = sales["date"].dt.day
sales["month"] = sales["date"].dt.month
sales["day_of_week"] = sales["date"].dt.dayofweek

# 3. Create historical demand features
sales["lag_1"] = sales.groupby("product_id")["units_sold"].shift(1)
sales["lag_7"] = sales.groupby("product_id")["units_sold"].shift(7)

sales["rolling_mean_7"] = (
    sales.groupby("product_id")["units_sold"]
    .transform(lambda x: x.shift(1).rolling(7).mean())
)

# Remove rows without enough historical data
sales = sales.dropna().copy()

# 4. Select model features and target
features = [
    "product_id",
    "day",
    "month",
    "day_of_week",
    "lag_1",
    "lag_7",
    "rolling_mean_7"
]

X = sales[features]
y = sales["units_sold"]

# 5. Split data chronologically
split_date = sales["date"].quantile(0.8)

X_train = X[sales["date"] <= split_date]
X_test = X[sales["date"] > split_date]

y_train = y[sales["date"] <= split_date]
y_test = y[sales["date"] > split_date]

# 6. Train Random Forest
model = RandomForestRegressor(
    n_estimators=100,
    random_state=42
)

model.fit(X_train, y_train)

# 7. Evaluate model
predictions = model.predict(X_test)

mae = mean_absolute_error(y_test, predictions)
rmse = np.sqrt(mean_squared_error(y_test, predictions))

print("\nDEMAND FORECASTING RESULTS")
print("--------------------------")
print("Mean Absolute Error:", round(mae, 2))
print("Root Mean Squared Error:", round(rmse, 2))

# 8. Save trained model
os.makedirs("models", exist_ok=True)

joblib.dump(model, "models/demand_model.pkl")

print("\nModel saved successfully!")
