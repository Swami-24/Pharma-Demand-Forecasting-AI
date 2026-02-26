import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
import joblib
import os

# Load data
data = pd.read_csv("data/raw_data.csv")

# Features & target
X = data[["price", "stock", "expiry_days"]]
y = data["units_sold"]

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Train model
model = RandomForestRegressor(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

# Ensure models folder exists
os.makedirs("models", exist_ok=True)

# Save model
joblib.dump(model, "models/demand_forecast_model.pkl")

print("✅ Model trained and saved successfully")