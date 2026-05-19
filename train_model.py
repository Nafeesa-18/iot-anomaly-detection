import pandas as pd
from sklearn.ensemble import IsolationForest
import joblib
import os

# File path
file_path = "data/sensor_data.csv"

# Check if file exists
if not os.path.exists(file_path):
    print("CSV file not found!")
    exit()

# Load dataset
data = pd.read_csv(file_path)

# Check if data is empty
if data.empty:
    print("CSV file is empty!")
    exit()

# Create model
model = IsolationForest(
    contamination=0.05,
    random_state=42
)

# Train model
model.fit(data)

# Create models folder if missing
if not os.path.exists("models"):
    os.makedirs("models")

# Save model
joblib.dump(
    model,
    "models/anomaly_model.pkl"
)

print("Model Trained Successfully")
