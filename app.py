import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import joblib

from streamlit_autorefresh import st_autorefresh

# Auto refresh every 2 seconds
st_autorefresh(interval=2000)

# Page settings
st.set_page_config(
    page_title="IoT Anomaly Detection",
    layout="wide"
)

# Load model
model = joblib.load(
    "models/anomaly_model.pkl"
)

# Load sensor data
data = pd.read_csv(
    "data/sensor_data.csv"
)

# Predict anomalies
predictions = model.predict(data)

# Add predictions
data["Anomaly"] = predictions

# Filter anomalies
anomalies = data[
    data["Anomaly"] == -1
]

# Title
st.title(
    "IoT Sensor Anomaly Detection Dashboard"
)

# Metrics
col1, col2, col3 = st.columns(3)

col1.metric(
    "Total Records",
    len(data)
)

col2.metric(
    "Anomalies",
    len(anomalies)
)

col3.metric(
    "Normal",
    len(data) - len(anomalies)
)

# Alert
if len(anomalies) > 0:
    st.error("Anomalies Detected!")
else:
    st.success("System Normal")

# Data table
st.subheader("Sensor Data")
st.dataframe(data.tail(20))

# Anomaly table
st.subheader("Detected Anomalies")
st.dataframe(anomalies)

# Temperature Graph
st.subheader("Temperature Graph")

try:
    # Convert temperature column to numeric
    data["temperature"] = pd.to_numeric(
        data["temperature"],
        errors="coerce"
    )

    # Remove empty values
    data = data.dropna()

    # Create figure
    fig, ax = plt.subplots(figsize=(10, 5))

    # Plot temperature line
    ax.plot(
        data["temperature"].values
    )

    # Labels
    ax.set_title("Temperature Sensor Data")
    ax.set_xlabel("Records")
    ax.set_ylabel("Temperature")

    # Show graph
    st.pyplot(fig)

except Exception as e:
    st.error(f"Graph Error: {e}")