import pandas as pd
import joblib
import os

from sklearn.preprocessing import StandardScaler
from sklearn.cluster import DBSCAN

# Load Dataset
df = pd.read_csv("data/Wholesale customers data.csv")

# Features
X = df.drop(columns=["Channel", "Region"])

# Scaling
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# DBSCAN Model
dbscan = DBSCAN(
    eps=1.5,
    min_samples=5
)

clusters = dbscan.fit_predict(X_scaled)

# Save scaler
os.makedirs("models", exist_ok=True)

joblib.dump(scaler, "models/scaler.pkl")

# Save clustered data
df["Cluster"] = clusters

df.to_csv(
    "models/clustered_data.csv",
    index=False
)

print("DBSCAN Completed Successfully!")