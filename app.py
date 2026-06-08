import streamlit as st
import pandas as pd
import joblib
import plotly.express as px

from sklearn.cluster import DBSCAN
from sklearn.decomposition import PCA

# Page Config
st.set_page_config(
    page_title="DBSCAN Clustering",
    layout="wide"
)

st.title("📊 DBSCAN Customer Segmentation")

# Load Data
df = pd.read_csv(
    "data/Wholesale customers data.csv"
)

X = df.drop(
    columns=["Channel", "Region"]
)

# Load Scaler
scaler = joblib.load(
    "models/scaler.pkl"
)

X_scaled = scaler.transform(X)

# DBSCAN
dbscan = DBSCAN(
    eps=1.5,
    min_samples=5
)

clusters = dbscan.fit_predict(X_scaled)

df["Cluster"] = clusters

# Dataset Preview
st.subheader("Dataset Preview")

st.dataframe(df.head())

# Cluster Distribution
st.subheader("Cluster Distribution")

cluster_counts = (
    df["Cluster"]
    .value_counts()
    .reset_index()
)

cluster_counts.columns = [
    "Cluster",
    "Count"
]

fig1 = px.bar(
    cluster_counts,
    x="Cluster",
    y="Count",
    color="Cluster"
)

st.plotly_chart(
    fig1,
    use_container_width=True
)

# PCA Visualization
st.subheader(
    "DBSCAN PCA Visualization"
)

pca = PCA(n_components=2)

pca_data = pca.fit_transform(
    X_scaled
)

pca_df = pd.DataFrame(
    pca_data,
    columns=["PCA1", "PCA2"]
)

pca_df["Cluster"] = clusters

fig2 = px.scatter(
    pca_df,
    x="PCA1",
    y="PCA2",
    color="Cluster"
)

st.plotly_chart(
    fig2,
    use_container_width=True
)

# Noise Points
st.subheader("Noise Detection")

noise_points = len(
    df[df["Cluster"] == -1]
)

st.metric(
    "Noise Points",
    noise_points
)

# Cluster Summary
st.subheader("Cluster Summary")

summary = (
    df.groupby("Cluster")
    .mean(numeric_only=True)
)

st.dataframe(summary)

# Download Data
csv = df.to_csv(index=False)

st.download_button(
    "Download Clustered Dataset",
    csv,
    "dbscan_clustered_data.csv",
    "text/csv"
)