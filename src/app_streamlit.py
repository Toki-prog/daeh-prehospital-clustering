from pathlib import Path
import pandas as pd
import plotly.express as px
import streamlit as st

st.set_page_config(
    page_title="DAEH Prehospital Clustering",
    layout="wide",
)

base_dir = Path(__file__).resolve().parent.parent
clusters_path = base_dir / 'data' / 'gold' / 'zone_clusters.parquet'
stats_path = base_dir / "reports" / "kruskal_wallis_validation.csv"

st.title("DAEH Prehospital Emergency Clustering (2024-2026)")
st.caption("Unsupervised segmentation of Dominican Republic emergency response zones")

if not clusters_path.exists():
    st.error("Run src/03_clustering_mlflow.py first to generate zone_clusters.parquet.")
    st.stop()

df = pd.read_parquet(clusters_path)
df['cluster_label'] = "Cluster " + df['cluster'].astype(str)

# Sidebar filters
selected_psaps = st.sidebar.multiselect(
    "Filter by PSAP",
    options=sorted(df['psap'].dropna().unique()),
    default=sorted(df['psap'].dropna().unique())
)
filtered_df = df[df['psap'].isin(selected_psaps)]

# KPIs
col1, col2, col3 = st.columns(3)
col1.metric("Total Zone", f"{len(filtered_df)}")
col2.metric("Total Events", f"{int(filtered_df['total_events'].sum()):,}")
col3.metric("Clusters Found", f"{filtered_df['cluster'].nunique()}")

# UMAP scatter plot
fig = px.scatter(
    filtered_df,
    x="umap_1",
    y="umap_2",
    color="cluster_label",
    size="total_events",
    hover_data=["zone", "psap", "total_events", "avg_duration_min", "dominant_event_type"],
    title="UMAP 2D Projection of Emergency Zones",
    template="plotly_dark",
)
st.plotly_chart(fig, use_container_width=True)

# Data table
st.subheader("Zone Details")
st.dataframe(
    filtered_df.sort_values("total_events", ascending=False),
    use_container_width=True,
)

# Statistical validation table
if stats_path.exists():
    st.subheader("Kruskal-Wallis Statistical Validation")
    st.dataframe(pd.read_csv(stats_path), use_container_width=True)