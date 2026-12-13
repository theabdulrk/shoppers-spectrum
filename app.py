import joblib
import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Shopper Spectrum", page_icon="🛒")

@st.cache_resource
def load():
    return joblib.load("models/segmenter.joblib"), joblib.load("models/recommendations.joblib")

seg, recs = load()
page = st.sidebar.radio("Menu", ["Home", "Clustering", "Recommendation"])

if page == "Home":
    st.title("🛒 Shopper Spectrum")
    st.write("Customer segmentation (RFM + KMeans) and product recommendations "
             "(item-based collaborative filtering). Pick a module from the sidebar.")

elif page == "Clustering":
    st.title("Customer Segmentation")
    r = st.number_input("Recency (days since last purchase)", 0, value=30)
    f = st.number_input("Frequency (number of purchases)", 1, value=5)
    m = st.number_input("Monetary (total spend)", 0.0, value=1000.0)
    if st.button("Predict Cluster"):
        x = pd.DataFrame([[r, f, m]], columns=["Recency", "Frequency", "Monetary"])
        cluster = seg["kmeans"].predict(seg["scaler"].transform(np.log1p(x)))[0]
        st.success(f"This customer belongs to: **{seg['labels'][cluster]}**")

else:
    st.title("Product Recommender")
    query = st.text_input("Product name", "GREEN VINTAGE SPOT BEAKER").strip().upper()
    if st.button("Get Recommendations"):
        names = {p.upper(): p for p in recs}
        matches = [names[query]] if query in names else [p for u, p in names.items() if query and query in u]
        if not matches:
            st.error("Product not found. Try part of the name, e.g. LANTERN.")
        else:
            st.caption(f"Similar to: {matches[0]}")
            for i, p in enumerate(recs[matches[0]], 1):
                with st.container(border=True):
                    st.write(f"**{i}.** {p}")
