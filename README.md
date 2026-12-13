# 🛒 Shopper Spectrum
Customer segmentation and product recommendations for e-commerce.

## Problem
Use online retail transactions (Dec 2022 – Dec 2023) to group customers by buying behaviour and suggest related products.

## Features
- RFM analysis (Recency, Frequency, Monetary) with KMeans segmentation
- Item-based collaborative filtering using cosine similarity
- Streamlit app for segment prediction and top-5 recommendations

## Workflow
1. **Cleaning:** removed missing CustomerID, cancelled invoices, non-positive quantity/price and duplicates (541,909 → 392,692 rows)
2. **EDA:** countries, top products, monthly trend, monetary distributions
3. **Features:** RFM, log transform, StandardScaler
4. **Clustering:** elbow, silhouette; compared KMeans, Hierarchical, DBSCAN
5. **Recommender:** binary customer–product matrix, cosine similarity

## Results (KMeans, k=4, silhouette 0.336)
| Segment | Customers | Avg recency (days) | Avg orders | Avg spend |
|---|---|---|---|---|
| High-Value | 685 | 10 | 14.0 | 8,290 |
| Regular | 1,203 | 68 | 4.2 | 1,830 |
| Occasional (recent, low spend) | 808 | 17 | 2.1 | 540 |
| At-Risk | 1,642 | 179 | 1.3 | 348 |

k=2 has a higher silhouette (0.434) but is too coarse for marketing; k=4 was chosen for business interpretability. Hierarchical scored 0.252.

## Run
```bash
pip install -r requirements.txt
jupyter notebook shopper_spectrum.ipynb   # optional: rebuilds models/
streamlit run app.py
```

## Structure
```
app.py                    Streamlit app
shopper_spectrum.ipynb    analysis and model training
models/                   saved scaler, KMeans, recommendations
online_retail.csv         dataset (47 MB)
requirements.txt
```

## Limitations and future work
- Clusters overlap (moderate silhouette)
- Recommender has no offline evaluation and cannot handle brand-new products
- Possible additions: precision@5 on a time split, hybrid recommendations, deployment

## Tech stack
Python, pandas, NumPy, scikit-learn, matplotlib, seaborn, Streamlit
