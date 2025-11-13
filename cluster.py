import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
import joblib

def cluster_stocks(feature_file="models/universe_features.parquet", n_clusters=6):
    df = pd.read_parquet(feature_file)
    X = df.drop(columns=["code"])
    X_scaled = StandardScaler().fit_transform(X)
    kmeans = KMeans(n_clusters=n_clusters, random_state=42)
    labels = kmeans.fit_predict(X_scaled)
    score = silhouette_score(X_scaled, labels)
    print(f"Silhouette Coefficient: {score:.4f}")
    df["cluster"] = labels
    df.to_parquet("models/universe_clusters.parquet", index=False)
    joblib.dump(kmeans, "models/kmeans.joblib")
    return df, score

if __name__ == "__main__":
    cluster_stocks()