import os
import joblib
import pandas as pd

from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline


BASE_DIR = os.path.dirname(__file__)
DATA_DIR = os.path.join(BASE_DIR, "data")
MODEL_DIR = os.path.join(BASE_DIR, "models")

TRANSACTIONS_PATH = os.path.join(DATA_DIR, "transactions.csv")
SALES_PATH = os.path.join(DATA_DIR, "sales_data.csv")

CLUSTER_MODEL_PATH = os.path.join(MODEL_DIR, "customer_cluster_model.joblib")
USER_FEATURES_PATH = os.path.join(DATA_DIR, "user_features.csv")


def train_customer_cluster_model(n_clusters: int = 4):
    transactions = pd.read_csv(TRANSACTIONS_PATH)
    sales = pd.read_csv(SALES_PATH)

    # Create product-category lookup from sales_data
    product_lookup = (
        sales[["product_id", "category"]]
        .drop_duplicates(subset=["product_id"])
    )

    # Attach category to each transaction
    merged = transactions.merge(product_lookup, on="product_id", how="left")

    # Create user-category purchase matrix
    user_category_matrix = (
        merged.pivot_table(
            index="user_id",
            columns="category",
            values="quantity",
            aggfunc="sum",
            fill_value=0
        )
        .reset_index()
    )

    feature_cols = [col for col in user_category_matrix.columns if col != "user_id"]

    X = user_category_matrix[feature_cols]

    pipeline = Pipeline([
        ("scaler", StandardScaler()),
        ("kmeans", KMeans(n_clusters=n_clusters, random_state=42, n_init=10))
    ])

    user_category_matrix["cluster"] = pipeline.fit_predict(X)

    os.makedirs(MODEL_DIR, exist_ok=True)

    joblib.dump(
        {
            "model": pipeline,
            "feature_cols": feature_cols
        },
        CLUSTER_MODEL_PATH
    )

    user_category_matrix.to_csv(USER_FEATURES_PATH, index=False)

    print("Customer clustering model trained successfully!")
    print(f"Model saved to: {CLUSTER_MODEL_PATH}")
    print(f"User features saved to: {USER_FEATURES_PATH}")
    print("\nCluster summary:")
    print(user_category_matrix.groupby("cluster")[feature_cols].mean().round(2))


if __name__ == "__main__":
    train_customer_cluster_model(n_clusters=4)