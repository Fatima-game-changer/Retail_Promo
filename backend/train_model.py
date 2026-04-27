import os
import joblib
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score


BASE_DIR = os.path.dirname(__file__)
DATA_PATH = os.path.join(BASE_DIR, "data", "sales_data.csv")
MODEL_DIR = os.path.join(BASE_DIR, "models")
MODEL_PATH = os.path.join(MODEL_DIR, "demand_model.joblib")


def train_demand_model():
    df = pd.read_csv(DATA_PATH)

    # Basic cleanup
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    df = df.dropna(subset=["date", "quantity_sold"])

    # Features
    feature_cols = [
        "product_id",
        "category",
        "original_price",
        "discount_price",
        "discount_percent",
        "profit_margin",
        "day_of_week",
        "is_weekend",
    ]

    target_col = "quantity_sold"

    X = df[feature_cols]
    y = df[target_col]

    categorical_features = ["product_id", "category", "day_of_week"]
    numeric_features = [
        "original_price",
        "discount_price",
        "discount_percent",
        "profit_margin",
        "is_weekend",
    ]

    preprocessor = ColumnTransformer(
        transformers=[
            ("cat", OneHotEncoder(handle_unknown="ignore"), categorical_features),
            ("num", "passthrough", numeric_features),
        ]
    )

    model = RandomForestRegressor(
        n_estimators=200,
        random_state=42,
        max_depth=10,
        min_samples_leaf=2,
    )

    pipeline = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("model", model),
        ]
    )

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    pipeline.fit(X_train, y_train)

    predictions = pipeline.predict(X_test)

    mae = mean_absolute_error(y_test, predictions)
    r2 = r2_score(y_test, predictions)

    os.makedirs(MODEL_DIR, exist_ok=True)
    joblib.dump(pipeline, MODEL_PATH)

    print("Demand prediction model trained successfully!")
    print(f"Model saved to: {MODEL_PATH}")
    print(f"MAE: {mae:.2f}")
    print(f"R2 Score: {r2:.2f}")


if __name__ == "__main__":
    train_demand_model()