import os
import joblib
import pandas as pd
from datetime import datetime

BASE_DIR = os.path.dirname(__file__)
DATA_DIR = os.path.join(BASE_DIR, "data")
MODEL_DIR = os.path.join(BASE_DIR, "models")

SALES_PATH = os.path.join(DATA_DIR, "sales_data.csv")
MODEL_PATH = os.path.join(MODEL_DIR, "demand_model.joblib")
PROMOTIONS_PATH = os.path.join(DATA_DIR, "promotions.csv")


def get_latest_product_rows(df: pd.DataFrame) -> pd.DataFrame:
    """
    Get one latest row per product.
    This becomes our 'upcoming promotion candidate list'.
    """
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    df = df.dropna(subset=["date"])

    latest_rows = (
        df.sort_values("date")
        .groupby("product_id", as_index=False)
        .tail(1)
        .reset_index(drop=True)
    )

    return latest_rows


def recommend_discount(row) -> tuple[float, float, str]:
    """
    Rule-based discount recommendation using:
    - predicted demand
    - profit margin
    - current discount

    This is intentionally simple for Version 1.
    Later we can improve this into an optimization model.
    """

    predicted_qty = row["predicted_quantity"]
    margin = row["profit_margin"]
    current_discount = row["discount_percent"]

    # Base logic:
    # High predicted demand = smaller discount needed
    # Low predicted demand = bigger discount needed
    # But discount must respect profit margin

    if predicted_qty >= 40:
        recommended_discount = max(current_discount, 5)
        reason = "High predicted demand, so only a small discount is needed."
    elif predicted_qty >= 25:
        recommended_discount = max(current_discount, 10)
        reason = "Moderate predicted demand, so a medium discount is recommended."
    else:
        recommended_discount = max(current_discount, 15)
        reason = "Lower predicted demand, so a stronger discount may help increase sales."

    # Safety cap based on profit margin
    # Example: if margin is 20%, don't recommend more than 70% of margin as discount
    max_allowed_discount = margin * 100 * 0.70

    if recommended_discount > max_allowed_discount:
        recommended_discount = round(max_allowed_discount, 1)
        reason += " Discount capped to protect profit margin."

    recommended_discount = round(float(recommended_discount), 1)

    recommended_price = row["original_price"] * (1 - recommended_discount / 100)
    recommended_price = round(float(recommended_price), 3)

    return recommended_discount, recommended_price, reason


def generate_promotions(top_n: int = 10):
    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError(
            f"Model not found at {MODEL_PATH}. Please run train_model.py first."
        )

    df = pd.read_csv(SALES_PATH)
    model = joblib.load(MODEL_PATH)

    candidate_products = get_latest_product_rows(df)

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

    X_candidates = candidate_products[feature_cols]

    candidate_products["predicted_quantity"] = model.predict(X_candidates).round(0).astype(int)

    # Select products with highest predicted sales
    promo_candidates = candidate_products.sort_values(
        by="predicted_quantity",
        ascending=False
    ).head(top_n)

    discount_results = promo_candidates.apply(
        recommend_discount,
        axis=1,
        result_type="expand"
    )

    promo_candidates["recommended_discount_percent"] = discount_results[0]
    promo_candidates["recommended_discount_price"] = discount_results[1]
    promo_candidates["reason"] = discount_results[2]

    final_cols = [
        "product_id",
        "category",
        "original_price",
        "discount_price",
        "discount_percent",
        "profit_margin",
        "predicted_quantity",
        "recommended_discount_percent",
        "recommended_discount_price",
        "reason",
    ]

    promotions = promo_candidates[final_cols].copy()
    promotions["generated_at"] = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    promotions.to_csv(PROMOTIONS_PATH, index=False)

    print("Promotions generated successfully!")
    print(f"Saved to: {PROMOTIONS_PATH}")
    print(promotions.head(top_n))

    return promotions


if __name__ == "__main__":
    generate_promotions(top_n=10)