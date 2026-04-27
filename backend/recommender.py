import os
import pandas as pd

BASE_DIR = os.path.dirname(__file__)
DATA_DIR = os.path.join(BASE_DIR, "data")

USERS_PATH = os.path.join(DATA_DIR, "users.csv")
PROMOTIONS_PATH = os.path.join(DATA_DIR, "promotions.csv")
USER_FEATURES_PATH = os.path.join(DATA_DIR, "user_features.csv")
PRODUCTS_PATH = os.path.join(DATA_DIR, "products.csv")


def load_data():
    users = pd.read_csv(USERS_PATH)
    promotions = pd.read_csv(PROMOTIONS_PATH)
    user_features = pd.read_csv(USER_FEATURES_PATH)

    users["phone"] = users["phone"].astype(str)
    return users, promotions, user_features


def load_products():
    return pd.read_csv(PRODUCTS_PATH)


def get_user_by_phone(phone: str):
    users, _, _ = load_data()

    phone = str(phone).strip()
    match = users[users["phone"] == phone]

    if match.empty:
        return None

    return match.iloc[0].to_dict()


def get_user_profile(user_id: str):
    _, _, user_features = load_data()

    match = user_features[user_features["user_id"] == user_id]

    if match.empty:
        return None

    row = match.iloc[0].to_dict()

    cluster = int(row["cluster"])

    category_scores = {
        key: value
        for key, value in row.items()
        if key not in ["user_id", "cluster"]
    }

    preferred_categories = sorted(
        category_scores,
        key=category_scores.get,
        reverse=True
    )[:3]

    return {
        "cluster": cluster,
        "preferred_categories": preferred_categories,
        "category_scores": category_scores
    }


def enrich_deals_with_product_info(deals_df: pd.DataFrame) -> list:
    """Join product_name from products.csv and add image_url to each deal."""
    products = load_products()
    products = products[["product_id", "product_name"]].copy()

    merged = deals_df.merge(products, on="product_id", how="left")

    records = []
    for _, row in merged.iterrows():
        d = row.to_dict()
        pid = d.get("product_id", "")
        # Fallback to product_id if name is missing
        d["product_name"] = d.get("product_name") or pid
        # Always set image_url so the frontend can use it directly
        d["image_url"] = f"/static/images/{pid}.png"
        records.append(d)

    return records


def get_personalized_promotions(phone: str, top_n: int = 5):
    user = get_user_by_phone(phone)

    if not user:
        return {
            "found": False,
            "message": "User not found. Please check the phone number."
        }

    _, promotions, _ = load_data()

    profile = get_user_profile(user["user_id"])

    if not profile:
        return {
            "found": True,
            "user": user,
            "message": "User found, but no purchase profile is available yet.",
            "recommended_deals": enrich_deals_with_product_info(promotions.head(top_n))
        }

    preferred_categories = profile["preferred_categories"]

    personalized = promotions[
        promotions["category"].isin(preferred_categories)
    ].copy()

    if personalized.empty:
        personalized = promotions.copy()

    personalized["personalization_score"] = personalized["category"].apply(
        lambda cat: 1 if cat in preferred_categories else 0
    )

    personalized = personalized.sort_values(
        by=[
            "personalization_score",
            "predicted_quantity",
            "recommended_discount_percent"
        ],
        ascending=False
    ).head(top_n)

    return {
        "found": True,
        "user": {
            "user_id": user["user_id"],
            "name": user["name"],
            "phone": user["phone"]
        },
        "profile": profile,
        "recommended_deals": enrich_deals_with_product_info(personalized)
    }


if __name__ == "__main__":
    result = get_personalized_promotions("96890000001")
    print(result)
