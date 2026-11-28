import pandas as pd
import joblib

# Load trained model
model = joblib.load("recommendation_model.pkl")

# Load preprocessor
preprocessor = joblib.load("preprocessor.pkl")

def recommend_products(customer, products):

    data = products.copy()

    # Add customer information to every product
    for key, value in customer.items():
        data[key] = value

    # Calculate derived feature
    data["price_to_monthly_spend_ratio"] = (
        data["price"] / data["monthly_spend"]
    )

    # Consider only in-stock products
    data = data[data["stock_status"] == "In Stock"].copy()

    if data.empty:
        return data

    # Preserve product IDs
    # Select features in the same order used during training
    feature_columns = [
        "age",
        "region",
        "gender",
        "customer_segment",
        "monthly_spend",
        "category",
        "brand",
        "price",
        "discount_pct",
        "product_rating",
        "review_count",
        "stock_status",
        "price_to_monthly_spend_ratio"
    ]

    X_new = data[feature_columns]

    X_processed = preprocessor.transform(X_new)

# GaussianNB requires dense input
    X_processed = X_processed.toarray()

    # Predict purchase probabilities
    probabilities = model.predict_proba(X_processed)

    data["purchase_probability"] = probabilities[:, 1]

    print("\nAll Product Probability Statistics:")
    print(data["purchase_probability"].describe())
     
    # Sort and return top 5 products
    recommendations = data.sort_values(
        by="purchase_probability",
        ascending=False
    ).head(5)

    return recommendations


