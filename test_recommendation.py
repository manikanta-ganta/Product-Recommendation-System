import pandas as pd
from recommendation import recommend_products

# Load dataset
df = pd.read_csv("product_recommendation_dataset.csv")

# Select one sample customer
customer_row = df.iloc[0]

customer = {
    "customer_id": customer_row["customer_id"],
    "age": customer_row["age"],
    "region": customer_row["region"],
    "gender": customer_row["gender"],
    "customer_segment": customer_row["customer_segment"],
    "monthly_spend": customer_row["monthly_spend"]
}

# Extract unique products
products = df.drop_duplicates(subset="product_id")[
    [
        "product_id",
        "category",
        "brand",
        "price",
        "discount_pct",
        "product_rating",
        "review_count",
        "stock_status"
    ]
]

# Generate recommendations
recommendations = recommend_products(customer, products)

# Display results
print("\nCustomer Details:")
print(customer)

print("\nTop 5 Recommended Products:")
print(
    recommendations[
        [
            "product_id",
            "category",
            "brand",
            "price",
            "purchase_probability"
        ]
    ]
)

print("\nProbability Statistics:")
print("Minimum:", recommendations["purchase_probability"].min())
print("Maximum:", recommendations["purchase_probability"].max())
print("Mean:", recommendations["purchase_probability"].mean())


print("\nAll Product Probability Statistics:")
print("Minimum:", recommendations["purchase_probability"].min())
print("Maximum:", recommendations["purchase_probability"].max())

print("\nTop 10 Probabilities:")
print(recommendations["purchase_probability"].head(10))