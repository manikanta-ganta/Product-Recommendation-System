# Product Recommendation System

Run the demo from this folder with `streamlit run app.py`.

## Fixed showcase customers

- **C101778 - Male Electronics Shopper:** age 33, Male, South, Premium, monthly spend 28,501.68. The existing purchase history contains six products: five Electronics and one Fashion.
- **C102223 - Female Beauty & Fashion Shopper:** age 42, Female, North, Regular, monthly spend 4,943.78. The existing purchase history contains seven products: three Beauty, two Fashion, one Books, and one Home & Kitchen.

These IDs are fixed in `app.py`. Purchase history is taken from rows marked purchased in the dataset; the demo does not add purchases or remove other actual purchases.

## Representative catalog metadata

`product_name` and `subcategory` are representative labels inferred from the existing brand and category fields. They are not verified real-world SKUs. The original dataset is backed up as `product_recommendation_dataset.pre_demo_backup.csv.bak`; existing customer records, product IDs, prices, and purchase flags are preserved. All 600 entries in `product_images.csv` are labeled `Representative`, not exact product matches.

## Recommendation behavior

The existing `recommend_products()` function, Gaussian Naive Bayes model, preprocessing, and model artifacts are unchanged. The app supplies only in-stock items in the selected product's category, excludes the selected product and items already purchased by that customer, removes duplicate product IDs, and displays up to five model-ranked results. Recommendations are tied to the selected product and purchase history, not gender.
