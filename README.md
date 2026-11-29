# Product Recommendation System

Run the demo from this folder with `streamlit run app.py`.

## Audit product image URLs

The repository includes a standard-library-only audit script. From the project folder, run:

```bash
python audit_product_images.py
```

It checks every row in `product_images.csv` with an HTTP GET, reads the response body, and looks for a recognized image-file signature. It creates `product_image_audit.csv` with one result per row:

- `VALID`: GET succeeded and the returned bytes look like a supported image format.
- `BROKEN`: URL/HTTP response is invalid, or the response body is not a recognized image.
- `INCONCLUSIVE`: access restrictions, rate limits, server errors, or network failures prevented a reliable decision.

The script does not label 403/429 or network failures as broken. You can adjust concurrency and timeout, for example: `python audit_product_images.py --workers 5 --timeout 20`. The audit report is generated locally and is not committed automatically.

## Fixed showcase customers

- **C101778 - Male Electronics Shopper:** age 33, Male, South, Premium, monthly spend 28,501.68. The existing purchase history contains six products: five Electronics and one Fashion.
- **C102223 - Female Beauty & Fashion Shopper:** age 42, Female, North, Regular, monthly spend 4,943.78. The existing purchase history contains seven products: three Beauty, two Fashion, one Books, and one Home & Kitchen.

These IDs are fixed in `app.py`. Purchase history is taken from rows marked purchased in the dataset; the demo does not add purchases or remove other actual purchases.

## Data and image transparency

This is a portfolio demonstration built with synthetic customer profiles, purchase records, product attributes, prices, ratings, and model-training labels. These records are not real customer transactions or verified retail listings. Product names and subcategories are representative labels inferred from brand/category fields, not verified real-world SKUs. All 600 entries in `product_images.csv` are labeled `Representative`; they are illustrative visuals, not exact product photographs. The app now displays a product name only when its mapping is explicitly marked `Exact Match`, so representative labels are not presented as verified product names. The original dataset is backed up as `product_recommendation_dataset.pre_demo_backup.csv.bak`.

## Recommendation behavior

The existing `recommend_products()` function, Gaussian Naive Bayes model, preprocessing, and model artifacts are unchanged. The app supplies only in-stock items in the selected product's category, excludes the selected product and items already purchased by that customer, removes duplicate product IDs, and displays up to five model-ranked results. Recommendations are tied to the selected product and purchase history, not gender.

**Interpretation:** Gaussian Naive Bayes ranks candidate products using patterns learned from this synthetic dataset. Its scores are model estimates for this demo, not calibrated real-world purchase probabilities or evidence of actual customer preference. Do not present the demo metrics or rankings as results from a production retail system.
