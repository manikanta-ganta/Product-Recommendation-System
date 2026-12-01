# Product Recommendation System

## Install and run

From the project directory, create/activate a Python environment, install the
listed dependencies, and start the Streamlit app:

```bash
python -m pip install -r requirements.txt
streamlit run app.py
```

Run the recommender regression check and catalogue integrity tests with:

```bash
python test_recommendation.py
python -m unittest test_products_catalogue
```

## Separate real-product catalogue

The app has two intentionally separate areas:

- The existing customer history and recommendation flow still reads the
  original synthetic dataset and uses the existing Gaussian Naive Bayes model.
- `products_catalogue.csv` contains 30 named real-world products (five each in
  Electronics, Beauty, Fashion, Books, Home & Kitchen, and Sports). It is a
  browse-only listing and has no customer IDs, purchase history, stock claims,
  or recommendation actions.

The app explicitly excludes `products_catalogue.csv` and
`products_catalogue_images.csv` from the legacy CSV autodiscovery used by the
recommender. The browse-only section displays a disclosure that these products
are not linked to synthetic customer history or model recommendations.

Prices, ratings, review counts, and availability are blank because those
details have not been independently verified. Product labels and category
descriptions are based on the catalogue review sheets; blank model fields are
deliberate rather than inferred.

### Image provenance and verification

`products_catalogue_images.csv` is a separate one-to-one mapping keyed by
`product_id`. It records the product name and brand, image URL, match status,
HTTP status, response content type, detected image type, final redirect URL,
source page, verification note, and verification date. Five book covers are
currently marked `Exact Match`: each cover was downloaded for inspection,
decoded successfully as JPEG, visually checked for the exact title and author,
and revalidated with an HTTP GET and HEAD request returning 200 and
`image/jpeg`. The Open Library work records provide the source-page provenance:

- [Harry Potter and the Philosopher's Stone](https://openlibrary.org/works/OL82563W)
- [Piranesi](https://openlibrary.org/works/OL20893680W)
- [The Priory of the Orange Tree](https://openlibrary.org/works/OL20157354W)
- [The Song of Achilles](https://openlibrary.org/works/OL16509148W)
- [A Court of Thorns and Roses](https://openlibrary.org/works/OL17352669W)

The downloaded covers were used only for verification and are not copied into
the repository; the catalogue links to their Open Library cover URLs. This
avoids redistributing third-party cover artwork as local project assets. The
other 25 images remain `Unverified` because the checked-out project contained
contact sheets but not the candidate URLs or per-product source-page metadata.
They have no image URL and the browse-only UI displays an image-unavailable
message. Do not mark an image `Exact Match` unless its actual image is visually
checked against the specific product/model. For future verification, record
each direct URL and source page, make a GET request, retain status/content type
and final URL, check the response signature and decode it with Pillow, then
visually confirm the model and check for duplicate URL/content hashes.

The UI also supports local images placed under `assets/product_images/`.
`catalogue_images.py` rejects missing files and paths that escape that directory;
the integrity tests cover both valid and invalid local paths.

The legacy `product_images.csv` is not used by the real catalogue. It remains
the image map for the existing synthetic product cards. `product_image_audit.csv`
is a generated audit report, not a source for real catalogue images.

## Existing showcase customers

- **C101778 - Male Electronics Shopper:** age 33, Male, South, Premium,
  monthly spend 28,501.68. The existing purchase history contains six products:
  five Electronics and one Fashion.
- **C102223 - Female Beauty & Fashion Shopper:** age 42, Female, North,
  Regular, monthly spend 4,943.78. The existing purchase history contains seven
  products: three Beauty, two Fashion, one Books, and one Home & Kitchen.

These IDs are fixed in `app.py`. Purchase history is taken from rows marked
purchased in the dataset; the demo does not add purchases or remove other
actual purchases.

## Synthetic-data and model limitations

This is a portfolio demonstration built with synthetic customer profiles,
purchase records, product attributes, prices, ratings, and model-training
labels. These records are not real customer transactions or verified retail
listings. The existing product names and subcategories are representative
labels inferred from brand/category fields, not verified real-world SKUs.

The unchanged `recommend_products()` workflow uses the existing Gaussian Naive
Bayes model and preprocessing artifacts. It filters candidates to in-stock
items in the selected product's category, excludes the selected product and
items already purchased by that customer, removes duplicate product IDs, and
returns up to five model-ranked results. Recommendations are tied to the
selected product and purchase history, not gender.

Gaussian Naive Bayes ranks candidates using patterns learned from this
synthetic dataset. Its scores are estimates for this demo, not calibrated
real-world purchase probabilities or evidence of actual customer preference.
Do not present the demo metrics or rankings as results from a production
retail system. The separate 30-item real-product catalogue is browse-only and
does not participate in recommendations.

## Audit legacy product image URLs

The repository includes a standard-library-only audit script. From the project
folder, run:

```bash
python audit_product_images.py
```

It checks every row in the legacy `product_images.csv` with an HTTP GET, reads
the response body, and looks for a recognized image-file signature. It writes
`product_image_audit.csv` with one result per row. It does not label 403/429 or
network failures as broken. Adjust concurrency and timeout with, for example:
`python audit_product_images.py --workers 5 --timeout 20`.
