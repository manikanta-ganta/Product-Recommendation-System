import pandas as pd


def add_model_discount_feature(products):
    if "discount_pct" in products.columns:
        return products.copy()
    if "discount" not in products.columns:
        return None

    adapted = products.copy()
    adapted["discount_pct"] = adapted["discount"]
    return adapted
