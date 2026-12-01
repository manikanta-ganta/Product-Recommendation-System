import csv
import unittest
from pathlib import Path

import pandas as pd
from streamlit.testing.v1 import AppTest


ROOT = Path(__file__).resolve().parent
IMAGE_MAP_PATH = ROOT / "product_images.csv"
DATASET_PATH = ROOT / "product_recommendation_dataset.csv"

EXPECTED_IMAGES = {
    "P200208": (
        "https://images.samsung.com/is/image/samsung/p6pim/in/2407/gallery/"
        "in-galaxy-buds3-pro-r630-sm-r630nzaainu-542134810?"
        "%241164_776_PNG%24="
    ),
    "P200318": (
        "https://images.samsung.com/is/image/samsung/p6pim/in/2407/gallery/"
        "in-galaxy-buds3-pro-r630-sm-r630nzwainu-542134837?"
        "%241164_776_PNG%24="
    ),
    "P200249": (
        "https://images.samsung.com/is/image/samsung/p6pim/in/2407/gallery/"
        "in-galaxy-watch7-l310-sm-l310nzsains-542366980?"
        "%241164_776_PNG%24="
    ),
    "P200549": (
        "https://www.boat-lifestyle.com/cdn/shop/files/"
        "Artboard_1_7b4c0ccb-3123-4de1-9225-efdf7e7a6a48_1800x.png"
        "?v=1770277151"
    ),
    "P200367": (
        "https://www.boat-lifestyle.com/cdn/shop/products/"
        "c2386af9-4349-432f-8ba5-2b6aa06025c8_600x.png?v=1744005712"
    ),
}


def read_image_map():
    with IMAGE_MAP_PATH.open(newline="", encoding="utf-8-sig") as handle:
        return list(csv.DictReader(handle))


class RecommendationImageMappingTests(unittest.TestCase):
    def test_supplied_urls_are_mapped_to_their_ids_as_representative(self):
        image_map = {
            row["product_id"]: row for row in read_image_map()
        }

        for product_id, expected_url in EXPECTED_IMAGES.items():
            with self.subTest(product_id=product_id):
                self.assertEqual(image_map[product_id]["image_url"], expected_url)
                self.assertEqual(image_map[product_id]["match_status"], "Representative")

    def test_recommendation_cards_render_each_supplied_image_without_fallback(self):
        dataset = pd.read_csv(DATASET_PATH, dtype={"product_id": str})
        product_rows = dataset.drop_duplicates("product_id")
        recommendations = product_rows[
            product_rows["product_id"].isin(EXPECTED_IMAGES)
        ].copy()
        self.assertEqual(set(recommendations["product_id"]), set(EXPECTED_IMAGES))

        app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=90).run()
        app.session_state["recommendations"] = recommendations
        app.run()

        self.assertFalse(app.exception)
        rendered_urls = {
            image.proto.imgs[0].url
            for image in app.image
            if image.proto.imgs
        }
        self.assertTrue(set(EXPECTED_IMAGES.values()).issubset(rendered_urls))
