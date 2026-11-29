import csv
import unittest
from collections import Counter
from pathlib import Path


ROOT = Path(__file__).resolve().parent
CATALOGUE_PATH = ROOT / "products_catalogue.csv"
IMAGES_PATH = ROOT / "products_catalogue_images.csv"
SYNTHETIC_DATA_PATH = ROOT / "product_recommendation_dataset.csv"


def read_csv(path):
    with path.open(newline="", encoding="utf-8-sig") as handle:
        return list(csv.DictReader(handle))


class ProductCatalogueIntegrityTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.products = read_csv(CATALOGUE_PATH)
        cls.images = read_csv(IMAGES_PATH)

    def test_catalogue_contains_five_products_per_category_and_expected_ids(self):
        category_counts = Counter(product["category"] for product in self.products)
        self.assertEqual(
            category_counts,
            {
                "Electronics": 5,
                "Beauty": 5,
                "Fashion": 5,
                "Books": 5,
                "Home & Kitchen": 5,
                "Sports": 5,
            },
        )
        expected_ids = {
            f"REAL-{prefix}-{index:03}"
            for prefix in ("ELEC", "BEA", "FASH", "BOOK", "HOME", "SPORT")
            for index in range(1, 6)
        }
        self.assertEqual({row["product_id"] for row in self.products}, expected_ids)
        self.assertEqual(len(self.products), len(expected_ids))

    def test_required_metadata_is_present_and_unverified_facts_are_blank(self):
        for product in self.products:
            for field in ("product_id", "product_name", "category", "subcategory", "brand"):
                with self.subTest(product=product["product_id"], field=field):
                    self.assertTrue(product[field].strip())
            for field in ("price", "product_rating", "review_count", "availability"):
                with self.subTest(product=product["product_id"], field=field):
                    self.assertEqual(product[field], "")

    def test_image_mapping_is_one_to_one_and_verification_is_honest(self):
        product_by_id = {row["product_id"]: row for row in self.products}
        image_ids = [row["product_id"] for row in self.images]
        self.assertEqual(len(self.images), 30)
        self.assertEqual(len(image_ids), len(set(image_ids)))
        self.assertEqual(set(image_ids), set(product_by_id))

        used_urls = []
        valid_statuses = {"Exact Match", "Representative", "Unverified"}
        for image in self.images:
            product = product_by_id[image["product_id"]]
            self.assertEqual(image["product_name"], product["product_name"])
            self.assertEqual(image["brand"], product["brand"])
            self.assertIn(image["match_status"], valid_statuses)
            self.assertTrue(image["verification_note"].strip())
            self.assertTrue(image["verification_date"].strip())

            if image["match_status"] == "Unverified":
                self.assertEqual(image["image_url"], "")
                for field in (
                    "http_status",
                    "content_type",
                    "detected_image_type",
                    "final_url",
                    "source_page",
                ):
                    self.assertEqual(image[field], "")
                continue

            self.assertTrue(image["image_url"].startswith(("http://", "https://")))
            self.assertEqual(image["http_status"], "200")
            self.assertTrue(image["content_type"].startswith("image/"))
            self.assertTrue(image["detected_image_type"].startswith("image/"))
            self.assertTrue(image["final_url"].startswith(("http://", "https://")))
            self.assertTrue(image["source_page"].startswith(("http://", "https://")))
            used_urls.append(image["image_url"])

        self.assertEqual(len(used_urls), len(set(used_urls)))

    def test_real_catalogue_ids_do_not_overlap_synthetic_products(self):
        real_ids = {row["product_id"] for row in self.products}
        synthetic_ids = set()
        with SYNTHETIC_DATA_PATH.open(newline="", encoding="utf-8-sig") as handle:
            for row in csv.DictReader(handle):
                synthetic_ids.add(row["product_id"])
        self.assertTrue(real_ids.isdisjoint(synthetic_ids))


if __name__ == "__main__":
    unittest.main()
