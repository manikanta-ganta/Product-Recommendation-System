import csv
import tempfile
import unittest
from collections import Counter
from pathlib import Path

from catalogue_images import (
    catalogue_image_source,
    resolve_local_catalogue_image,
)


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
        valid_statuses = {
            "Exact Match",
            "Representative",
            "Unverified",
            "Unavailable",
        }
        exact_match_ids = {
            "REAL-BOOK-001",
            "REAL-BOOK-002",
            "REAL-BOOK-003",
            "REAL-BOOK-004",
            "REAL-BOOK-005",
        }
        self.assertEqual(
            {
                image["product_id"]
                for image in self.images
                if image["match_status"] == "Exact Match"
            },
            exact_match_ids,
        )
        for image in self.images:
            product = product_by_id[image["product_id"]]
            self.assertEqual(image["product_name"], product["product_name"])
            self.assertEqual(image["brand"], product["brand"])
            self.assertIn(image["match_status"], valid_statuses)
            self.assertTrue(image["verification_note"].strip())
            self.assertTrue(image["verification_date"].strip())

            if image["match_status"] in {"Unverified", "Unavailable"}:
                self.assertEqual(image["image_url"], "")
                if image["match_status"] == "Unverified":
                    for field in (
                        "http_status",
                        "content_type",
                        "detected_image_type",
                        "final_url",
                        "source_page",
                    ):
                        self.assertEqual(image[field], "")
                continue

            local_path = resolve_local_catalogue_image(
                image["image_url"],
                ROOT,
            )
            if local_path:
                self.assertTrue(local_path.is_file())
            else:
                self.assertTrue(
                    image["image_url"].startswith(("http://", "https://"))
                )
            self.assertEqual(image["http_status"], "200")
            self.assertTrue(image["content_type"].startswith("image/"))
            self.assertTrue(image["detected_image_type"].startswith("image/"))
            self.assertTrue(image["final_url"].startswith(("http://", "https://")))
            self.assertTrue(image["source_page"].startswith(("http://", "https://")))
            used_urls.append(image["image_url"])

        self.assertEqual(len(used_urls), len(set(used_urls)))

    def test_local_image_paths_must_exist_inside_product_image_assets(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            image_directory = root / "assets" / "product_images"
            image_directory.mkdir(parents=True)
            image_path = image_directory / "sample.jpg"
            image_path.write_bytes(b"test image")

            resolved = resolve_local_catalogue_image(
                "assets/product_images/sample.jpg",
                root,
            )
            self.assertEqual(resolved, image_path.resolve())
            self.assertIsNone(
                resolve_local_catalogue_image(
                    "assets/product_images/missing.jpg",
                    root,
                )
            )
            self.assertIsNone(
                resolve_local_catalogue_image(
                    "assets/product_images/../../outside.jpg",
                    root,
                )
            )

    def test_exact_book_images_are_ready_for_rendering_and_mapped_correctly(self):
        products_by_id = {row["product_id"]: row for row in self.products}
        exact_images = [
            row for row in self.images if row["match_status"] == "Exact Match"
        ]
        self.assertEqual(len(exact_images), 5)

        for image in exact_images:
            with self.subTest(product_id=image["product_id"]):
                product = products_by_id[image["product_id"]]
                self.assertEqual(product["category"], "Books")
                self.assertEqual(product["product_name"], image["product_name"])
                self.assertEqual(
                    catalogue_image_source(image, ROOT),
                    image["image_url"],
                )

    def test_unverified_products_have_no_renderable_image_source(self):
        for image in self.images:
            if image["match_status"] == "Unverified":
                with self.subTest(product_id=image["product_id"]):
                    self.assertIsNone(catalogue_image_source(image, ROOT))

    def test_render_source_supports_verified_https_and_safe_local_images(self):
        external_image = {
            "image_url": "https://images.example.test/product.jpg",
            "match_status": "Exact Match",
        }
        self.assertEqual(
            catalogue_image_source(external_image, ROOT),
            external_image["image_url"],
        )
        self.assertIsNone(
            catalogue_image_source(
                {
                    "image_url": "http://images.example.test/product.jpg",
                    "match_status": "Exact Match",
                },
                ROOT,
            )
        )
        self.assertIsNone(
            catalogue_image_source(
                {
                    "image_url": "https://images.example.test/product.jpg",
                    "match_status": "Unverified",
                },
                ROOT,
            )
        )

        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            image_directory = root / "assets" / "product_images"
            image_directory.mkdir(parents=True)
            local_path = image_directory / "product.jpg"
            local_path.write_bytes(b"test image")

            self.assertEqual(
                catalogue_image_source(
                    {
                        "image_url": "assets/product_images/product.jpg",
                        "match_status": "Exact Match",
                    },
                    root,
                ),
                local_path.resolve(),
            )

    def test_real_catalogue_ids_do_not_overlap_synthetic_products(self):
        real_ids = {row["product_id"] for row in self.products}
        synthetic_ids = set()
        with SYNTHETIC_DATA_PATH.open(newline="", encoding="utf-8-sig") as handle:
            for row in csv.DictReader(handle):
                synthetic_ids.add(row["product_id"])
        self.assertTrue(real_ids.isdisjoint(synthetic_ids))


if __name__ == "__main__":
    unittest.main()
