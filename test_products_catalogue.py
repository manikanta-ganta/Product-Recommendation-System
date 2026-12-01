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
            "REAL-ELEC-001",
            "REAL-ELEC-002",
            "REAL-ELEC-003",
            "REAL-ELEC-004",
            "REAL-ELEC-005",
            "REAL-BEA-001",
            "REAL-BEA-002",
            "REAL-BEA-003",
            "REAL-BEA-004",
            "REAL-BEA-005",
            "REAL-FASH-003",
            "REAL-FASH-005",
            "REAL-FASH-002",
            "REAL-FASH-004",
            "REAL-HOME-001",
            "REAL-HOME-002",
            "REAL-HOME-003",
            "REAL-HOME-004",
            "REAL-HOME-005",
            "REAL-SPORT-001",
            "REAL-SPORT-002",
            "REAL-SPORT-003",
            "REAL-SPORT-004",
            "REAL-SPORT-005",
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

    def test_exact_catalogue_images_are_ready_for_rendering_and_mapped_correctly(self):
        products_by_id = {row["product_id"]: row for row in self.products}
        exact_images = [
            row for row in self.images if row["match_status"] == "Exact Match"
        ]
        self.assertEqual(len(exact_images), 29)

        for image in exact_images:
            with self.subTest(product_id=image["product_id"]):
                product = products_by_id[image["product_id"]]
                if image["product_id"].startswith("REAL-BOOK-"):
                    self.assertEqual(product["category"], "Books")
                elif image["product_id"].startswith("REAL-ELEC-"):
                    self.assertEqual(product["category"], "Electronics")
                self.assertEqual(product["product_name"], image["product_name"])
                self.assertTrue(image["image_url"].startswith("https://"))
                self.assertEqual(
                    catalogue_image_source(image, ROOT),
                    image["image_url"],
                )

    def test_verified_image_urls_map_to_the_expected_product_ids(self):
        expected_urls = {
            "REAL-ELEC-001": "https://cdn.opstatics.com/store/20170907/assets/images/events/2020/07/tws/pc/white1.png",
            "REAL-ELEC-002": "https://dk.jbl.com/dw/image/v2/BFND_PRD/on/demandware.static/-/Sites-masterCatalog_Harman/default/dwdee0b6fa/03.JBL_Live_Beam_3_ProductImage_Front_Black.png?sh=680&sw=680",
            "REAL-ELEC-003": "https://cdn.opstatics.com/store/20170907/assets/images/events/instant-noodle/19821/design/back-green.png",
            "REAL-ELEC-004": "https://cdsassets.apple.com/live/SZLF0YNV/images/sp/111876_sp830-iphone12-ios14-2x.png",
            "REAL-ELEC-005": "https://fdn2.gsmarena.com/vv/bigpic/samsung-galaxy-s24-ultra-5g-sm-s928-stylus.jpg",
            "REAL-BEA-001": "https://www.lakmeindia.com/cdn/shop/files/29783_S3-8901030991165_a4b7e292-c404-4090-bfac-8c460b403c30_1000x.jpg?v=1738912407",
            "REAL-BEA-002": "https://fetchnbuy.in/cdn/shop/files/Eyeliner_2a2c304b-1ae2-478a-951f-8c648de8bbc9_grande.jpg?v=1724136759",
            "REAL-BEA-003": "https://www.lakmeindia.com/cdn/shop/files/24705_H-8901030894548_1024x.jpg?v=1742192870",
            "REAL-BEA-004": "https://www.lakmeindia.com/cdn/shop/files/27444_S1-8901030978104_1024x.jpg?v=1738739397",
            "REAL-BEA-005": "https://cdn.shopify.com/s/files/1/0014/3514/0183/files/27924_H-8901030539640.jpg?v=1709297845",
            "REAL-FASH-003": "https://static.nike.com/a/images/t_web_pdp_936_v2/f_auto%2Cu_9ddf04c7-2a9a-4d76-add1-d15af8f0263d%2Cc_scale%2Cfl_relative%2Cw_1.0%2Ch_1.0%2Cfl_layer_apply/0296b4f6-93a8-4625-b842-c3002fe254ef/AS%2BM%2BNK%2BSOLO%2BBB%2BLS%2BCREW.png",
            "REAL-FASH-002": "https://adn-static1.nykaa.com/nykdesignstudio-images/pub/media/catalog/product/5/3/5324c8eNike-HJ1991-010_1.jpg?rnd=20200526195200&tr=w-1536&fm=jpg",
            "REAL-FASH-004": "https://static.nike.com/a/images/t_PDP_1728_v1/f_jpg,q_auto:eco,u_9ddf04c7-2a9a-4d76-add1-d15af8f0263d,c_scale,fl_relative,w_1.0,h_1.0,fl_layer_apply/d4e97132-82da-4fbf-a1f0-de2abd76b44d/AS+M+NK+DF+24.7+IS+SS+TOP.png",
            "REAL-FASH-005": "https://www.nike.com.kw/dw/image/v2/BDVB_PRD/on/demandware.static/-/Sites-akeneo-master-catalog/default/dwba291576/nk/349/0/8/8/7/e/3490887e_2022_414f_9fe7_a3de9658f88c.png",
            "REAL-BOOK-001": "https://covers.openlibrary.org/b/id/15155833-L.jpg",
            "REAL-BOOK-002": "https://covers.openlibrary.org/b/id/10226290-L.jpg",
            "REAL-BOOK-003": "https://covers.openlibrary.org/b/id/8802446-L.jpg",
            "REAL-BOOK-004": "https://covers.openlibrary.org/b/id/7098465-L.jpg",
            "REAL-BOOK-005": "https://covers.openlibrary.org/b/id/15254465-L.jpg",
            "REAL-HOME-001": "https://www.domesticappliances.philips.co.in/cdn/shop/files/Designer_1.png?v=1783588818",
            "REAL-HOME-002": "https://aalapelectronics.com/cdn/shop/files/259-2022_02_06-new70.webp?v=1724960190",
            "REAL-HOME-003": "https://rukminim2.flixcart.com/image/480/640/xif0q/pop-up-toaster/k/v/r/hd2582-00-hd2582-00-philips-enriched-transparent-original-imahg4w3zx4gmqks.png?q=20",
            "REAL-HOME-004": "https://admin.shebaelectronics.co/storage/products/gallery/vrs-bb8125287c9885ca04ac097d86689b1b06bfd0b2-1775131578-uTF0YHmJ.png",
            "REAL-HOME-005": "https://www.domesticappliances.philips.co.in/cdn/shop/files/HL7578-00_1_3a3262c2-8527-405f-bb01-b82bda9216ec.jpg?v=1756195844",
            "REAL-SPORT-001": "https://static.nike.com/a/images/t_PDP_1728_v1/f_auto%2Cq_auto%3Aeco%2Cc_scale%2Cw_300%2Cu_9ddf04c7-2a9a-4d76-add1-d15af8f0263d%2Cc_scale%2Cfl_relative%2Cw_1.0%2Ch_1.0%2Cfl_layer_apply/bd2e5a6c-287f-431b-af24-4f64d11e0220/NIKE%2BZOOM%2BVOMERO%2B5.png",
            "REAL-SPORT-002": "https://static.nike.com/a/images/t_PDP_1728_v1/f_auto%2Cq_auto%3Aeco%2Cc_scale%2Cw_300%2Cu_9ddf04c7-2a9a-4d76-add1-d15af8f0263d%2Cc_scale%2Cfl_relative%2Cw_1.0%2Ch_1.0%2Cfl_layer_apply/0c484239-78da-46ca-bd52-9571b7aa0af0/W%2BNIKE%2BVOMERO%2B18%2BGTX.png",
            "REAL-SPORT-003": "https://static.nike.com/a/images/t_PDP_1728_v1/f_auto%2Cq_auto%3Aeco%2Cc_scale%2Cw_300%2Cu_9ddf04c7-2a9a-4d76-add1-d15af8f0263d%2Cc_scale%2Cfl_relative%2Cw_1.0%2Ch_1.0%2Cfl_layer_apply/ab68d7cf-4e94-41f2-833b-d483d8e961a7/AIR%2BZOOM%2BPEGASUS%2B42%2BGTX%2BVIS.png",
            "REAL-SPORT-004": "https://static.nike.com/a/images/t_web_pdp_535_v2/f_auto%2Cu_9ddf04c7-2a9a-4d76-add1-d15af8f0263d%2Cc_scale%2Cfl_relative%2Cw_1.0%2Ch_1.0%2Cfl_layer_apply/58f27a10-096e-4e27-8f32-1cd360154b6b/NIKE%2BZOOM%2BSKYLON%2B11.png",
            "REAL-SPORT-005": "https://static.nike.com/a/images/t_PDP_1728_v1/f_auto%2Cq_auto%3Aeco%2Cc_scale%2Cw_300%2Cu_9ddf04c7-2a9a-4d76-add1-d15af8f0263d%2Cc_scale%2Cfl_relative%2Cw_1.0%2Ch_1.0%2Cfl_layer_apply/223a7196-41bd-49cc-a1ed-216d91c58df2/NIKE%2BDUNK%2BLOW%2BGTX.png",
        }
        images_by_id = {image["product_id"]: image for image in self.images}
        products_by_id = {product["product_id"]: product for product in self.products}

        self.assertEqual(
            {
                product_id
                for product_id, image in images_by_id.items()
                if image["match_status"] == "Exact Match"
            },
            set(expected_urls),
        )
        for product_id, expected_url in expected_urls.items():
            with self.subTest(product_id=product_id):
                image = images_by_id[product_id]
                self.assertEqual(image["image_url"], expected_url)
                self.assertEqual(
                    image["product_name"],
                    products_by_id[product_id]["product_name"],
                )

    def test_failed_or_unsupported_candidate_images_are_not_rendered(self):
        failed_candidate_urls = {
            "https://www.mobileciti.com/media/catalog/product/a/p/apple-iphone-12-128gb-red-main.jpg?image-type=image&store=mobileciti",
            "https://www.atozindianproducts.com/cdn/shop/files/download_5_a2469193-698e-4845-9ca0-1c4132a867b3.png?v=1777536268&width=1946",
        }
        supported_types = {"image/jpeg", "image/png", "image/webp"}
        unverified_ids = {
            "REAL-FASH-001",
        }
        images_by_id = {image["product_id"]: image for image in self.images}

        for image in self.images:
            with self.subTest(product_id=image["product_id"]):
                self.assertNotIn(image["image_url"], failed_candidate_urls)
                if image["match_status"] == "Exact Match":
                    self.assertEqual(image["http_status"], "200")
                    self.assertIn(image["content_type"], supported_types)
                    self.assertIn(image["detected_image_type"], supported_types)

        for product_id in unverified_ids:
            image = images_by_id[product_id]
            self.assertEqual(image["match_status"], "Unverified")
            self.assertEqual(image["image_url"], "")
            self.assertIsNone(catalogue_image_source(image, ROOT))

    def test_unverified_products_have_no_renderable_image_source(self):
        full_zip_jacket = next(
            image
            for image in self.images
            if image["product_id"] == "REAL-FASH-001"
        )
        self.assertEqual(full_zip_jacket["match_status"], "Unverified")
        self.assertEqual(full_zip_jacket["image_url"], "")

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
