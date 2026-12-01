import unittest

import pandas as pd

from recommendation_schema import add_model_discount_feature


class RecommendationSchemaTests(unittest.TestCase):
    def test_restores_model_feature_from_canonical_discount_column(self):
        source = pd.DataFrame({"product_id": ["P1", "P2"], "discount": [10, 0]})

        adapted = add_model_discount_feature(source)

        self.assertEqual(adapted["discount_pct"].tolist(), [10, 0])
        self.assertNotIn("discount_pct", source.columns)

    def test_preserves_existing_model_feature(self):
        source = pd.DataFrame(
            {
                "product_id": ["P1"],
                "discount": [10],
                "discount_pct": [15],
            }
        )

        adapted = add_model_discount_feature(source)

        self.assertEqual(adapted["discount_pct"].tolist(), [15])

    def test_missing_discount_is_optional_without_fabricated_values(self):
        source = pd.DataFrame({"product_id": ["P1"]})

        self.assertIsNone(add_model_discount_feature(source))


if __name__ == "__main__":
    unittest.main()
