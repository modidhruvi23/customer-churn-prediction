import tempfile
import unittest

from src.churn_model import FEATURES, make_demo_data, predict, train


class ChurnModelTests(unittest.TestCase):
    def test_demo_data_has_expected_schema_and_both_classes(self):
        data = make_demo_data(500)
        self.assertTrue(set(FEATURES + ["churn"]).issubset(data.columns))
        self.assertEqual(set(data["churn"].unique()), {0, 1})

    def test_training_persists_artifacts_and_reports_metrics(self):
        with tempfile.TemporaryDirectory() as directory:
            metrics = train(make_demo_data(800), directory)
            self.assertIn("roc_auc", metrics)
            self.assertIn("pr_auc", metrics)
            self.assertIn("threshold", metrics)
            import os
            self.assertTrue(os.path.exists(os.path.join(directory, "churn_model.joblib")))
            self.assertTrue(os.path.exists(os.path.join(directory, "metrics.json")))

    def test_predictions_have_probability_and_risk_band(self):
        import tempfile
        import joblib
        with tempfile.TemporaryDirectory() as directory:
            train(make_demo_data(800), directory)
            bundle = joblib.load(f"{directory}/churn_model.joblib")
            scored = predict(bundle, make_demo_data(5).drop(columns="churn"))
            self.assertEqual(len(scored), 5)
            self.assertTrue(scored["churn_probability"].between(0, 1).all())
            self.assertTrue(set(scored["risk_band"]).issubset({"Low", "Medium", "High"}))


if __name__ == "__main__":
    unittest.main()
