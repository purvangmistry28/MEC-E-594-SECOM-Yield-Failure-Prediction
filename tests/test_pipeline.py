"""Checks for leakage boundaries, split integrity and policy consistency."""
import unittest
import numpy as np
import pandas as pd
from secom.core import SensorFilter, batch_alerts, metrics
from secom.data import chronological_splits


class PipelineTests(unittest.TestCase):
    def test_filter_does_not_learn_from_validation(self):
        train = pd.DataFrame({"a": [1., 2., 3.], "b": [7., 7., 7.], "c": [np.nan, np.nan, 1.]})
        f = SensorFilter().fit(train)
        val = pd.DataFrame({"a": [np.nan], "b": [100.], "c": [2.]})
        self.assertEqual(f.transform(val).columns.tolist(), ["a"])
        self.assertTrue(np.isnan(f.transform(val).iloc[0, 0]))

    def test_equal_timestamps_do_not_cross_boundaries(self):
        d = pd.DataFrame({"Timestamp": pd.to_datetime(np.repeat(np.arange(20), 3), unit="D")})
        dev, later, splits = chronological_splits(d)
        self.assertLess(d.Timestamp.iloc[dev].max(), d.Timestamp.iloc[later].min())
        for tr, va in splits:
            self.assertLess(d.Timestamp.iloc[tr].max(), d.Timestamp.iloc[va].min())
            self.assertFalse(set(tr) & set(va))

    def test_ties_and_confusion_counts(self):
        p = np.array([.5, .5, .5, .5, .5, .5])
        flags = batch_alerts(p, .2)
        np.testing.assert_array_equal(flags, [1, 1, 0, 0, 0, 0])
        m = metrics([1, 0, 1, 0, 0, 0], p, flags)
        self.assertEqual((m["TN"], m["FP"], m["FN"], m["TP"]), (3, 1, 1, 1))




class UpdatedPipelineTests(unittest.TestCase):
    def test_missingness_is_learned_only_from_training(self):
        from secom.core import make_model, feature_counts, selected_names
        X = pd.DataFrame({'a': [1., 2., np.nan, 4., 5., 6.],
                          'b': [3., 4., 5., 6., 8., 9.]})
        model = make_model('Logistic regression', 'cleaned_missingness').fit(X, [0,1,0,1,0,1])
        # Validation-only missingness in b must not add an unseen indicator.
        model.predict_proba(pd.DataFrame({'a': [2.], 'b': [np.nan]}))
        self.assertEqual(selected_names(model).tolist(), ['a', 'b', 'missingindicator_a'])
        self.assertEqual(feature_counts(model),
                         {'Model_inputs':3, 'Sensors_used':2, 'Missingness_indicators':1})

    def test_strict_review_cap_and_reference_policy_are_distinct(self):
        from secom.core import strict_batch_alerts
        p = np.linspace(0, 1, 471)
        self.assertEqual(int(strict_batch_alerts(p).sum()), 94)
        self.assertEqual(int(batch_alerts(p).sum()), 95)
        self.assertLessEqual(strict_batch_alerts(p).mean(), .20)

    def test_shap_reconstructs_failure_probability(self):
        from sklearn.ensemble import RandomForestClassifier
        from secom.explain import failure_shap
        X = np.array([[0.,0.], [1.,0.], [0.,1.], [1.,1.], [2.,0.], [2.,1.]])
        rf = RandomForestClassifier(n_estimators=10, random_state=42).fit(X, [0,0,0,1,1,1])
        values, base = failure_shap(rf, X)
        self.assertEqual(values.shape, X.shape)
        np.testing.assert_allclose(base + values.sum(axis=1), rf.predict_proba(X)[:,1], atol=1e-5)

    def test_pipeline_serialization_preserves_predictions(self):
        import tempfile
        from pathlib import Path
        import joblib
        from secom.core import make_model
        X = pd.DataFrame({'a': [1.,2.,np.nan,4.,5.,6.], 'b':[3.,4.,5.,6.,8.,9.]})
        model = make_model('Logistic regression', 'cleaned_missingness').fit(X, [0,1,0,1,0,1])
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'model.joblib'
            joblib.dump(model, path)
            restored = joblib.load(path)
            np.testing.assert_allclose(model.predict_proba(X), restored.predict_proba(X))


if __name__ == "__main__":
    unittest.main()
