# -*- coding: utf-8 -*-
"""Tests de l'API. Lancement : python -m unittest test_api -v
(le modèle doit avoir été entraîné au préalable : python train_model.py)"""

import unittest

from app import app

VALID = {
    "MedInc": 5.2, "HouseAge": 20, "AveRooms": 6.0, "AveBedrms": 1.1,
    "Population": 1500, "AveOccup": 3.0, "Latitude": 34.05, "Longitude": -118.25,
}


class ApiTests(unittest.TestCase):
    def setUp(self):
        self.client = app.test_client()

    def test_index_page(self):
        r = self.client.get("/")
        self.assertEqual(r.status_code, 200)
        self.assertIn("text/html", r.content_type)

    def test_health(self):
        r = self.client.get("/health")
        self.assertEqual(r.status_code, 200)
        self.assertEqual(r.get_json()["status"], "ok")

    def test_metadata(self):
        r = self.client.get("/metadata")
        data = r.get_json()
        self.assertEqual(r.status_code, 200)
        self.assertEqual(len(data["features"]), 8)
        self.assertIn("RMSE", data["metrics"])

    def test_predict_ok(self):
        r = self.client.post("/predict", json=VALID)
        data = r.get_json()
        self.assertEqual(r.status_code, 200)
        self.assertEqual(data["status"], "success")
        self.assertGreater(data["prediction"], 0)
        self.assertGreater(data["prediction_usd"], 0)

    def test_predict_accepts_numeric_strings(self):
        payload = {k: str(v) for k, v in VALID.items()}
        r = self.client.post("/predict", json=payload)
        self.assertEqual(r.status_code, 200)

    def test_missing_field(self):
        payload = dict(VALID)
        del payload["HouseAge"]
        r = self.client.post("/predict", json=payload)
        self.assertEqual(r.status_code, 400)
        self.assertIn("HouseAge", r.get_json()["message"])

    def test_non_numeric(self):
        payload = dict(VALID, MedInc="abc")
        r = self.client.post("/predict", json=payload)
        self.assertEqual(r.status_code, 400)

    def test_out_of_range(self):
        payload = dict(VALID, MedInc=999)
        r = self.client.post("/predict", json=payload)
        self.assertEqual(r.status_code, 400)
        self.assertIn("MedInc", r.get_json()["message"])

    def test_bedrooms_greater_than_rooms(self):
        payload = dict(VALID, AveRooms=2.0, AveBedrms=3.0)
        r = self.client.post("/predict", json=payload)
        self.assertEqual(r.status_code, 400)

    def test_invalid_json(self):
        r = self.client.post("/predict", data="ceci n'est pas du json",
                             content_type="application/json")
        self.assertEqual(r.status_code, 400)

    def test_unknown_route_is_json(self):
        r = self.client.get("/inexistante")
        self.assertEqual(r.status_code, 404)
        self.assertEqual(r.get_json()["status"], "error")

    def test_wrong_method(self):
        r = self.client.get("/predict")
        self.assertEqual(r.status_code, 405)


if __name__ == "__main__":
    unittest.main()
