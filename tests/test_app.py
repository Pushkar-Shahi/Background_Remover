"""Smoke tests without downloading the segmentation model."""
import sys
import unittest
from unittest.mock import Mock, patch

import numpy as np
from fastapi.testclient import TestClient

with patch.dict(sys.modules, {"rembg": Mock()}):
    import app


class AppTests(unittest.TestCase):
    def test_health(self):
        with TestClient(app.app) as client:
            self.assertEqual(client.get("/health").json()["status"], "ok")

    def test_batch_limit(self):
        with TestClient(app.app) as client:
            files = [("media", ("sample.png", b"fake", "image/png"))] * 11
            self.assertEqual(client.post("/process", files=files).status_code, 400)

    def test_image_route_without_model(self):
        with TestClient(app.app) as client, patch.object(app, "process_image") as process:
            response = client.post("/process", files={"media": ("sample.png", b"fake", "image/png")})
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["files"][0]["type"], "image")
        process.assert_called_once()

    def test_alpha_dilation_preserves_input(self):
        rgba = np.zeros((5, 5, 4), dtype=np.uint8)
        rgba[2, 2, 3] = 255
        output = app.protect_foreground(rgba)
        self.assertEqual(rgba[1, 2, 3], 0)
        self.assertEqual(output[1, 2, 3], 255)


if __name__ == "__main__":
    unittest.main()
