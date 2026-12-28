import unittest
from pathlib import Path

import cv2
import numpy as np
import torch

from src.court_heatmap import build_pixel_court, court_canvas_size, detect_court_corners, render_heatmap
from src.footnet import IN_H, IN_W, OUT_H, OUT_W, FootNet, decode_footnet, load_labels_csv

ROOT = Path(__file__).resolve().parents[1]


class TestBadmintonPipeline(unittest.TestCase):
    def test_footnet_forward_and_decode(self):
        model = FootNet().eval()
        x = torch.zeros(1, 3, IN_H, IN_W)
        out = model(x)
        self.assertEqual(tuple(out.shape), (1, 5, OUT_H, OUT_W))
        dets = decode_footnet(out, 640, 360, conf=0.95)
        self.assertIsInstance(dets, list)

    def test_pixel_court_and_heatmap(self):
        w_px, h_px = court_canvas_size()
        court = build_pixel_court("near")
        self.assertEqual(court.shape, (h_px, w_px, 3))
        acc = np.zeros((h_px, w_px), dtype=np.float32)
        acc[h_px // 2, w_px // 2] = 15.0
        hm = render_heatmap(acc, "near")
        self.assertEqual(hm.shape, (h_px, w_px, 3))

    def test_court_detection_on_sample_video(self):
        vid = ROOT / "data" / "match.mp4"
        if vid.is_file():
            cap = cv2.VideoCapture(str(vid))
            ok, frame = cap.read()
            cap.release()
            self.assertTrue(ok)
            corners = detect_court_corners(frame)
            self.assertIsNotNone(corners)
            self.assertEqual(corners.shape, (4, 2))

    def test_labels_csv_loading(self):
        csv_file = ROOT / "data" / "dataset" / "labels.csv"
        if csv_file.is_file():
            records = load_labels_csv(csv_file)
            self.assertGreater(len(records), 0)
            self.assertIn("boxes", records[0])


if __name__ == "__main__":
    unittest.main()
