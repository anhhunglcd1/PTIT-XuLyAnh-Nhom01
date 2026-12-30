import tempfile
import unittest
from concurrent.futures import CancelledError
from pathlib import Path
from threading import Event

import cv2
import numpy as np

from backend.image_processing import write_image
from backend.learned_detector import TrainingImage, load_detector, train_detector


class LearnedDetectorTests(unittest.TestCase):
    @staticmethod
    def make_frame(points):
        height, width = 160, 220
        frame = np.full((height, width, 3), 187, dtype=np.uint8)
        boxes = []
        for x, y in points:
            cv2.ellipse(frame, (x + 23, y + 12), (19, 8), 0, 0, 360, (58, 55, 49), -1)
            cv2.fillConvexPoly(frame, np.array([(x + 9, y + 12), (x + 1, y + 4), (x + 1, y + 20)]), (54,) * 3)
            cv2.circle(frame, (x + 35, y + 10), 2, (218,) * 3, -1)
            boxes.append((x / width, y / height, 46 / width, 24 / height))
        return frame, boxes

    def make_samples(self, root):
        coordinates = (
            ((35, 42), (130, 99)), ((100, 57), (53, 107)), ((144, 37), (60, 88)), (),
        )
        samples = []
        for index, points in enumerate(coordinates):
            path = root / f"ảnh {index}.png"
            frame, boxes = self.make_frame(points)
            write_image(path, frame)
            samples.append(TrainingImage(path, boxes))
        return samples

    def test_model_round_trip_and_detection(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            samples = self.make_samples(root)
            output = root / "mô hình"
            progress = []
            result = train_detector(samples, output, on_progress=lambda fraction, _: progress.append(fraction))
            self.assertEqual(result["labeled_image_count"], 3)
            self.assertEqual(result["box_count"], 6)
            self.assertEqual(progress, sorted(progress))
            self.assertEqual(progress[-1], 1)

            detector = load_detector(output)
            fresh_frame, _ = self.make_frame(((106, 70),))
            detection, = detector.detect(fresh_frame)
            self.assertAlmostEqual(detection.center[0], 129, delta=8)
            self.assertAlmostEqual(detection.center[1], 82, delta=8)
            background, _ = self.make_frame(())
            self.assertFalse(detector.detect(background))

    def test_early_cancellation_does_not_publish_a_model(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            output = root / "mô hình"
            cancel = Event()
            cancel.set()
            with self.assertRaises(CancelledError):
                train_detector(self.make_samples(root), output, cancel=cancel)
            self.assertFalse(output.exists())
