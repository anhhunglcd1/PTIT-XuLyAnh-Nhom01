import csv
import io
import json
import tempfile
import unittest
from concurrent.futures import CancelledError
from contextlib import closing, redirect_stderr, redirect_stdout
from pathlib import Path
from threading import Event

import cv2
import numpy as np

from backend.image_processing import STAGE_FILENAMES, Detection, ImageSettings, Preprocessor, process_image, write_image
from backend.main import main
from backend.tracker import FishTracker
from backend.video_processing import REPLAY_STAGES, VideoSettings, process_video, replay_video_stage
from backend.web_app import live_previews


def make_video(path: Path, frame_count: int = 58) -> None:
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 12, (216, 110))
    try:
        if not writer.isOpened():
            raise RuntimeError("Không tạo được video MP4 kiểm thử.")
        for index in range(frame_count):
            frame = np.full((110, 216, 3), 180, dtype=np.uint8)
            if 12 <= index < 52:
                x = 23 + 4 * (index - 12)
                cv2.ellipse(frame, (x, 60), (14, 8), 0, 0, 360, (30, 30, 30), -1)
            writer.write(frame)
    finally:
        writer.release()


class ImageTests(unittest.TestCase):
    def test_jpg_and_png_with_both_threshold_methods(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            frame = np.full((128, 188, 3), 225, dtype=np.uint8)
            cv2.circle(frame, (47, 50), 11, (30, 30, 30), -1)
            cv2.ellipse(frame, (132, 83), (13, 9), 0, 0, 360, (30, 30, 30), -1)
            settings = ImageSettings(blur_size=3, morph_size=3, min_area=65)
            for extension, method, dark in ((".jpg", "Otsu", True), (".png", "Adaptive Threshold", False)):
                with self.subTest(method=method):
                    source = root / f"ảnh cá{extension}"
                    write_image(source, frame if dark else 255 - frame)
                    output = root / method
                    result = process_image(source, output, settings, method, dark)
                    self.assertEqual(result.count, 2)
                    self.assertTrue((output / "05_erosion.png").is_file())
                    self.assertEqual(result.preview.cleaned.shape, frame.shape[:2])

    def test_clahe_preview_is_optional_and_precedes_gaussian(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            gray = np.tile(np.arange(70, 134, dtype=np.uint8), (64, 1))
            frame = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
            source = root / "ca.png"
            write_image(source, frame)

            enabled = ImageSettings(blur_size=3, use_clahe=True)
            result = process_image(source, root / "enhanced", enabled)
            enhanced = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(gray)
            expected = cv2.GaussianBlur(enhanced, (3, 3), 0)
            np.testing.assert_array_equal(result.preview.clahe, enhanced)
            np.testing.assert_array_equal(result.preview.filtered, expected)
            self.assertTrue((root / "enhanced" / STAGE_FILENAMES["clahe"]).is_file())
            prepared_gray, prepared_filtered = Preprocessor(enabled).prepare(frame)
            np.testing.assert_array_equal(prepared_gray, gray)
            np.testing.assert_array_equal(prepared_filtered, expected)

            plain = process_image(source, root / "plain", ImageSettings())
            self.assertIsNone(plain.preview.clahe)
            self.assertFalse((root / "plain" / STAGE_FILENAMES["clahe"]).exists())

    def test_invalid_image_and_kernel(self):
        with self.assertRaises(ValueError):
            ImageSettings(blur_size=4)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "invalid.jpg"
            path.touch()
            with self.assertRaises(ValueError):
                process_image(path, Path(directory), ImageSettings())


class TrackerTests(unittest.TestCase):
    def test_missing_frames_and_repeated_crossings(self):
        tracker = FishTracker(line_x=50, max_distance=20, max_lost=2)

        def track_at(x):
            return tracker.update([Detection((x - 4, 10, 8, 10), (x, 15), 80)])[0][0]

        identifier = track_at(34)
        self.assertEqual(track_at(48), identifier)
        self.assertFalse(tracker.counted)
        tracker.update([])
        self.assertEqual(track_at(60), identifier)
        self.assertEqual(track_at(46), identifier)
        self.assertEqual(tracker.counted, {identifier})
        for _ in range(3):
            tracker.update([])
        self.assertNotEqual(track_at(46), identifier)


class VideoTests(unittest.TestCase):
    def test_ai_defaults_to_first_peak_frame_and_keeps_requested_frame(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "ca.mp4"
            make_video(source, frame_count=6)
            detections = [Detection((x, 15, 8, 10), (x + 4, 20), 80) for x in (10, 40, 70)]
            for requested_frame, expected_frame in ((None, 2), (1, 1)):
                with self.subTest(requested_frame=requested_frame):
                    counts = iter((0, 1, 3, 0, 3, 0))
                    result = process_video(source, root, ImageSettings(), VideoSettings(preview_frame=requested_frame),
                                           methods=("AI",), detector=lambda _: detections[:next(counts)])
                    method = result.methods[0]
                    self.assertEqual(method.preview_frame, expected_frame)
                    self.assertEqual(method.peak_detected, 3)
                    self.assertEqual(method.frames_with_detections, 3)

    def test_classical_video_live_and_saved_processing_stages(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "ca.mp4"
            make_video(source, frame_count=18)
            live_stages = []
            process_video(source, root, ImageSettings(use_clahe=True), VideoSettings(),
                          methods=("FrameDiff",),
                          on_progress=lambda update: live_stages.append(set(live_previews(update.preview))))
            expected = set(STAGE_FILENAMES)
            self.assertTrue(live_stages)
            self.assertTrue(all(stages == expected for stages in live_stages))
            saved = root / "FrameDiff_cac_buoc"
            self.assertEqual({path.name for path in saved.iterdir()}, set(STAGE_FILENAMES.values()))

    def test_replayed_stages_match_processed_frames(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "ca.mp4"
            make_video(source)
            common = ImageSettings(blur_size=3, morph_size=3, use_clahe=True)
            settings = VideoSettings(diff_threshold=20, mog_threshold=25, preview_frame=30)
            result = process_video(source, root, common, settings)
            for method in result.methods:
                for stage in REPLAY_STAGES:
                    with self.subTest(method=method.method, stage=stage):
                        known = root / f"{method.method}_cac_buoc" / STAGE_FILENAMES[stage]
                        expected = cv2.imdecode(np.frombuffer(known.read_bytes(), dtype=np.uint8), cv2.IMREAD_GRAYSCALE)
                        with closing(replay_video_stage(source, common, settings, method.method, stage, 30)) as frames:
                            np.testing.assert_array_equal(next(frames), expected)
                            next_frame = next(frames)
                        with closing(replay_video_stage(source, common, settings, method.method, stage, 31)) as frames:
                            np.testing.assert_array_equal(next(frames), next_frame)

    def test_pipeline_and_manual_evaluation(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "cá di chuyển.mp4"
            output = root / "runs"
            make_video(source)
            with redirect_stdout(io.StringIO()):
                status = main(["video", str(source), "--output-dir", str(output), "--min-area", "55",
                               "--blur-size", "3", "--morph-size", "3", "--preview-frame", "30"])
            self.assertEqual(status, 0)
            run, = output.iterdir()
            metadata = json.loads((run / "thong_tin.json").read_text(encoding="utf-8"))
            self.assertEqual(len(metadata["sample_frames"]), 20)
            self.assertTrue((run / "so_sanh.png").is_file())
            self.assertEqual(metadata["methods"][1]["counted"], 1)
            for method in ("FrameDiff", "MOG2"):
                with self.subTest(method=method):
                    capture = cv2.VideoCapture(str(run / f"{method}.mp4"))
                    try:
                        self.assertTrue(capture.read()[0])
                        self.assertEqual(int(capture.get(cv2.CAP_PROP_FRAME_COUNT)), 58)
                    finally:
                        capture.release()
                    with (run / f"{method}.csv").open(encoding="utf-8", newline="") as stream:
                        rows = list(csv.DictReader(stream))
                    self.assertEqual(len(rows), 46)
                    self.assertEqual(rows[0]["Frame"], "12")
                    self.assertTrue((run / f"{method}_cac_buoc" / "08_closing.png").is_file())

            with redirect_stderr(io.StringIO()) as stderr:
                self.assertEqual(main(["evaluate", str(run)]), 1)
            self.assertIn("Manual", stderr.getvalue())
            self.assertFalse(list(run.glob("danh_gia_*")))

            labels = run / "dem_tay.csv"
            with labels.open("w", encoding="utf-8", newline="") as stream:
                writer = csv.writer(stream)
                writer.writerow(("Frame", "Manual"))
                writer.writerows((index, int(12 <= index < 52)) for index in metadata["sample_frames"])
            with redirect_stdout(io.StringIO()):
                self.assertEqual(main(["evaluate", str(run)]), 0)
            evaluation, = run.glob("danh_gia_*")
            with (evaluation / "danh_gia.csv").open(encoding="utf-8-sig", newline="") as stream:
                self.assertEqual(len(list(csv.DictReader(stream))), 2)

    def test_video_too_short_and_cancellation(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "short.mp4"
            make_video(source, frame_count=5)
            output = root / "runs"
            with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()) as stderr:
                self.assertEqual(main(["video", str(source), "--output-dir", str(output)]), 1)
            self.assertIn("Video quá ngắn", stderr.getvalue())
            self.assertFalse(list(output.iterdir()))

            cancel = Event()
            with self.assertRaises(CancelledError):
                process_video(source, output, ImageSettings(), VideoSettings(),
                              on_progress=lambda _: cancel.set(), cancel=cancel)


if __name__ == "__main__":
    unittest.main()
