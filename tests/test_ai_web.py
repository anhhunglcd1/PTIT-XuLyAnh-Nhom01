import io
import json
import shutil
import tempfile
import time
import unittest
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import patch
from uuid import uuid4

import cv2
import numpy as np

from backend.web_app import activate_training_result, create_app
from backend.yolo_detector import YOLO_BACKEND, YOLOv8Detector


def training_frames():
    frames = []
    labels = []
    for offset in (0, 10, 20):
        frame = np.full((128, 192, 3), 205, dtype=np.uint8)
        boxes = []
        for x, y in ((45 + offset, 39), (132 - offset, 88)):
            cv2.ellipse(frame, (x, y), (20, 9), 0, 0, 360, (25, 25, 25), -1)
            cv2.circle(frame, (x + 11, y - 2), 2, (220, 220, 220), -1)
            boxes.append([x - 21, y - 10, 43, 21])
        frames.append(frame)
        labels.append(boxes)
    return frames, labels


class AIWebTests(unittest.TestCase):
    def wait_for_job(self, client, url):
        deadline = time.monotonic() + 30
        while time.monotonic() < deadline:
            response = client.get(url)
            self.assertEqual(response.status_code, 200)
            job = response.json
            if job["status"] in {"done", "error", "cancelled"}:
                return job
            time.sleep(0.05)
        self.fail(f"Hết thời gian đợi {url}")

    def test_evaluate_archived_image_with_manual_count(self):
        with tempfile.TemporaryDirectory() as temporary, ExitStack() as cleanup:
            results = Path(temporary)
            run_id = f"anh_{uuid4().hex}"
            run = results / run_id
            run.mkdir()
            result = {"id": run_id, "kind": "image", "count": 4, "source": "ca.png"}
            (run / "web_result.json").write_text(json.dumps(result), encoding="utf-8")
            app = create_app(results)
            cleanup.callback(app.extensions["stop_video_jobs"])
            client = app.test_client()
            endpoint = f"/api/results/{run_id}"
            for invalid in ({}, [], "3", {"manual_count": True}, {"manual_count": -1},
                            {"manual_count": 1.5}, {"manual_count": 2.0}, {"manual_count": "2"}):
                with self.subTest(invalid=invalid):
                    response = client.post(f"{endpoint}/evaluate", json=invalid)
                    self.assertEqual(response.status_code, 400)
            malformed = client.post(f"{endpoint}/evaluate", data="{", content_type="application/json")
            self.assertEqual(malformed.status_code, 400)
            self.assertNotIn("evaluation", client.get(endpoint).json)
            self.assertEqual(list(run.iterdir()), [run / "web_result.json"])

            for manual_count, absolute_error in ((0, 4), (6, 2)):
                response = client.post(f"{endpoint}/evaluate", json={"manual_count": manual_count})
                self.assertEqual(response.status_code, 201, response.json)
                evaluation = response.json
                self.assertEqual(evaluation, {
                    "id": evaluation["id"], "kind": "image", "manual_count": manual_count,
                    "detected_count": 4, "absolute_error": absolute_error,
                })
                expected = {**result, "evaluation": evaluation}
                self.assertEqual(client.get(endpoint).json, expected)
                self.assertEqual(client.get("/api/results").json, [expected])
            self.assertEqual(len(list(run.glob("danh_gia_*/web_result.json"))), 2)

    def test_train_activate_and_use_model(self):
        frames, labels = training_frames()
        images = [cv2.imencode(".png", frame)[1].tobytes() for frame in frames]

        def training_payload(boxes):
            return {"images": [(io.BytesIO(image), "mẫu.png") for image in images], "labels": json.dumps(boxes)}

        with tempfile.TemporaryDirectory() as temporary, ExitStack() as cleanup:
            root = Path(temporary)
            app = create_app(root / "results")
            cleanup.callback(app.extensions["stop_video_jobs"])
            client = app.test_client()
            self.assertEqual(client.get("/api/ai/model").json, {"model": None})
            response = client.post("/api/image", data={"file": (io.BytesIO(images[0]), "mẫu.png"), "method": "ai"})
            self.assertEqual(response.status_code, 400)

            response = client.post("/api/ai/train", data=training_payload(labels))
            self.assertEqual(response.status_code, 202)
            training = self.wait_for_job(client, f"/api/ai/jobs/{response.json['id']}")
            self.assertEqual(training["status"], "done", training)
            model = training["model"]
            self.assertEqual((model["images"], model["boxes"]), (3, 6))

            other_app = create_app(root / "results")
            cleanup.callback(other_app.extensions["stop_video_jobs"])
            client = other_app.test_client()
            self.assertEqual(client.get("/api/ai/model").json["model"]["id"], model["id"])

            response = client.post("/api/image", data={"file": (io.BytesIO(images[0]), "mẫu.png"), "method": "ai"})
            self.assertEqual(response.status_code, 201, response.json)
            result = response.json
            self.assertEqual(result["model_id"], model["id"])
            self.assertEqual(set(result["stages"]), {"original", "gray", "annotated"})
            annotated = client.get(result["stages"]["annotated"])
            cleanup.callback(annotated.close)
            self.assertEqual(annotated.status_code, 200)

            video = root / "mẫu.mp4"
            writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"mp4v"), 12, (192, 128))
            try:
                self.assertTrue(writer.isOpened())
                for frame in frames:
                    writer.write(frame)
            finally:
                writer.release()

            with video.open("rb") as source:
                response = client.post("/api/video/source", data={"file": (source, video.name)})
            self.assertEqual(response.status_code, 201, response.json)
            source_id = response.json["id"]
            response = client.post("/api/video", json={"source_id": source_id, "method": "ai"})
            self.assertEqual(response.status_code, 202, response.json)
            job_path = f"/api/jobs/{response.json['id']}"
            job = self.wait_for_job(client, job_path)
            self.assertEqual(job["status"], "done", job)
            self.assertEqual(job["result"]["model_id"], model["id"])
            method, = job["result"]["methods"]
            self.assertEqual((method["method"], method["first_frame"], method["analyzed_frames"]), ("AI", 0, 3))
            self.assertEqual(set(method["stages"]), {"original", "gray", "annotated"})
            self.assertEqual(client.get(f"{job_path}/preview/mask").status_code, 404)
            self.assertEqual(client.get(method["frame_url"]).status_code, 200)
            self.assertEqual(set(method["stage_playback"]), {"gray"})
            gray = method["stage_playback"]["gray"]
            self.assertEqual(client.get(gray["frame_url"] + "?index=2").mimetype, "image/jpeg")
            self.assertEqual(client.get(gray["frame_url"] + "?index=3").status_code, 400)
            with client.get(gray["stream_url"] + "?index=1", buffered=False) as stream:
                self.assertEqual(stream.mimetype, "multipart/x-mixed-replace")
                for index in (1, 2):
                    header, image = next(stream.response).split(b"\r\n\r\n", 1)
                    self.assertIn(f"X-Frame-Index: {index}".encode("ascii"), header)
                    self.assertIn(f"Content-Length: {len(image) - 2}".encode("ascii"), header)
                self.assertEqual(next(stream.response), b"--frame--\r\n")
            saved = client.get(f"/api/results/{job['result']['id']}").json
            self.assertNotIn("stage_playback", saved["methods"][0])
            manual = io.BytesIO(b"Frame,Manual\n0,2\n1,2\n2,2\n")
            response = client.post(f"/api/results/{job['result']['id']}/evaluate", data={"file": (manual, "dem.csv")})
            self.assertEqual(response.status_code, 201, response.json)
            self.assertEqual(response.json["metrics"][0]["method"], "AI (HOG + SVM)")

            labels[0][0] = [500, 500, 35, 20]
            response = client.post("/api/ai/train", data=training_payload(labels))
            self.assertEqual(response.status_code, 202)
            rejected = self.wait_for_job(client, f"/api/ai/jobs/{response.json['id']}")
            self.assertEqual(rejected["status"], "error", rejected)
            self.assertIn("nằm ngoài", rejected["error"])
            self.assertEqual(client.get("/api/ai/model").json["model"]["id"], model["id"])

            models = root / "results" / ".models"
            pending = models / ".pending"
            shutil.copytree(models / model["id"], pending)
            video_model_id = uuid4().hex
            activate_training_result(models, pending, video_model_id, model, video_only=True)
            available = client.get("/api/ai/model").json
            self.assertEqual(available["model"]["id"], model["id"])
            self.assertEqual(available["video_model"]["id"], video_model_id)

            for selection, expected_id in (({}, video_model_id), ({"model_id": model["id"]}, model["id"])):
                response = client.post("/api/video", json={"source_id": source_id, "method": "ai", **selection})
                self.assertEqual(response.status_code, 202, response.json)
                job = self.wait_for_job(client, f"/api/jobs/{response.json['id']}")
                self.assertEqual(job["status"], "done", job)
                self.assertEqual(job["result"]["model_id"], expected_id)

    def test_yolo_output_is_scaled_and_used_for_image(self):
        class KnownOutput:
            def setPreferableBackend(self, value):
                pass

            def setPreferableTarget(self, value):
                pass

            def setInput(self, blob):
                np.testing.assert_equal(blob.shape, (1, 3, 640, 640))
                np.testing.assert_array_equal(blob[0, :, 320, 320], [1, 0, 0])

            def forward(self):
                # Hai khung chồng lấp, một ở phần đệm, một dưới ngưỡng tin cậy.
                return np.array([[[160, 161, 600, 70], [240, 241, 90, 270],
                                  [64, 64, 20, 10], [32, 32, 30, 10], [.8, .6, .9, .1]]], dtype=np.float32)

        frame = np.full((200, 400, 3), (0, 0, 255), dtype=np.uint8)
        encoded = cv2.imencode(".png", frame)[1].tobytes()
        with tempfile.TemporaryDirectory(prefix="mô_hình_") as temporary, ExitStack() as cleanup:
            results = Path(temporary) / "results"
            models = results / ".models"
            pending = models / ".pending"
            pending.mkdir(parents=True)
            (pending / "model.onnx").write_bytes(b"test model")
            activate_training_result(models, pending, uuid4().hex, {
                "backend": YOLO_BACKEND, "algorithm": "YOLOv8n", "image_size": 640,
                "score_threshold": 0.25, "image_count": 3, "box_count": 6, "trained_at": "2026-01-01",
            })
            app = create_app(results)
            cleanup.callback(app.extensions["stop_video_jobs"])
            client = app.test_client()

            def read_network(buffer):
                self.assertEqual(bytes(buffer), b"test model")
                return KnownOutput()

            with patch.object(cv2.dnn, "readNetFromONNX", read_network):
                response = client.post("/api/image", data={"file": (io.BytesIO(encoded), "mẫu.png"), "method": "ai"})
            self.assertEqual(response.status_code, 201, response.json)
            result = response.json
            self.assertEqual(result["method"], "AI (YOLOv8n)")
            self.assertEqual(result["count"], 1)
            with client.get(result["stages"]["annotated"]) as annotated:
                rendered = cv2.imdecode(np.frombuffer(annotated.data, dtype=np.uint8), cv2.IMREAD_COLOR)
            np.testing.assert_array_equal(rendered[40, 80], [85, 225, 45])

    def test_yolo_remains_selectable_after_hog_training(self):
        frames, _ = training_frames()
        encoded = cv2.imencode(".png", frames[0])[1].tobytes()
        metadata = {"image_count": 3, "box_count": 6, "trained_at": "2026-01-01"}
        with tempfile.TemporaryDirectory() as temporary, ExitStack() as cleanup:
            root = Path(temporary)
            results = root / "results"
            models = results / ".models"

            def publish(backend, *, video_only=False):
                pending = models / ".pending"
                pending.mkdir(parents=True)
                model_id = uuid4().hex
                activate_training_result(
                    models, pending, model_id, {**metadata, "backend": backend}, video_only=video_only,
                )
                return model_id

            general_id = publish(YOLO_BACKEND)
            # Tương thích với tập tin lựa chọn được lưu trước khi có các vai trò riêng.
            (models / "active.json").write_text(json.dumps({"id": general_id}), encoding="utf-8")
            video_id = publish(YOLO_BACKEND, video_only=True)
            hog_id = publish("hog-svm")
            app = create_app(results)
            cleanup.callback(app.extensions["stop_video_jobs"])
            client = app.test_client()
            available = client.get("/api/ai/model").json
            self.assertEqual(available["model"]["id"], hog_id)
            self.assertEqual(available["hog_model"]["id"], hog_id)
            self.assertEqual(available["yolo_model"]["id"], general_id)
            self.assertEqual(available["yolo_video_model"]["id"], video_id)

            video = root / "video.mp4"
            writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"mp4v"), 12, (192, 128))
            try:
                self.assertTrue(writer.isOpened())
                for frame in frames:
                    writer.write(frame)
            finally:
                writer.release()
            with video.open("rb") as stream:
                source = client.post("/api/video/source", data={"file": (stream, video.name)})
            self.assertEqual(source.status_code, 201)
            video_request = {"source_id": source.json["id"], "method": "yolo"}

            with patch("backend.web_app.load_yolo_detector") as detector:
                detector.return_value.detect_image.return_value = []
                detector.return_value.detect.return_value = []
                response = client.post("/api/image", data={"file": (io.BytesIO(encoded), "mẫu.png"), "method": "yolo"})
                self.assertEqual(response.status_code, 201, response.json)
                self.assertEqual(response.json["model_id"], general_id)
                self.assertEqual(response.json["method"], "AI (YOLOv8n)")

                for requested, expected in (({}, video_id), ({"model_id": general_id}, general_id)):
                    response = client.post("/api/video", json={**video_request, **requested})
                    self.assertEqual(response.status_code, 202, response.json)
                    job = self.wait_for_job(client, f"/api/jobs/{response.json['id']}")
                    self.assertEqual(job["status"], "done", job)
                    self.assertEqual(job["result"]["model_id"], expected)
                    self.assertEqual(job["result"]["methods"][0]["label"], "AI (YOLOv8n)")

                invalid_image = {"file": (io.BytesIO(encoded), "mẫu.png"), "method": "yolo", "model_id": hog_id}
                self.assertEqual(client.post("/api/image", data=invalid_image).status_code, 400)
                self.assertEqual(client.post("/api/video", json={**video_request, "model_id": hog_id}).status_code, 400)

            upgraded_yolo_id = publish(YOLO_BACKEND)
            available = client.get("/api/ai/model").json
            self.assertEqual(available["model"]["id"], upgraded_yolo_id)
            self.assertEqual(available["hog_model"]["id"], hog_id)
            self.assertEqual(available["yolo_model"]["id"], upgraded_yolo_id)
            self.assertEqual(available["yolo_video_model"]["id"], video_id)

    def test_yolo_large_image_merges_boxes_from_overlaps_and_rotated_tiles(self):
        class MarkerDetector(YOLOv8Detector):
            def _detect_boxes(self, frame, *, confidence=None):
                if max(frame.shape[:2]) > 1920:
                    return np.empty((0, 4), dtype=int), np.empty(0, dtype=np.float32)
                _, _, stats, _ = cv2.connectedComponentsWithStats(frame[:, :, 2])
                boxes, scores = [], []
                for x, y, w, h, _ in stats[1:]:
                    intensity = frame[y, x, 2]
                    if intensity == 75 and w < h:
                        continue
                    boxes.append((x, y, x + w, y + h))
                    scores.append(0.8 if intensity == 255 else 0.2)
                return np.asarray(boxes, dtype=int).reshape(-1, 4), np.asarray(scores)

        detector = MarkerDetector(None, image_size=640, score_threshold=0.25, nms_threshold=0.45)
        frame = np.zeros((620, 2130, 3), dtype=np.uint8)
        strong = [(430, 120, 62, 21), (755, 310, 61, 18), (1870, 499, 52, 24), (2078, 56, 52, 23)]
        for x, y, width, height in strong:
            frame[y:y + height, x:x + width, 2] = 255
        frame[200:211, 1120:1151, 2] = 150  # Khung điểm thấp được cả hai hướng xác nhận.
        frame[390:410, 1260:1310, 2] = 75  # Khung điểm thấp chỉ xuất hiện ở một hướng.

        self.assertEqual(detector.detect(frame), [])
        self.assertCountEqual([detection.box for detection in detector.detect_image(frame)], strong + [(1120, 200, 31, 11)])
