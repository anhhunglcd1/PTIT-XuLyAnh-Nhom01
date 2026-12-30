import math
from collections.abc import Mapping
from pathlib import Path

import cv2
import numpy as np

from .image_processing import Detection


YOLO_BACKEND = "yolov8-onnx"
YOLO_LABEL = "AI (YOLOv8n)"
DETAIL_TILE_LIMIT = 36


def tile_starts(length: int, size: int) -> list[int]:
    travel = max(0, length - size)
    steps = math.ceil(travel / (size * 0.78))
    return np.rint(np.linspace(0, travel, steps + 1)).astype(int).tolist()


def to_detections(boxes: np.ndarray) -> list[Detection]:
    detections = []
    for x, y, right, bottom in boxes.tolist():
        width, height = right - x, bottom - y
        detections.append(Detection((x, y, width, height), (x + width // 2, y + height // 2), width * height))
    return detections


def overlapping_boxes(first: np.ndarray, second: np.ndarray, iou: float, coverage: float) -> np.ndarray:
    starts = np.maximum(first[:, None, :2], second[None, :, :2])
    ends = np.minimum(first[:, None, 2:], second[None, :, 2:])
    intersection = np.prod(np.maximum(ends - starts, 0), axis=2)
    first_area = np.prod(first[:, 2:] - first[:, :2], axis=1)[:, None]
    second_area = np.prod(second[:, 2:] - second[:, :2], axis=1)[None, :]
    union = first_area + second_area - intersection
    return (intersection > union * iou) | (intersection > np.minimum(first_area, second_area) * coverage)


class YOLOv8Detector:
    def __init__(self, net: cv2.dnn.Net, image_size: int, score_threshold: float, nms_threshold: float):
        self.net = net
        self.image_size = image_size
        self.score_threshold = score_threshold
        self.nms_threshold = nms_threshold

    def detect(self, frame: np.ndarray) -> list[Detection]:
        boxes, _ = self._detect_boxes(frame)
        return to_detections(boxes)

    def detect_image(self, frame: np.ndarray) -> list[Detection]:
        height, width = frame.shape[:2]
        if max(height, width) <= 3 * self.image_size:
            return self.detect(frame)

        # Căn các vùng vào hai mép ảnh và giới hạn số vùng trên ảnh rất lớn.
        size = round(1.2 * self.image_size)
        x_starts, y_starts = tile_starts(width, size), tile_starts(height, size)
        while len(x_starts) * len(y_starts) > DETAIL_TILE_LIMIT:
            size = math.ceil(size * 1.2)
            x_starts, y_starts = tile_starts(width, size), tile_starts(height, size)

        boxes, scores = self._detect_boxes(frame)
        all_boxes, all_scores = [boxes], [scores]
        tile_confidence = self.score_threshold / 2
        for y in y_starts:
            for x in x_starts:
                crop = frame[y:y + size, x:x + size]
                crop_height, crop_width = crop.shape[:2]
                upright_boxes, upright_scores = self._detect_boxes(crop, confidence=tile_confidence)
                rotated = cv2.rotate(crop, cv2.ROTATE_90_CLOCKWISE)
                turned_boxes, turned_scores = self._detect_boxes(rotated, confidence=tile_confidence)
                # Đưa toạ độ của lần quét xoay về cùng hệ trục trên ảnh gốc.
                turned_boxes = turned_boxes[:, [1, 2, 3, 0]]
                turned_boxes[:, [1, 3]] = crop_height - turned_boxes[:, [1, 3]]
                # Giữ thêm khung điểm thấp khi hai hướng quét cùng phát hiện đối tượng.
                confirmed = overlapping_boxes(upright_boxes, turned_boxes, iou=0.55, coverage=0.82)
                upright_keep = (upright_scores > self.score_threshold) | confirmed.any(axis=1)
                turned_keep = (turned_scores > self.score_threshold) | confirmed.any(axis=0)
                boxes = np.concatenate((upright_boxes[upright_keep], turned_boxes[turned_keep]))
                scores = np.concatenate((upright_scores[upright_keep], turned_scores[turned_keep]))

                # Bỏ khung bị cắt bởi mép vùng quét. Vùng chồng lấn nhìn thấy phần này ở lượt khác.
                margin = math.ceil(3 * max(crop_width, crop_height) / self.image_size)
                keep = ((x == 0) | (boxes[:, 0] > margin)) & ((y == 0) | (boxes[:, 1] > margin))
                keep &= ((x + crop_width == width) | (boxes[:, 2] < crop_width - margin))
                keep &= ((y + crop_height == height) | (boxes[:, 3] < crop_height - margin))
                all_boxes.append(boxes[keep] + (x, y, x, y))
                all_scores.append(scores[keep])

        boxes, scores = np.concatenate(all_boxes), np.concatenate(all_scores)
        return to_detections(self._merge_tiles(boxes, scores))

    def _merge_tiles(self, boxes: np.ndarray, scores: np.ndarray) -> np.ndarray:
        order = np.argsort(-scores, kind="stable")
        selected = []
        while order.size:
            current, remaining = order[0], order[1:]
            selected.append(current)
            # Khung từ hai vùng có thể chứa gần trọn nhau dù kích thước khác nhau.
            duplicate = overlapping_boxes(boxes[current:current + 1], boxes[remaining], self.nms_threshold, 0.74)[0]
            order = remaining[~duplicate]
        return boxes[selected]

    def _detect_boxes(self, frame: np.ndarray, *, confidence: float | None = None) -> tuple[np.ndarray, np.ndarray]:
        threshold = self.score_threshold if confidence is None else confidence
        height, width = frame.shape[:2]
        size = self.image_size
        scale = min(size / width, size / height)
        scaled_width = max(1, round(width * scale))
        scaled_height = max(1, round(height * scale))
        resized = cv2.resize(frame, (scaled_width, scaled_height), interpolation=cv2.INTER_LINEAR)
        left = (size - scaled_width) // 2
        top = (size - scaled_height) // 2
        # Giữ tỷ lệ khung hình và dùng đúng màu đệm của YOLOv8.
        padded = cv2.copyMakeBorder(resized, top, size - scaled_height - top,
                                    left, size - scaled_width - left, cv2.BORDER_CONSTANT,
                                    value=(114, 114, 114))
        blob = cv2.dnn.blobFromImage(padded, scalefactor=1 / 255, swapRB=True)
        self.net.setInput(blob)
        predictions = self.net.forward()
        if predictions.ndim != 3 or predictions.shape[:2] != (1, 5):
            raise ValueError("Mô hình YOLO cần đầu ra ONNX một lớp có dạng [1, 5, N].")

        rows = predictions[0].T
        keep = (rows[:, 4] > threshold) & np.isfinite(rows).all(axis=1) & (rows[:, 2:4] > 0).all(axis=1)
        rows = rows[keep]
        if len(rows) == 0:
            return np.empty((0, 4), dtype=int), np.empty(0, dtype=np.float32)
        # Tensor chứa tâm, kích thước và xác suất, theo pixel trên ảnh đã đệm.
        upper_left = rows[:, :2] - rows[:, 2:4] / 2
        boxes = np.column_stack((upper_left, rows[:, 2:4]))
        selected = cv2.dnn.NMSBoxes(boxes.tolist(), rows[:, 4].tolist(), threshold, self.nms_threshold)
        if len(selected) == 0:
            return np.empty((0, 4), dtype=int), np.empty(0, dtype=np.float32)
        selected = np.asarray(selected).reshape(-1)
        boxes = boxes[selected]
        offset = np.array((left, top), dtype=np.float32)
        limit = np.array((width, height), dtype=np.float32)
        starts = np.rint(np.clip((boxes[:, :2] - offset) / scale, 0, limit)).astype(int)
        ends = np.rint(np.clip((boxes[:, :2] + boxes[:, 2:] - offset) / scale, 0, limit)).astype(int)

        valid = (ends > starts).all(axis=1)
        return np.column_stack((starts, ends))[valid], rows[selected, 4][valid]


def load_yolo_detector(model_dir: Path, metadata: Mapping) -> YOLOv8Detector:
    size = metadata.get("image_size")
    threshold = metadata.get("score_threshold")
    nms_threshold = metadata.get("nms_threshold", 0.45)
    if type(size) is not int or not 32 <= size <= 2048 or size % 32:
        raise ValueError("Kích thước đầu vào của mô hình YOLO không hợp lệ.")
    if any(type(value) not in (int, float) or not 0 < value < 1 for value in (threshold, nms_threshold)):
        raise ValueError("Ngưỡng tin cậy hoặc ngưỡng NMS của mô hình YOLO không hợp lệ.")
    try:
        # Đọc từ vùng nhớ để OpenCV mở được mô hình ở đường dẫn tiếng Việt trên Windows.
        buffer = np.frombuffer((model_dir / "model.onnx").read_bytes(), dtype=np.uint8)
        net = cv2.dnn.readNetFromONNX(buffer)
        net.setPreferableBackend(cv2.dnn.DNN_BACKEND_OPENCV)
        net.setPreferableTarget(cv2.dnn.DNN_TARGET_CPU)
    except (OSError, cv2.error) as error:
        raise ValueError("Không mở được mô hình YOLOv8n đã lưu.") from error
    return YOLOv8Detector(net, size, threshold, nms_threshold)
