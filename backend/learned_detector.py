"""Bộ phát hiện tôm/cá học từ các khung gán nhãn trên ảnh."""

import json
import math
from collections.abc import Callable, Sequence
from concurrent.futures import CancelledError
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from threading import Event

import cv2
import numpy as np

from .image_processing import Detection


MODEL_METHOD = "AI"
MODEL_LABEL = "AI HOG + SVM"
MIN_LABELED_IMAGES = 3
MIN_BOXES = 5

_MODEL_VERSION = 2
_WINDOW = (48, 32)
_PADDING = 0.1
_MAX_IMAGE_SIDE = 800
_MAX_SCAN_SIDE = 1600
_STRIDE = (8, 8)

Box = tuple[int, int, int, int]
NormalizedBox = tuple[float, float, float, float]
Progress = Callable[[float, str], None]
Svm = cv2.ml_SVM | cv2.ml_SVMSGD


@dataclass(frozen=True)
class TrainingImage:
    path: Path
    boxes: Sequence[NormalizedBox]


def _hog() -> cv2.HOGDescriptor:
    return cv2.HOGDescriptor(_WINDOW, (16, 16), _STRIDE, (8, 8), 9)


def _progress(step: float, message: str, callback: Progress | None, cancel: Event | None) -> None:
    if cancel is not None and cancel.is_set():
        raise CancelledError
    if callback is not None:
        callback(step, message)


def _working_gray(frame: np.ndarray) -> np.ndarray:
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    height, width = gray.shape
    ratio = min(1.0, _MAX_IMAGE_SIDE / max(width, height))
    if ratio == 1:
        return gray
    size = (max(1, round(width * ratio)), max(1, round(height * ratio)))
    return cv2.resize(gray, size, interpolation=cv2.INTER_AREA)


def _read_sample(sample: TrainingImage) -> tuple[np.ndarray, list[Box]]:
    encoded = np.frombuffer(sample.path.read_bytes(), dtype=np.uint8)
    frame = cv2.imdecode(encoded, cv2.IMREAD_COLOR) if encoded.size else None
    if frame is None:
        raise ValueError(f"Không đọc được ảnh huấn luyện {sample.path.name}.")
    gray = _working_gray(frame)
    boxes = []
    h, w = gray.shape
    for box in sample.boxes:
        try:
            x, y, width, height = map(float, box)
        except (ValueError, TypeError, OverflowError):
            raise ValueError(f"Khung gán nhãn không hợp lệ trong {sample.path.name}.") from None
        if not (
            all(math.isfinite(value) for value in (x, y, width, height))
            and x >= 0 and y >= 0 and width > 0 and height > 0
            and x + width <= 1.000001 and y + height <= 1.000001
        ):
            raise ValueError(f"Khung gán nhãn nằm ngoài ảnh {sample.path.name}.")
        left, top = round(x * w), round(y * h)
        right, bottom = min(w, round((x + width) * w)), min(h, round((y + height) * h))
        if right - left < 6 or bottom - top < 6:
            raise ValueError(f"Khung gán nhãn quá nhỏ trong {sample.path.name}. Hãy dùng ảnh rõ hơn hoặc cắt ảnh gần đối tượng.")
        boxes.append((left, top, right - left, bottom - top))
    return gray, boxes


def _expand(box: Box, shape: tuple[int, int], dx: float = 0, dy: float = 0) -> Box:
    x, y, width, height = box
    left = max(0, round(x + width * (dx - _PADDING)))
    top = max(0, round(y + height * (dy - _PADDING)))
    right = min(shape[1], round(x + width * (1 + dx + _PADDING)))
    bottom = min(shape[0], round(y + height * (1 + dy + _PADDING)))
    return left, top, right - left, bottom - top


def _patch(gray: np.ndarray, box: Box) -> np.ndarray:
    x, y, width, height = box
    return cv2.resize(gray[y:y + height, x:x + width], _WINDOW)


def _describe(hog: cv2.HOGDescriptor, patch: np.ndarray) -> np.ndarray:
    return hog.compute(patch).reshape(-1)


def _intersection_ratio(box: Box, other: Box) -> float:
    x, y, width, height = box
    ox, oy, other_width, other_height = other
    overlap_width = max(0, min(x + width, ox + other_width) - max(x, ox))
    overlap_height = max(0, min(y + height, oy + other_height) - max(y, oy))
    return overlap_width * overlap_height / min(width * height, other_width * other_height)


def _background_boxes(
    gray: np.ndarray, boxes: Sequence[Box], sizes: Sequence[tuple[int, int]], rng: np.random.Generator,
) -> list[Box]:
    height, width = gray.shape
    target = min(80, max(16, len(boxes) * 3))
    found = set()
    for _ in range(target * 15):
        if len(found) >= target:
            break
        pw, ph = sizes[rng.integers(len(sizes))]
        factor = rng.uniform(0.75, 1.3)
        pw = min(width, max(6, round(pw * factor)))
        ph = min(height, max(6, round(ph * factor)))
        x = int(rng.integers(0, width - pw + 1))
        y = int(rng.integers(0, height - ph + 1))
        patch = (x, y, pw, ph)
        if all(_intersection_ratio(patch, box) < 0.1 for box in boxes):
            found.add(patch)
    return sorted(found)


def _representative_values(values: Sequence[float], spread: float) -> list[float]:
    candidates = np.quantile(values, (0.15, 0.5, 0.85))
    selected = [float(candidates[1])]
    for value in (float(candidates[0]), float(candidates[2])):
        if all(max(value / other, other / value) >= spread for other in selected):
            selected.append(value)
    return sorted(selected)


def _scale_priors(values: Sequence[float]) -> list[float]:
    small, median, large = np.quantile(values, (0.1, 0.5, 0.9))
    low, high = small * 0.74, min(1.0, large * 1.35)
    steps = max(3, min(8, 1 + math.ceil(math.log(high / low) / math.log(1.22))))
    candidates = [float(median)]
    for size in np.geomspace(low, high, num=steps):
        if all(max(size / candidate, candidate / size) > 1.08 for candidate in candidates):
            candidates.append(float(size))
    return sorted(candidates)


def _window_sizes(shape: tuple[int, int], scales: Sequence[float], aspects: Sequence[float]) -> list[tuple[int, int]]:
    height, width = shape
    dimensions = set()
    for scale in scales:
        side = scale * math.sqrt(width * height)
        for aspect in aspects:
            target_width = max(6, round(side * math.sqrt(aspect)))
            target_height = max(6, round(side / math.sqrt(aspect)))
            if target_width <= width and target_height <= height:
                dimensions.add((target_width, target_height))
    return sorted(dimensions)


def _decision_vector(svm: Svm, solver: str) -> np.ndarray:
    if solver == "sgd":
        return np.append(svm.getWeights().ravel(), np.float32(svm.getShift()))
    rho, alpha, support_indices = svm.getDecisionFunction(0)
    weights = alpha.ravel() @ svm.getSupportVectors()[support_indices.ravel()]
    return np.asarray([*weights, -rho], dtype=np.float32)


def _fit_large(features: np.ndarray, labels: np.ndarray, positive_count: int) -> tuple[Svm, bool]:
    # ASGD giữ chi phí tuyến tính theo số mẫu. Cân lớp khi nền nhiều hơn đối tượng.
    negative_count = len(labels) - positive_count
    if positive_count < negative_count:
        minority = np.arange(positive_count)
        gap = negative_count - positive_count
    else:
        minority = np.arange(positive_count, len(labels))
        gap = positive_count - negative_count
    if gap:
        extra = np.resize(minority, gap)
        features = np.concatenate((features, features[extra]))
        labels = np.concatenate((labels, labels[extra]))
    svm = cv2.ml.SVMSGD_create()
    svm.setOptimalParameters(cv2.ml.SVMSGD_ASGD, cv2.ml.SVMSGD_SOFT_MARGIN)
    svm.setTermCriteria((cv2.TERM_CRITERIA_MAX_ITER | cv2.TERM_CRITERIA_EPS, 200000, 1e-5))
    return svm, svm.train(features, cv2.ml.ROW_SAMPLE, labels.astype(np.float32))


def _fit_small(features: np.ndarray, labels: np.ndarray, positive_count: int) -> tuple[Svm, bool]:
    negative_count = len(labels) - positive_count
    svm = cv2.ml.SVM_create()
    svm.setType(cv2.ml.SVM_C_SVC)
    svm.setKernel(cv2.ml.SVM_LINEAR)
    svm.setC(1)
    svm.setTermCriteria((cv2.TERM_CRITERIA_MAX_ITER | cv2.TERM_CRITERIA_EPS, 1200, 1e-5))
    weights = np.array([len(labels) / (2 * negative_count), len(labels) / (2 * positive_count)], dtype=np.float32)
    svm.setClassWeights(weights)
    return svm, svm.train(features, cv2.ml.ROW_SAMPLE, labels)


def _fit(positives: list[np.ndarray], negatives: list[np.ndarray]) -> tuple[Svm, str, int, np.ndarray, float]:
    features = np.asarray(positives + negatives, dtype=np.float32)
    labels = np.repeat([1, -1], [len(positives), len(negatives)]).astype(np.int32)
    solver = "sgd" if len(labels) > 3500 else "linear"
    solve = _fit_large if solver == "sgd" else _fit_small
    svm, trained = solve(features, labels, len(positives))
    if not trained:
        raise ValueError("Không huấn luyện được mô hình từ các ảnh này.")
    vector = _decision_vector(svm, solver)
    scores = features @ vector[:-1] + vector[-1]
    sign = 1 if scores[labels == 1].mean() > scores[labels == -1].mean() else -1
    positive_scores, negative_scores = scores[labels == 1] * sign, scores[labels == -1] * sign
    if positive_scores.mean() - negative_scores.mean() < 0.05:
        raise ValueError("Các khung đã gán nhãn quá giống nền. Hãy chọn ảnh rõ hơn hoặc vẽ khung sát đối tượng.")
    edge = min(np.quantile(positive_scores, 0.15), np.quantile(negative_scores, 0.98) + 0.2)
    threshold = float(np.clip(edge, 0.0, 0.45))
    return svm, solver, sign, vector * sign, threshold


def _within_frame(x: float, y: float, width: float, height: float, shape: tuple[int, int]) -> Box | None:
    left = max(0, round(x))
    top = max(0, round(y))
    right = min(shape[1], round(x + width))
    bottom = min(shape[0], round(y + height))
    if right <= left or bottom <= top:
        return None
    return left, top, right - left, bottom - top


class LearnedDetector:
    def __init__(self, metadata: dict, decision_vector: np.ndarray):
        self.metadata = metadata
        self._hog = _hog()
        self._hog.setSVMDetector(decision_vector)

    def _candidates(self, gray: np.ndarray, threshold: float) -> list[tuple[Box, float]]:
        # Đổi tỉ lệ ảnh để cửa sổ HOG duyệt các cỡ và dáng đã gặp khi huấn luyện.
        height, width = gray.shape
        windows = _window_sizes(gray.shape, self.metadata["scales"], self.metadata["aspects"])
        dimensions = set()
        matches = []
        win_width, win_height = _WINDOW
        for window_width, window_height in windows:
            scaled_width = width * win_width / window_width
            scaled_height = height * win_height / window_height
            limit = min(1.0, _MAX_SCAN_SIDE / max(scaled_width, scaled_height))
            size = (max(win_width, round(scaled_width * limit)), max(win_height, round(scaled_height * limit)))
            if size in dimensions:
                continue
            dimensions.add(size)
            resampled = cv2.resize(gray, size)
            points, scores = self._hog.detect(resampled, hitThreshold=threshold, winStride=_STRIDE)
            sx, sy = width / size[0], height / size[1]
            for (x, y), score in zip(points, scores):
                box = _within_frame(x * sx, y * sy, win_width * sx, win_height * sy, gray.shape)
                if box:
                    matches.append((box, float(score)))
        return matches

    def detect(self, frame: np.ndarray) -> list[Detection]:
        gray = _working_gray(frame)
        matches = self._candidates(gray, self.metadata["score_threshold"])
        if not matches:
            return []

        boxes, scores = map(list, zip(*matches))
        # Giữ một cửa sổ có điểm tốt nhất cho mỗi vùng chồng lấp.
        kept = cv2.dnn.NMSBoxes(boxes, scores, self.metadata["score_threshold"], 0.3)
        sx, sy = frame.shape[1] / gray.shape[1], frame.shape[0] / gray.shape[0]
        detections = []
        chosen = []
        for index in kept:
            candidate = boxes[int(index)]
            if any(_intersection_ratio(candidate, other) > 0.7 for other in chosen):
                continue
            chosen.append(candidate)
            x, y, width, height = candidate
            padding_x = width * _PADDING / (1 + 2 * _PADDING)
            padding_y = height * _PADDING / (1 + 2 * _PADDING)
            box = _within_frame(
                (x + padding_x) * sx, (y + padding_y) * sy,
                (width - 2 * padding_x) * sx, (height - 2 * padding_y) * sy, frame.shape[:2],
            )
            if box:
                x, y, width, height = box
                detections.append(Detection(box, (x + width // 2, y + height // 2), width * height))
        return detections


def _write_model(directory: Path, svm: Svm, metadata: dict) -> None:
    # Ghi XML qua bộ nhớ để đường dẫn Unicode hoạt động cả trên Windows.
    storage = cv2.FileStorage("", cv2.FILE_STORAGE_WRITE | cv2.FILE_STORAGE_MEMORY | cv2.FILE_STORAGE_FORMAT_XML)
    storage.startWriteStruct("opencv_ml_svm", cv2.FileNode_MAP)
    svm.write(storage)
    storage.endWriteStruct()
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "model.xml").write_text(storage.releaseAndGetString(), encoding="utf-8")
    (directory / "model_info.json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")


def load_detector(model_dir: Path) -> LearnedDetector:
    try:
        metadata = json.loads((model_dir / "model_info.json").read_text(encoding="utf-8"))
        if metadata["version"] != _MODEL_VERSION:
            raise ValueError("Phiên bản mô hình không còn tương thích.")
        solver = metadata["solver"]
        if solver not in ("linear", "sgd") or not all(
            metadata[key] and all(math.isfinite(value) and value > 0 for value in metadata[key])
            for key in ("scales", "aspects")
        ) or not 0 <= metadata["score_threshold"] <= 1 or metadata["sign"] not in (-1, 1):
            raise ValueError("Tham số mô hình không hợp lệ.")
        xml = (model_dir / "model.xml").read_text(encoding="utf-8")
        storage = cv2.FileStorage(xml, cv2.FILE_STORAGE_READ | cv2.FILE_STORAGE_MEMORY)
        try:
            svm = cv2.ml.SVMSGD_create() if solver == "sgd" else cv2.ml.SVM_create()
            svm.read(storage.getFirstTopLevelNode())
        finally:
            storage.release()
        return LearnedDetector(metadata, _decision_vector(svm, solver) * metadata["sign"])
    except (OSError, ValueError, TypeError, KeyError, cv2.error) as error:
        raise ValueError("Không đọc được mô hình AI. Hãy huấn luyện lại.") from error


def train_detector(
    samples: Sequence[TrainingImage], output_dir: Path, *, on_progress: Progress | None = None, cancel: Event | None = None,
) -> dict:
    labeled = sum(bool(sample.boxes) for sample in samples)
    box_count = sum(len(sample.boxes) for sample in samples)
    if labeled < MIN_LABELED_IMAGES or box_count < MIN_BOXES:
        raise ValueError(f"Cần ít nhất {MIN_LABELED_IMAGES} ảnh có khung và {MIN_BOXES} khung tôm/cá để huấn luyện.")

    rng = np.random.default_rng(0)
    hog = _hog()
    positives, negatives, sizes, aspects = [], [], [], []
    shifts = ((0, 0), (0.07, 0), (-0.07, 0), (0, 0.07), (0, -0.07)) if box_count <= 1800 else ((0, 0),)
    for index, sample in enumerate(samples):
        _progress(0.5 * index / len(samples), f"Đọc ảnh {index + 1}/{len(samples)}", on_progress, cancel)
        gray, labels = _read_sample(sample)
        padded = [_expand(box, gray.shape) for box in labels]
        for box, (_, _, width, height) in zip(labels, padded):
            sizes.append(math.sqrt(width * height / gray.size))
            aspects.append(width / height)
            for dx, dy in shifts:
                patch = _patch(gray, _expand(box, gray.shape, dx, dy))
                positives.append(_describe(hog, patch))
                if box_count <= 8000:
                    positives.append(_describe(hog, cv2.flip(patch, 1)))
        if padded:
            windows = [(width, height) for _, _, width, height in padded]
            for patch in _background_boxes(gray, labels, windows, rng):
                negatives.append(_describe(hog, _patch(gray, patch)))

    scales = _scale_priors(sizes)
    aspect_priors = _representative_values(aspects, 1.28)
    for sample in samples:
        if sample.boxes:
            continue
        _progress(0.52, "Lấy mẫu từ ảnh chỉ có nền", on_progress, cancel)
        gray, labels = _read_sample(sample)
        windows = _window_sizes(gray.shape, scales, aspect_priors)
        if windows:
            for patch in _background_boxes(gray, labels, windows, rng):
                negatives.append(_describe(hog, _patch(gray, patch)))
    if len(negatives) < 3:
        raise ValueError("Ảnh gán nhãn chứa quá ít nền. Hãy thêm vài ảnh nền không có tôm/cá.")

    _progress(0.57, "Học đặc trưng hình dạng", on_progress, cancel)
    svm, solver, sign, vector, threshold = _fit(positives, negatives)
    metadata = {"version": _MODEL_VERSION, "scales": scales, "aspects": aspect_priors}
    initial = LearnedDetector(metadata, vector)

    # Học thêm những mảng nền bị mô hình đầu tiên nhầm thành đối tượng.
    indices = np.unique(np.linspace(0, len(samples) - 1, min(16, len(samples)), dtype=int))
    hard_negatives = []
    for step, index in enumerate(indices):
        _progress(0.64 + 0.24 * step / len(indices), "Tìm các vùng nền dễ nhận nhầm", on_progress, cancel)
        gray, labels = _read_sample(samples[index])
        candidates = sorted(initial._candidates(gray, max(-0.1, threshold - 0.2)), key=lambda item: item[1], reverse=True)
        selected = []
        for box, _ in candidates:
            if all(_intersection_ratio(box, label) < 0.1 for label in labels) and all(
                _intersection_ratio(box, other) < 0.55 for other in selected
            ):
                selected.append(box)
                hard_negatives.append(_describe(hog, _patch(gray, box)))
                if len(selected) == 12:
                    break

    _progress(0.91, "Hoàn thiện mô hình", on_progress, cancel)
    if hard_negatives:
        negatives.extend(hard_negatives)
        svm, solver, sign, _, threshold = _fit(positives, negatives)
    metadata.update(
        algorithm=MODEL_LABEL, trained_at=datetime.now(timezone.utc).isoformat(timespec="seconds"),
        image_count=len(samples), labeled_image_count=labeled, box_count=box_count,
        positive_samples=len(positives), negative_samples=len(negatives),
        solver=solver, sign=sign, score_threshold=threshold,
    )
    _progress(0.98, "Lưu mô hình", on_progress, cancel)
    _write_model(output_dir, svm, metadata)
    _progress(1, "Đã huấn luyện", on_progress, None)
    return metadata
