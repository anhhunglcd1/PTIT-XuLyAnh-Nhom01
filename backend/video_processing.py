import csv
import math
import time
from collections.abc import Callable, Generator
from concurrent.futures import CancelledError
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from threading import Event

import cv2
import numpy as np

from .image_processing import (
    AI_LABEL, AI_METHOD, MASK_PREVIEW_OPERATIONS, FramePreview, ImageSettings, ObjectDetector, Preprocessor,
    draw_detections, write_previews,
)
from .tracker import FishTracker


METHOD_LABELS = {"FrameDiff": "Frame Differencing", "MOG2": "MOG2", AI_METHOD: AI_LABEL}
MOTION_STAGES = {"mask", "opened", "cleaned", *MASK_PREVIEW_OPERATIONS}
REPLAY_STAGES = {"gray", "clahe", "filtered", *MOTION_STAGES}


@dataclass(frozen=True)
class VideoSettings:
    diff_threshold: int = 25
    mog_threshold: float = 16
    max_distance: float = 50
    max_lost: int = 10
    line_percent: float = 50
    warmup_seconds: float = 1
    preview_frame: int | None = None

    def __post_init__(self):
        if not 0 <= self.diff_threshold <= 255:
            raise ValueError("Ngưỡng hiệu khung phải từ 0 đến 255.")
        if not math.isfinite(self.mog_threshold) or self.mog_threshold <= 0:
            raise ValueError("Ngưỡng MOG2 phải là số dương.")
        if not math.isfinite(self.max_distance) or self.max_distance <= 0 or self.max_lost < 0:
            raise ValueError("Khoảng ghép tâm phải dương và số frame mất dấu không được âm.")
        if not 0 < self.line_percent < 100:
            raise ValueError("Vị trí vạch phải nằm giữa 0% và 100% chiều rộng.")
        if not math.isfinite(self.warmup_seconds) or self.warmup_seconds < 0:
            raise ValueError("Thời gian khởi tạo phải là số giây không âm.")
        if self.preview_frame is not None and self.preview_frame < 0:
            raise ValueError("Chỉ số frame xem trước không được âm.")


@dataclass(frozen=True)
class VideoInfo:
    width: int
    height: int
    fps: float
    total_frames: int

    @property
    def duration(self) -> float:
        return self.total_frames / self.fps


@dataclass(frozen=True)
class VideoProgress:
    method: str
    method_index: int
    method_total: int
    frames_read: int
    info: VideoInfo
    initializing: bool
    detected: int
    counted: int
    preview: FramePreview


@dataclass(frozen=True)
class MethodResult:
    method: str
    first_frame: int
    analyzed_frames: int
    preview_frame: int
    counted: int
    processing_fps: float
    info: VideoInfo
    peak_detected: int = 0
    frames_with_detections: int = 0


@dataclass(frozen=True)
class VideoResult:
    source: Path
    methods: tuple[MethodResult, ...]
    sample_frames: tuple[int, ...]


@contextmanager
def open_video(source: Path):
    capture = cv2.VideoCapture(str(source))
    try:
        if not capture.isOpened():
            raise ValueError(f"Không mở được video {source.name}. Hãy kiểm tra định dạng hoặc codec.")
        yield capture
    finally:
        capture.release()


def read_video_frame(capture: cv2.VideoCapture, frame_index: int) -> np.ndarray:
    if not capture.set(cv2.CAP_PROP_POS_FRAMES, frame_index):
        raise ValueError(f"Không tua được đến frame {frame_index}.")
    ok, frame = capture.read()
    if not ok:
        raise ValueError(f"Không đọc được frame {frame_index}.")
    return frame


def frame_difference(previous: np.ndarray | None, current: np.ndarray, threshold: int) -> np.ndarray:
    if previous is None:
        return np.zeros_like(current)
    difference = cv2.absdiff(previous, current)
    _, mask = cv2.threshold(difference, threshold, 255, cv2.THRESH_BINARY)
    return mask


def make_motion_mask(method: str, settings: VideoSettings) -> Callable[[np.ndarray], np.ndarray]:
    if method == "MOG2":
        background = cv2.createBackgroundSubtractorMOG2(
            history=500, varThreshold=settings.mog_threshold, detectShadows=False
        )
        return background.apply

    previous = None

    def difference(filtered: np.ndarray) -> np.ndarray:
        nonlocal previous
        mask = frame_difference(previous, filtered, settings.diff_threshold)
        previous = filtered
        return mask

    return difference


def replay_video_stage(
    source: Path, image_settings: ImageSettings, settings: VideoSettings,
    method: str, stage: str, index: int, stop: Event | None = None,
) -> Generator[np.ndarray, None, None]:
    if method not in METHOD_LABELS or stage not in REPLAY_STAGES or index < 0:
        raise ValueError("Bước hoặc chỉ số khung hình không hợp lệ.")
    if (method == AI_METHOD and stage != "gray") or (stage == "clahe" and not image_settings.use_clahe):
        raise ValueError("Bước xử lý không có trong lượt này.")

    preprocessor = None if stage == "gray" else Preprocessor(image_settings)
    make_mask = make_motion_mask(method, settings) if stage in MOTION_STAGES else None
    start = index
    if make_mask is not None:
        # Frame Differencing dùng một khung trước, MOG2 học nền từ đầu video.
        start = 0 if method == "MOG2" else max(0, index - 1)

    with open_video(source) as capture:
        if start:
            frame = read_video_frame(capture, start)
        else:
            ok, frame = capture.read()
            if not ok:
                raise ValueError("Không đọc được khung hình đầu tiên.")

        position = start
        while stop is None or not stop.is_set():
            if preprocessor is None:
                yield cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            else:
                _, enhanced, filtered = preprocessor.prepare_stages(frame)
                if make_mask is None:
                    yield enhanced if stage == "clahe" else filtered
                else:
                    mask = make_mask(filtered)
                    if position >= index:
                        if stage in MASK_PREVIEW_OPERATIONS:
                            yield MASK_PREVIEW_OPERATIONS[stage](mask, preprocessor.kernel)
                        elif stage == "mask":
                            yield mask
                        else:
                            opened, cleaned = preprocessor.clean(mask)
                            yield opened if stage == "opened" else cleaned

            position += 1
            ok, frame = capture.read()
            if not ok:
                if position <= index:
                    raise ValueError(f"Không đọc được frame {index}.")
                break


def annotate_video(frame: np.ndarray, line_x: int, initializing: bool, detected: int, counted: int) -> None:
    color = (45, 205, 250)
    scale = max(1, frame.shape[1] / 1280)
    cv2.line(frame, (line_x, 0), (line_x, frame.shape[0] - 1), color, round(2 * scale))
    labels = ["Initializing..."] if initializing else [f"Detected: {detected}", f"Counted: {counted}"]
    for index, label in enumerate(labels):
        point = (round(9 * scale), round((21 + 22 * index) * scale))
        font_scale = 0.58 * scale
        cv2.putText(frame, label, point, cv2.FONT_HERSHEY_SIMPLEX, font_scale,
                    (20, 25, 28), round(4 * scale), cv2.LINE_AA)
        cv2.putText(frame, label, point, cv2.FONT_HERSHEY_SIMPLEX, font_scale,
                    color, round(scale), cv2.LINE_AA)


def check_cancelled(cancel: Event | None) -> None:
    if cancel is not None and cancel.is_set():
        raise CancelledError()


def _process_method(
    source: Path,
    output: Path,
    image_settings: ImageSettings,
    settings: VideoSettings,
    method: str,
    method_index: int,
    method_total: int,
    on_progress: Callable[[VideoProgress], None] | None,
    cancel: Event | None,
    detector: ObjectDetector | None,
) -> MethodResult:
    check_cancelled(cancel)
    start = time.perf_counter()
    with open_video(source) as capture:
        fps = capture.get(cv2.CAP_PROP_FPS)
        ok, frame = capture.read()
        if not ok or not math.isfinite(fps) or fps <= 0:
            raise ValueError("Video không có khung hình hoặc FPS hợp lệ.")
        height, width = frame.shape[:2]
        reported_frames = capture.get(cv2.CAP_PROP_FRAME_COUNT)
        total_frames = int(reported_frames) if math.isfinite(reported_frames) and reported_frames > 0 else 0
        info = VideoInfo(width, height, fps, total_frames)
        warmup = 0 if detector is not None else max(1, round(fps * settings.warmup_seconds))
        preview_frame = warmup if settings.preview_frame is None else settings.preview_frame
        preview_at_peak = detector is not None and settings.preview_frame is None
        tracker = FishTracker(int(width * settings.line_percent / 100), settings.max_distance, settings.max_lost)
        preprocessor = None if detector is not None else Preprocessor(image_settings)
        make_mask = None if detector is not None else make_motion_mask(method, settings)

        # Các codec MP4 thường cần chiều rộng và chiều cao chẵn.
        pad_height, pad_width = height % 2, width % 2
        writer = cv2.VideoWriter(
            str(output / f"{method}.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), fps,
            (width + pad_width, height + pad_height),
        )
        frame_index = 0
        peak_detected = 0
        frames_with_detections = 0
        last_update = 0.0
        selected_preview = None
        try:
            if not writer.isOpened():
                raise OSError("Không tạo được tệp MP4 kết quả.")
            with (output / f"{method}.csv").open("w", encoding="utf-8", newline="") as stream:
                rows = csv.writer(stream)
                rows.writerow(("Frame", "Time", "Detected", "Counted"))
                while ok:
                    check_cancelled(cancel)
                    if frame.shape[:2] != (height, width):
                        raise ValueError("Video thay đổi kích thước khung hình giữa chừng.")
                    initializing = frame_index < warmup
                    if detector is not None:
                        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                        enhanced = filtered = mask = opened = cleaned = kernel = None
                        detections = detector(frame)
                    else:
                        gray, enhanced, filtered = preprocessor.prepare_stages(frame)
                        mask = make_mask(filtered)
                        opened, cleaned = preprocessor.clean(mask)
                        kernel = preprocessor.kernel
                        detections = [] if initializing else preprocessor.detect(cleaned)
                    tracked = [] if initializing else tracker.update(detections)
                    detected, counted = len(detections), len(tracker.counted)
                    if detected:
                        frames_with_detections += 1
                        if detected > peak_detected:
                            peak_detected = detected
                            if preview_at_peak:
                                preview_frame = frame_index
                    annotated = draw_detections(frame, tracked)
                    annotate_video(annotated, tracker.line_x, initializing, detected, counted)
                    preview = FramePreview(
                        frame, gray, filtered, mask, opened, cleaned, annotated, kernel, clahe=enhanced
                    )
                    if frame_index == preview_frame:
                        selected_preview = preview
                    if pad_width or pad_height:
                        annotated = cv2.copyMakeBorder(
                            annotated, 0, pad_height, 0, pad_width, cv2.BORDER_REPLICATE
                        )
                    writer.write(annotated)
                    if not initializing:
                        rows.writerow((frame_index, f"{frame_index / fps:.6f}", detected, counted))
                    frame_index += 1
                    now = time.perf_counter()
                    if on_progress and now - last_update >= 0.15:
                        on_progress(VideoProgress(
                            method, method_index, method_total, frame_index, info,
                            initializing, detected, counted, preview,
                        ))
                        last_update = now
                    ok, frame = capture.read()
        finally:
            writer.release()

    if frame_index <= warmup:
        raise ValueError("Video quá ngắn. Hãy giảm thời gian khởi tạo nền hoặc chọn video dài hơn.")
    if selected_preview is None:
        raise ValueError(f"Video chỉ có {frame_index} frame, không có frame {preview_frame}.")
    speed = frame_index / (time.perf_counter() - start)
    info = VideoInfo(width, height, fps, frame_index)
    check_cancelled(cancel)
    write_previews(output / f"{method}_cac_buoc", selected_preview)
    if on_progress:
        on_progress(VideoProgress(
            method, method_index, method_total, frame_index, info,
            False, detected, counted, preview,
        ))
    return MethodResult(method, warmup, frame_index - warmup, preview_frame, counted, speed, info,
                        peak_detected, frames_with_detections)


def process_video(
    source: Path,
    output: Path,
    image_settings: ImageSettings,
    settings: VideoSettings,
    methods: tuple[str, ...] = ("FrameDiff", "MOG2"),
    on_progress: Callable[[VideoProgress], None] | None = None,
    cancel: Event | None = None,
    *,
    detector: ObjectDetector | None = None,
) -> VideoResult:
    if not methods or len(set(methods)) != len(methods) or any(method not in METHOD_LABELS for method in methods):
        raise ValueError("Phương pháp phân đoạn video không hợp lệ.")
    if AI_METHOD in methods and detector is None:
        raise ValueError("Hãy huấn luyện mô hình trước khi xử lý video bằng AI.")
    output.mkdir(parents=True, exist_ok=True)
    results = tuple(
        _process_method(source, output, image_settings, settings, method, index, len(methods), on_progress, cancel,
                        detector if method == AI_METHOD else None)
        for index, method in enumerate(methods)
    )
    check_cancelled(cancel)
    first = max(result.first_frame for result in results)
    last = min(result.first_frame + result.analyzed_frames - 1 for result in results)
    if last < first:
        raise ValueError("Các lượt xử lý không có khung hình đánh giá chung.")
    samples = np.linspace(first, last, num=min(20, last - first + 1), dtype=int)
    return VideoResult(source, results, tuple(map(int, samples)))
