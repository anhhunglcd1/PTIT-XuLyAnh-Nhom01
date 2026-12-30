import csv
from collections.abc import Callable, Iterable, Iterator
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np


AI_METHOD = "AI"
AI_LABEL = "AI (HOG + SVM)"
STAGE_FILENAMES = {
    "original": "01_anh_goc.png",
    "gray": "02_anh_xam.png",
    "clahe": "02_clahe.png",
    "filtered": "03_tien_xu_ly.png",
    "mask": "04_mat_na_goc.png",
    "erosion": "05_erosion.png",
    "dilation": "06_dilation.png",
    "opened": "07_opening.png",
    "cleaned": "08_closing.png",
    "annotated": "ket_qua.png",
}
MASK_PREVIEW_OPERATIONS = {"erosion": cv2.erode, "dilation": cv2.dilate}


@dataclass(frozen=True)
class ImageSettings:
    blur_size: int = 5
    morph_size: int = 5
    min_area: int = 100
    max_area: int = 0
    use_clahe: bool = False

    def __post_init__(self):
        for size, name in ((self.blur_size, "Gaussian"), (self.morph_size, "Hình thái")):
            if not 1 <= size <= 99 or size % 2 == 0:
                raise ValueError(f"Kernel {name} phải là số lẻ từ 1 đến 99.")
        if self.min_area < 1 or self.max_area < 0:
            raise ValueError("Diện tích tối thiểu phải dương. Nhập 0 nếu bỏ giới hạn tối đa.")
        if self.max_area and self.max_area < self.min_area:
            raise ValueError("Diện tích tối đa phải từ diện tích tối thiểu trở lên.")


@dataclass(frozen=True)
class Detection:
    box: tuple[int, int, int, int]
    center: tuple[int, int]
    area: int


ObjectDetector = Callable[[np.ndarray], list[Detection]]


@dataclass(frozen=True)
class FramePreview:
    original: np.ndarray
    gray: np.ndarray
    filtered: np.ndarray | None
    mask: np.ndarray | None
    opened: np.ndarray | None
    cleaned: np.ndarray | None
    annotated: np.ndarray
    kernel: np.ndarray | None
    clahe: np.ndarray | None = None


@dataclass(frozen=True)
class ImageResult:
    count: int
    method: str
    preview: FramePreview


class Preprocessor:
    def __init__(self, settings: ImageSettings):
        self.settings = settings
        self.clahe = (
            cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)) if settings.use_clahe else None
        )
        self.kernel = cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE, (settings.morph_size, settings.morph_size)
        )

    def prepare(self, frame: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        gray, _, filtered = self.prepare_stages(frame)
        return gray, filtered

    def prepare_stages(self, frame: np.ndarray) -> tuple[np.ndarray, np.ndarray | None, np.ndarray]:
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        enhanced = self.clahe.apply(gray) if self.clahe is not None else None
        blur_size = self.settings.blur_size
        filtered = cv2.GaussianBlur(gray if enhanced is None else enhanced, (blur_size, blur_size), 0)
        return gray, enhanced, filtered

    def clean(self, mask: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        opened = cv2.morphologyEx(mask, cv2.MORPH_OPEN, self.kernel)
        cleaned = cv2.morphologyEx(opened, cv2.MORPH_CLOSE, self.kernel)
        return opened, cleaned

    def detect(self, mask: np.ndarray) -> list[Detection]:
        count, _, stats, centers = cv2.connectedComponentsWithStats(mask, connectivity=8)
        detections = []
        for index in range(1, count):
            x, y, width, height, area = map(int, stats[index])
            if area == mask.size or area < self.settings.min_area:
                continue
            if self.settings.max_area and area > self.settings.max_area:
                continue
            cx, cy = map(int, centers[index])
            detections.append(Detection((x, y, width, height), (cx, cy), area))
        return detections


def draw_detections(
    frame: np.ndarray, labeled: Iterable[tuple[int, Detection]], *, scale: float = 1.0,
) -> np.ndarray:
    image = frame.copy()
    for identifier, detection in labeled:
        x, y, width, height = detection.box
        cv2.rectangle(image, (x, y), (x + width - 1, y + height - 1), (85, 225, 45), round(2 * scale))
        cv2.circle(image, detection.center, round(3 * scale), (30, 70, 240), -1)
        cv2.putText(
            image, f"ID {identifier}", (x, max(y - round(6 * scale), round(14 * scale))),
            cv2.FONT_HERSHEY_SIMPLEX, 0.48 * scale, (85, 225, 45), round(scale), cv2.LINE_AA,
        )
    return image


def write_image(path: Path, image: np.ndarray) -> None:
    ok, encoded = cv2.imencode(path.suffix, image)
    if not ok:
        raise OSError(f"Không ghi được ảnh {path.name}.")
    path.write_bytes(encoded.tobytes())


def preview_images(preview: FramePreview) -> Iterator[tuple[str, np.ndarray]]:
    extra_stages = {}
    if preview.mask is not None and preview.kernel is not None:
        extra_stages = {key: apply(preview.mask, preview.kernel) for key, apply in MASK_PREVIEW_OPERATIONS.items()}
    for key in STAGE_FILENAMES:
        image = extra_stages.get(key, getattr(preview, key, None))
        if image is not None:
            yield key, image


def write_previews(output: Path, preview: FramePreview) -> None:
    output.mkdir(parents=True, exist_ok=True)
    for key, image in preview_images(preview):
        write_image(output / STAGE_FILENAMES[key], image)


def read_color_image(source: Path) -> np.ndarray:
    # Đọc từ bytes để hỗ trợ tên tệp Unicode trên Windows.
    encoded = np.frombuffer(source.read_bytes(), dtype=np.uint8)
    frame = cv2.imdecode(encoded, cv2.IMREAD_COLOR) if encoded.size else None
    if frame is None:
        raise ValueError("Không đọc được ảnh. Hãy chọn ảnh JPG hoặc PNG hợp lệ.")
    return frame


def process_image(
    source: Path,
    output: Path,
    settings: ImageSettings,
    method: str = "Otsu",
    dark_foreground: bool = True,
    *,
    detector: ObjectDetector | None = None,
    detector_label: str = AI_LABEL,
) -> ImageResult:
    frame = read_color_image(source)
    if detector is not None:
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        detections = detector(frame)
        annotated = draw_detections(frame, enumerate(detections, start=1), scale=max(1, min(frame.shape[:2]) / 720))
        preview = FramePreview(frame, gray, None, None, None, None, annotated, None)
        method = detector_label
    else:
        detections, preview = segment_image(frame, settings, method, dark_foreground)
    write_previews(output, preview)
    with (output / "dem_anh.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("File", "Method", "Count"))
        writer.writerow((source.name, method, len(detections)))
    return ImageResult(len(detections), method, preview)


def segment_image(
    frame: np.ndarray, settings: ImageSettings, method: str, dark_foreground: bool
) -> tuple[list[Detection], FramePreview]:
    preprocessor = Preprocessor(settings)
    gray, enhanced, filtered = preprocessor.prepare_stages(frame)
    threshold_type = cv2.THRESH_BINARY_INV if dark_foreground else cv2.THRESH_BINARY
    if method == "Otsu":
        _, mask = cv2.threshold(filtered, 0, 255, threshold_type | cv2.THRESH_OTSU)
    elif method == "Adaptive Threshold":
        max_block = min(31, *filtered.shape)
        block_size = max_block if max_block % 2 else max_block - 1
        if block_size < 3:
            raise ValueError("Ảnh phải rộng và cao ít nhất 3 pixel để dùng Adaptive Threshold.")
        offset = 5 if dark_foreground else -5
        mask = cv2.adaptiveThreshold(
            filtered, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, threshold_type, block_size, offset
        )
    else:
        raise ValueError("Phương pháp phân đoạn ảnh không hợp lệ.")

    opened, cleaned = preprocessor.clean(mask)
    detections = preprocessor.detect(cleaned)
    annotated = draw_detections(frame, enumerate(detections, start=1))
    preview = FramePreview(frame, gray, filtered, mask, opened, cleaned, annotated, preprocessor.kernel, clahe=enhanced)
    return detections, preview
