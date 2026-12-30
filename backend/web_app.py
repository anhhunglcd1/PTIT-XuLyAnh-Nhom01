import csv
import json
import math
import re
import tempfile
import time
from collections.abc import Generator, Iterator, Mapping
from concurrent.futures import CancelledError, ThreadPoolExecutor
from contextlib import closing as close_generator
from dataclasses import asdict, dataclass, field
from pathlib import Path
from threading import Event, Lock
from uuid import uuid4
from zipfile import ZIP_DEFLATED, ZipFile

import cv2
import numpy as np
from flask import Flask, Response, abort, render_template, request, send_file, send_from_directory
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from werkzeug.datastructures import FileStorage

from . import PROJECT_ROOT
from .evaluation import evaluate_video, export_video_report
from .image_processing import (
    AI_LABEL, AI_METHOD, STAGE_FILENAMES, FramePreview, ImageSettings,
    ObjectDetector, preview_images, process_image, read_color_image,
)
from .learned_detector import MIN_BOXES, MIN_LABELED_IMAGES, TrainingImage, load_detector, train_detector
from .video_processing import (
    METHOD_LABELS, REPLAY_STAGES, VideoInfo, VideoProgress, VideoSettings, check_cancelled,
    open_video, process_video, read_video_frame, replay_video_stage,
)
from .yolo_detector import YOLO_BACKEND, YOLO_LABEL, load_yolo_detector


IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png"}
IMAGE_METHODS = {"otsu": "Otsu", "adaptive": "Adaptive Threshold", "ai": AI_LABEL, "yolo": YOLO_LABEL}
VIDEO_METHODS = {
    "both": ("FrameDiff", "MOG2"), "frame-diff": ("FrameDiff",), "mog2": ("MOG2",),
    "ai": (AI_METHOD,), "yolo": (AI_METHOD,),
}
AI_METHODS = {"ai", "yolo"}
MODEL_ROLES = {"hog-svm": "hog_id", YOLO_BACKEND: "yolo_id"}
RESULT_RECORD = "web_result.json"
RESULT_ID = re.compile(r"(?:anh|video)_[a-f0-9]{32}")
EVALUATION_ID = re.compile(r"danh_gia_[0-9]+_[a-f0-9]{32}")
MODEL_ID = re.compile(r"[a-f0-9]{32}")
MODEL_RECORD = "web_model.json"
MAX_TRAINING_IMAGES = 80
MAX_TRAINING_BOXES = 2000
MAX_TRAINING_BYTES = 120 * 1024 * 1024

PixelBox = tuple[int, int, int, int]


@dataclass(frozen=True)
class VideoSource:
    path: Path
    name: str
    info: VideoInfo
    preview: bytes
    storage: tempfile.TemporaryDirectory


@dataclass
class VideoJob:
    source: VideoSource
    image_settings: ImageSettings
    video_settings: VideoSettings
    cancel: Event = field(default_factory=Event)
    lock: Lock = field(default_factory=Lock)
    status: str = "queued"
    detail: dict = field(default_factory=dict)
    previews: dict[str, bytes] = field(default_factory=dict)
    result: dict | None = None
    error: str | None = None


@dataclass
class TrainingJob:
    cancel: Event = field(default_factory=Event)
    lock: Lock = field(default_factory=Lock)
    status: str = "queued"
    fraction: float = 0
    message: str = "Đang chờ huấn luyện."
    model: dict | None = None
    error: str | None = None


def number(payload: Mapping, name: str, default, convert):
    value = payload.get(name)
    if value is None or value == "":
        return default
    try:
        if isinstance(value, bool) or (convert is int and isinstance(value, float) and not value.is_integer()):
            raise ValueError()
        return convert(value)
    except (TypeError, ValueError, OverflowError):
        raise ValueError(f"Giá trị cho {name} không hợp lệ.") from None


def image_settings(payload: Mapping) -> ImageSettings:
    clahe = str(payload.get("use_clahe", "false")).lower()
    if clahe not in {"", "false", "0", "off", "true", "1", "on"}:
        raise ValueError("Giá trị bật CLAHE không hợp lệ.")
    return ImageSettings(
        blur_size=number(payload, "blur_size", 5, int),
        morph_size=number(payload, "morph_size", 5, int),
        min_area=number(payload, "min_area", 100, int),
        max_area=number(payload, "max_area", 0, int),
        use_clahe=clahe in {"true", "1", "on"},
    )


def video_settings(payload: Mapping, *, ai: bool = False) -> VideoSettings:
    return VideoSettings(
        diff_threshold=25 if ai else number(payload, "diff_threshold", 25, int),
        mog_threshold=16 if ai else number(payload, "mog_threshold", 16, float),
        max_distance=number(payload, "max_distance", 50, float),
        max_lost=number(payload, "max_lost", 10, int),
        line_percent=number(payload, "line_percent", 50, float),
        warmup_seconds=0 if ai else number(payload, "warmup_seconds", 1, float),
        preview_frame=number(payload, "preview_frame", None, int),
    )


def upload_file(extensions: set[str]) -> tuple[FileStorage, str]:
    upload = request.files.get("file")
    return upload, upload_name(upload, extensions)


def upload_name(upload: FileStorage | None, extensions: set[str]) -> str:
    if upload is None or not upload.filename:
        raise ValueError("Hãy chọn tệp để tiếp tục.")
    name = upload.filename.replace("\\", "/").rsplit("/", 1)[-1]
    if Path(name).suffix.lower() not in extensions:
        raise ValueError(f"Định dạng được hỗ trợ là {', '.join(sorted(extensions))}.")
    return name


def training_uploads() -> tuple[list[FileStorage], list[list[PixelBox]]]:
    uploads = request.files.getlist("images")
    if not MIN_LABELED_IMAGES <= len(uploads) <= MAX_TRAINING_IMAGES:
        raise ValueError(f"Chọn từ {MIN_LABELED_IMAGES} đến {MAX_TRAINING_IMAGES} ảnh huấn luyện.")
    try:
        labels = json.loads(request.form.get("labels", ""))
    except json.JSONDecodeError:
        raise ValueError("Nhãn khung bao cần được gửi cùng bộ ảnh.") from None
    if not isinstance(labels, list) or len(labels) != len(uploads):
        raise ValueError("Số mục nhãn phải trùng với số ảnh huấn luyện.")
    boxes_by_image = []
    for boxes in labels:
        if not isinstance(boxes, list):
            raise ValueError("Mỗi ảnh cần có danh sách khung bao hoặc được xác nhận là ảnh nền.")
        for box in boxes:
            if (not isinstance(box, list) or len(box) != 4 or any(type(value) is not int for value in box)
                    or min(box[:2]) < 0 or min(box[2:]) <= 0):
                raise ValueError("Khung bao cần tọa độ pixel hợp lệ gồm x, y, chiều rộng và chiều cao.")
        boxes_by_image.append([tuple(box) for box in boxes])

    total = sum(map(len, boxes_by_image))
    if sum(bool(boxes) for boxes in boxes_by_image) < MIN_LABELED_IMAGES or total < MIN_BOXES:
        raise ValueError(f"Đánh dấu ít nhất {MIN_BOXES} khung bao trên {MIN_LABELED_IMAGES} ảnh có tôm/cá.")
    if total > MAX_TRAINING_BOXES:
        raise ValueError(f"Mỗi lần huấn luyện hỗ trợ tối đa {MAX_TRAINING_BOXES} khung bao.")
    return uploads, boxes_by_image


def save_upload(upload: FileStorage, name: str, directory: Path) -> Path:
    # Giữ tên tiếng Việt và thay ký tự không được dùng trong tên tệp Windows.
    name = re.sub(r'[<>:"/\\|?*\x00-\x1f]', "_", name).strip()
    if re.fullmatch(r"(?i:CON|PRN|AUX|NUL|COM[1-9¹²³]|LPT[1-9¹²³])", name.split(".", 1)[0]):
        name = f"_{name}"
    path = directory / name
    upload.save(path)
    return path


def encode_jpeg(frame) -> bytes:
    height, width = frame.shape[:2]
    scale = min(1, 960 / max(height, width))
    if scale < 1:
        frame = cv2.resize(frame, (max(1, round(width * scale)), max(1, round(height * scale))),
                           interpolation=cv2.INTER_AREA)
    ok, encoded = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 82])
    if not ok:
        raise OSError("Không tạo được ảnh xem trước.")
    return encoded.tobytes()


def video_metadata(path: Path) -> tuple[VideoInfo, bytes]:
    with open_video(path) as capture:
        ok, frame = capture.read()
        fps = capture.get(cv2.CAP_PROP_FPS)
        total = capture.get(cv2.CAP_PROP_FRAME_COUNT)
    if not ok or not math.isfinite(fps) or fps <= 0:
        raise ValueError("Video không có khung hình hoặc FPS hợp lệ.")
    height, width = frame.shape[:2]
    info = VideoInfo(width, height, fps, int(total) if math.isfinite(total) and total > 0 else 0)
    return info, encode_jpeg(frame)


def info_json(info: VideoInfo) -> dict:
    return {**asdict(info), "duration": info.duration if info.total_frames else None}


def live_previews(preview: FramePreview) -> dict[str, bytes]:
    return {key: encode_jpeg(frame) for key, frame in preview_images(preview)}


def jpeg_response(data: bytes) -> Response:
    return Response(data, mimetype="image/jpeg", headers={"Cache-Control": "no-store"})


def playback_frame(capture, index: int):
    if index:
        return read_video_frame(capture, index)
    ok, frame = capture.read()
    if not ok:
        raise ValueError("Không đọc được khung hình đầu tiên.")
    return frame


def stream_frames(frames: Generator[np.ndarray, None, None], fps: float, index: int) -> Iterator[bytes]:
    interval = 1 / max(1, fps)
    next_frame = None
    # Đóng iterator nguồn để giải phóng VideoCapture khi trình duyệt dừng phát.
    with close_generator(frames):
        for position, frame in enumerate(frames, start=index):
            if next_frame is None:
                next_frame = time.perf_counter()
            time.sleep(max(0, next_frame - time.perf_counter()))
            jpeg = encode_jpeg(frame)
            header = (f"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: {len(jpeg)}\r\n"
                      f"X-Frame-Index: {position}\r\n\r\n")
            yield header.encode("ascii") + jpeg + b"\r\n"
            next_frame += interval
    yield b"--frame--\r\n"


def stream_video(path: Path, index: int) -> Iterator[bytes]:
    with open_video(path) as capture:
        def frames():
            yield playback_frame(capture, index)
            while True:
                ok, frame = capture.read()
                if not ok:
                    break
                yield frame

        yield from stream_frames(frames(), capture.get(cv2.CAP_PROP_FPS), index)


def mjpeg_response(parts: Iterator[bytes]) -> Response:
    return Response(parts, mimetype="multipart/x-mixed-replace; boundary=frame", headers={"Cache-Control": "no-store"})


def frame_index(info: Mapping) -> int:
    index = number(request.args, "index", 0, int)
    total = info["total_frames"]
    if index < 0 or (total and index >= total):
        raise ValueError("Chỉ số frame nằm ngoài phạm vi video.")
    return index


def serve_preview(path: Path, info: Mapping, stream: bool = False) -> Response:
    index = frame_index(info)
    if stream:
        return mjpeg_response(stream_video(path, index))
    with open_video(path) as capture:
        return jpeg_response(encode_jpeg(playback_frame(capture, index)))


def stage_urls(directory: Path, files_url: str) -> dict[str, str]:
    return {key: f"{files_url}/{name}" for key, name in STAGE_FILENAMES.items() if (directory / name).is_file()}


def download_files(files_url: str, names) -> list[dict]:
    return [{"name": name, "url": f"{files_url}/{name}?download=1"} for name in names]


def export_response(path: Path, filename: str) -> Response:
    # Gói những tệp đã xuất, dùng ổ đĩa tạm nếu ZIP lớn hơn bộ đệm.
    archive = tempfile.SpooledTemporaryFile(max_size=8 * 1024 * 1024)
    try:
        with ZipFile(archive, "w", compression=ZIP_DEFLATED) as bundle:
            for item in sorted(path.rglob("*")):
                relative = item.relative_to(path)
                if item.is_file() and not any(part.startswith(".") for part in relative.parts):
                    if item.name != RESULT_RECORD:
                        bundle.write(item, relative)
        archive.seek(0)
        return send_file(archive, mimetype="application/zip", as_attachment=True, download_name=filename)
    except Exception:
        archive.close()
        raise


def write_record(path: Path, result: dict) -> None:
    (path / RESULT_RECORD).write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")


def read_model_selection(models: Path) -> dict:
    pointer = models / "active.json"
    return json.loads(pointer.read_text(encoding="utf-8")) if pointer.is_file() else {}


def read_model_record(models: Path, model_id: str | None) -> dict:
    if not isinstance(model_id, str) or not MODEL_ID.fullmatch(model_id):
        raise ValueError("Mã mô hình AI không hợp lệ.")
    record = models / model_id / MODEL_RECORD
    if not record.is_file():
        raise ValueError("Không tìm thấy mô hình. Vui lòng huấn luyện lại.")
    return json.loads(record.read_text(encoding="utf-8"))


def is_yolo_model(model: Mapping | None) -> bool:
    return model is not None and model.get("backend") == YOLO_BACKEND


def saved_model(models: Path, model_id: str | None) -> dict | None:
    try:
        return read_model_record(models, model_id)
    except ValueError:
        return None


def activate_training_result(
    models: Path, pending: Path, model_id: str, metadata: Mapping, *, video_only: bool = False,
) -> dict:
    if not MODEL_ID.fullmatch(model_id):
        raise ValueError("Mã mô hình AI không hợp lệ.")
    model = {**metadata, "id": model_id, "created_at": metadata["trained_at"],
             "images": metadata["image_count"], "boxes": metadata["box_count"]}
    (pending / MODEL_RECORD).write_text(json.dumps(model, ensure_ascii=False), encoding="utf-8")

    # Chỉ thay mô hình đang dùng khi tất cả tệp của phiên bản mới đã hoàn chỉnh.
    active = models / "active.json"
    selection = read_model_selection(models)
    previous = saved_model(models, selection.get("id"))
    if previous is not None:
        role = MODEL_ROLES.get(previous.get("backend", "hog-svm"))
        if role is not None:
            selection.setdefault(role, selection["id"])
    if video_only and selection:
        selection["video_id"] = model_id
    else:
        selection["id"] = model_id
        role = MODEL_ROLES.get(model.get("backend", "hog-svm"))
        if role is not None:
            selection[role] = model_id
        if "video_id" in selection and not is_yolo_model(saved_model(models, selection["video_id"])):
            selection.pop("video_id")
    pointer = models / f".active_{model_id}.json"
    try:
        pointer.write_text(json.dumps(selection), encoding="utf-8")
        pending.rename(models / model_id)
        pointer.replace(active)
    finally:
        pointer.unlink(missing_ok=True)
    return model


def model_label(model: Mapping | None) -> str:
    return YOLO_LABEL if is_yolo_model(model) else AI_LABEL


def evaluation_chart(output: Path, methods: Mapping[str, str]) -> None:
    with (output / "dem_thu_cong.csv").open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    frames = [int(row["Frame"]) for row in rows]
    figure = Figure(figsize=(9, 4), layout="constrained")
    FigureCanvasAgg(figure)
    axes = figure.subplots()
    axes.plot(frames, [int(row["Manual"]) for row in rows], "o-", label="Đếm tay", color="#444444")
    for method, label in methods.items():
        axes.plot(frames, [int(row[method]) for row in rows], "o--", label=label)
    axes.set(xlabel="Chỉ số frame", ylabel="Số vùng / số đối tượng", title="Đối chiếu với số đếm tay")
    axes.grid(alpha=0.2)
    axes.legend()
    figure.savefig(output / "doi_chieu.png", dpi=140)


def create_app(results_root: Path | None = None) -> Flask:
    app = Flask(__name__, template_folder=PROJECT_ROOT / "templates", static_folder=PROJECT_ROOT / "static")
    app.config["MAX_CONTENT_LENGTH"] = 2 * 1024 * 1024 * 1024
    app.config["TRUSTED_HOSTS"] = ["127.0.0.1", "localhost"]
    results = Path(results_root or PROJECT_ROOT / "results").resolve()
    models = results / ".models"
    sources: dict[str, VideoSource] = {}
    jobs: dict[str, VideoJob] = {}
    training_jobs: dict[str, TrainingJob] = {}
    executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="video")
    training_executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="training")
    closing = Event()
    registry_lock = Lock()
    chart_lock = Lock()
    model_lock = Lock()

    def stop_video_jobs() -> None:
        with registry_lock:
            closing.set()
            for job in jobs.values():
                job.cancel.set()
            for training_job in training_jobs.values():
                training_job.cancel.set()
        executor.shutdown(wait=True, cancel_futures=True)
        training_executor.shutdown(wait=True)
        with registry_lock:
            uploaded_sources = tuple(sources.values())
            sources.clear()
        for source in uploaded_sources:
            source.storage.cleanup()

    app.extensions["stop_video_jobs"] = stop_video_jobs

    def find_source(source_id: str) -> VideoSource:
        with registry_lock:
            source = sources.get(source_id)
        if source is None:
            abort(404, "Hãy chọn lại video đầu vào.")
        return source

    def find_job(job_id: str) -> VideoJob:
        with registry_lock:
            job = jobs.get(job_id)
        if job is None:
            abort(404, "Không tìm thấy lượt xử lý.")
        return job

    def find_result(run_id: str) -> Path:
        if not RESULT_ID.fullmatch(run_id):
            abort(404, "Không tìm thấy kết quả.")
        path = results / run_id
        if not (path / RESULT_RECORD).is_file():
            abort(404, "Không tìm thấy kết quả.")
        return path

    def read_result(path: Path) -> dict:
        result = json.loads((path / RESULT_RECORD).read_text(encoding="utf-8"))
        evaluations = sorted(path.glob(f"danh_gia_*/{RESULT_RECORD}"), reverse=True)
        if evaluations:
            result["evaluation"] = json.loads(evaluations[0].read_text(encoding="utf-8"))
        return result

    def available_models(selection: Mapping) -> dict:
        if not selection:
            return {"model": None}
        active = read_model_record(models, selection["id"])
        response = {"model": active}
        video = read_model_record(models, selection["video_id"]) if "video_id" in selection else None
        if video is not None:
            response["video_model"] = video
        hog_id = selection.get("hog_id", selection["id"])
        hog = active if hog_id == selection["id"] else read_model_record(models, hog_id)
        if hog.get("backend", "hog-svm") == "hog-svm":
            response["hog_model"] = hog
        yolo_id = selection.get("yolo_id", selection["id"])
        yolo = active if yolo_id == selection["id"] else read_model_record(models, yolo_id)
        if not is_yolo_model(yolo):
            yolo = video if is_yolo_model(video) else None
        if yolo is not None:
            response["yolo_model"] = yolo
        if is_yolo_model(video) and video["id"] != yolo["id"]:
            response["yolo_video_model"] = video
        return response

    def require_model(model_id: str | None, *, for_video: bool = False, yolo: bool = False) -> dict:
        with model_lock:
            if model_id is not None:
                model = read_model_record(models, model_id)
            elif yolo:
                available = available_models(read_model_selection(models))
                model = available.get("yolo_video_model") if for_video else None
                model = model or available.get("yolo_model")
            else:
                selection = read_model_selection(models)
                if not selection:
                    raise ValueError("Chưa có mô hình AI. Hãy đến mục Huấn luyện AI và thêm ảnh đã gán nhãn.")
                model_id = selection.get("video_id", selection["id"]) if for_video else selection["id"]
                model = read_model_record(models, model_id)
            if yolo and not is_yolo_model(model):
                raise ValueError("Hãy chọn mô hình YOLOv8n đã huấn luyện.")
            return model

    def load_model_predictor(model: dict | None, *, still_image: bool = False) -> ObjectDetector | None:
        if model is None:
            return None
        directory = models / model["id"]
        backend = model.get("backend", "hog-svm")
        if backend == YOLO_BACKEND:
            detector = load_yolo_detector(directory, model)
            return detector.detect_image if still_image else detector.detect
        if backend == "hog-svm":
            return load_detector(directory).detect
        raise ValueError("Loại mô hình AI đã lưu không được hỗ trợ.")

    def find_training_job(job_id: str) -> TrainingJob:
        with registry_lock:
            job = training_jobs.get(job_id)
        if job is None:
            abort(404, "Không tìm thấy lượt huấn luyện.")
        return job

    def training_response(job_id: str, job: TrainingJob) -> dict:
        with job.lock:
            return {"id": job_id, "status": job.status, "fraction": job.fraction,
                    "message": job.message, "model": job.model, "error": job.error}

    def training_worker(
        job_id: str, job: TrainingJob, storage: tempfile.TemporaryDirectory,
        inputs: list[tuple[Path, str, list[PixelBox]]],
    ) -> None:
        def progress(fraction: float, message: str) -> None:
            check_cancelled(job.cancel)
            with job.lock:
                job.fraction = min(fraction, 0.98)
                job.message = message

        try:
            with storage:
                with job.lock:
                    check_cancelled(job.cancel)
                    job.status = "running"
                samples = []
                for index, (path, name, boxes) in enumerate(inputs):
                    progress(index * 0.1 / len(inputs), f"Đọc ảnh {index + 1}/{len(inputs)}…")
                    try:
                        height, width = read_color_image(path).shape[:2]
                    except (ValueError, cv2.error):
                        raise ValueError(f"Không đọc được ảnh huấn luyện {name}.") from None
                    if any(x + w > width or y + h > height for x, y, w, h in boxes):
                        raise ValueError(f"Khung bao nằm ngoài ảnh {name}.")
                    normalized = tuple((x / width, y / height, w / width, h / height) for x, y, w, h in boxes)
                    samples.append(TrainingImage(path, normalized))

                models.mkdir(parents=True, exist_ok=True)
                with tempfile.TemporaryDirectory(prefix=".dang_huan_luyen_", dir=models) as directory:
                    pending = Path(directory)
                    metadata = train_detector(samples, pending,
                                              on_progress=lambda value, message: progress(0.1 + 0.88 * value, message),
                                              cancel=job.cancel)
                    with job.lock, model_lock:
                        check_cancelled(job.cancel)
                        job.model = activate_training_result(models, pending, job_id, metadata)
                        job.status = "done"
                        job.fraction = 1
                        job.message = "Huấn luyện hoàn tất. Mô hình đã sẵn sàng."
        except CancelledError:
            with job.lock:
                job.status = "cancelled"
                job.message = "Đã dừng huấn luyện."
        except (ValueError, OSError, cv2.error) as error:
            with job.lock:
                job.status = "error"
                job.error = str(error)
        except Exception:
            app.logger.exception("Lỗi khi huấn luyện mô hình %s", job_id)
            with job.lock:
                job.status = "error"
                job.error = "Không huấn luyện được mô hình. Hãy thử lại với bộ ảnh khác."

    def job_response(job_id: str, job: VideoJob) -> dict:
        with job.lock:
            payload = {"id": job_id, "status": job.status, "fraction": 0, **job.detail}
            if job.result is not None:
                payload["result"] = job.result
            if job.error is not None:
                payload["error"] = job.error
            return payload

    def video_worker(run_id: str, job: VideoJob, methods: tuple[str, ...], model: dict | None) -> None:
        source, common, settings = job.source, job.image_settings, job.video_settings
        last_detected = {}
        method_labels = METHOD_LABELS | {AI_METHOD: model_label(model)}

        def progress(update: VideoProgress) -> None:
            check_cancelled(job.cancel)
            images = live_previews(update.preview)
            total = update.info.total_frames
            fraction = None
            if total:
                current = min(update.frames_read / total, 1)
                fraction = min((update.method_index + current) / update.method_total, 0.98)
            live_url = f"/api/jobs/{run_id}/preview"
            revision = f"{update.method}-{update.frames_read}"
            detail = {
                "fraction": fraction, "method": update.method,
                "method_label": method_labels[update.method], "frames_read": update.frames_read,
                "total_frames": total, "initializing": update.initializing,
                "detected": update.detected, "counted": update.counted,
                "stages": {key: f"{live_url}/{key}?v={revision}" for key in images},
            }
            last_detected[update.method] = update.detected
            with job.lock:
                job.detail = detail
                job.previews = images

        try:
            with job.lock:
                check_cancelled(job.cancel)
                job.status = "running"
            results.mkdir(parents=True, exist_ok=True)
            with tempfile.TemporaryDirectory(prefix=".dang_xu_ly_", dir=results) as directory:
                pending = Path(directory)
                detector = load_model_predictor(model)
                report = process_video(source.path, pending, common, settings, methods, progress, job.cancel,
                                       detector=detector)
                check_cancelled(job.cancel)
                with job.lock:
                    job.detail.update(fraction=0.98, reporting=True)
                with chart_lock:
                    check_cancelled(job.cancel)
                    export_video_report(report, pending, common, settings, model_label=method_labels[AI_METHOD],
                                        model_id=model["id"] if model is not None else None)
                run_url = f"/api/results/{run_id}"
                files_url = f"{run_url}/files"
                summary = []
                filenames = ["tong_hop.csv", "so_sanh.png", "dem_tay.csv", "thong_tin.json"]
                for method in report.methods:
                    key = method.method
                    video_url = f"{run_url}/video/{key}"
                    stage_folder = f"{key}_cac_buoc"
                    filenames.extend([f"{key}.mp4", f"{key}.csv"])
                    summary.append({
                        **asdict(method), "info": info_json(method.info), "label": method_labels[key],
                        "detected": last_detected[key],
                        "stages": stage_urls(pending / stage_folder, f"{files_url}/{stage_folder}"),
                        "video_url": f"{files_url}/{key}.mp4", "csv_url": f"{files_url}/{key}.csv?download=1",
                        "frame_url": f"{video_url}/frame", "stream_url": f"{video_url}/play",
                    })
                result = {
                    "id": run_id, "kind": "video", "source": source.name,
                    "info": info_json(report.methods[0].info), "methods": summary,
                    "sample_frames": [{"frame": frame, "url": f"{files_url}/mau_dem_tay/frame_{frame:06d}.jpg"}
                                      for frame in report.sample_frames],
                    "chart_url": f"{files_url}/so_sanh.png", "manual_csv_url": f"{files_url}/dem_tay.csv?download=1",
                    "files": download_files(files_url, filenames), "download_url": f"{run_url}/download",
                }
                if model is not None:
                    result["model_id"] = model["id"]
                write_record(pending, result)
                # Các URL phát bước trung gian chỉ dùng được khi còn tệp gốc trong phiên máy chủ.
                for method in summary:
                    base = f"/api/jobs/{run_id}/video/{method['method']}"
                    method["stage_playback"] = {
                        stage: {"frame_url": f"{base}/{stage}/frame", "stream_url": f"{base}/{stage}/play"}
                        for stage in method["stages"] if stage in REPLAY_STAGES
                    }
                with job.lock:
                    check_cancelled(job.cancel)
                    pending.rename(results / run_id)
                    job.status = "done"
                    job.result = result
                    job.detail.update(fraction=1, reporting=False, stages=summary[-1]["stages"])
        except CancelledError:
            with job.lock:
                job.status = "cancelled"
                job.detail.pop("stages", None)
        except (ValueError, OSError, cv2.error) as error:
            with job.lock:
                job.error = str(error)
                job.status = "error"
                job.detail.pop("stages", None)
        except Exception:
            app.logger.exception("Lỗi khi xử lý video %s", run_id)
            with job.lock:
                job.error = "Không xử lý được video. Hãy thử lại với một tệp khác."
                job.status = "error"
                job.detail.pop("stages", None)
        finally:
            with job.lock:
                job.previews.clear()

    @app.errorhandler(404)
    def not_found(error):
        return {"error": error.description}, 404

    @app.before_request
    def check_post_origin():
        origin = request.headers.get("Origin")
        if request.method == "POST" and origin is not None and origin != request.host_url.rstrip("/"):
            return {"error": "Hãy gửi yêu cầu từ giao diện AquaCount đang mở trên máy này."}, 403

    @app.errorhandler(413)
    def too_large(_error):
        if request.endpoint == "submit_training":
            return {"error": "Bộ ảnh huấn luyện phải nhỏ hơn 120 MB."}, 413
        return {"error": "Yêu cầu tải lên vượt quá giới hạn 2 GB."}, 413

    @app.errorhandler(503)
    def stopping(_error):
        return {"error": "Máy chủ đang dừng."}, 503

    @app.errorhandler(ValueError)
    @app.errorhandler(OverflowError)
    @app.errorhandler(cv2.error)
    def invalid_input(error):
        return {"error": str(error)}, 400

    @app.errorhandler(OSError)
    def disk_error(error):
        return {"error": str(error)}, 500

    @app.get("/")
    def index():
        return render_template("index.html")

    @app.get("/api/health")
    def health():
        return {"status": "ready"}

    @app.get("/api/ai/model")
    def active_ai_model():
        with model_lock:
            return available_models(read_model_selection(models))

    @app.post("/api/ai/train")
    def submit_training():
        request.max_content_length = MAX_TRAINING_BYTES
        uploads, boxes_by_image = training_uploads()
        names = [upload_name(upload, IMAGE_EXTENSIONS) for upload in uploads]
        job_id, job = uuid4().hex, TrainingJob()
        storage = tempfile.TemporaryDirectory(prefix="aquacount_training_")
        try:
            inputs = []
            for index, (upload, name, boxes) in enumerate(zip(uploads, names, boxes_by_image)):
                source = Path(storage.name) / f"{index:03d}{Path(name).suffix.lower()}"
                upload.save(source)
                inputs.append((source, name, boxes))
            with registry_lock:
                if closing.is_set():
                    abort(503)
                for current in training_jobs.values():
                    with current.lock:
                        if current.status in {"queued", "running"}:
                            storage.cleanup()
                            return {"error": "Đang có lượt huấn luyện. Hãy đợi hoàn tất hoặc dừng lượt đó."}, 409
                training_jobs[job_id] = job
                training_executor.submit(training_worker, job_id, job, storage, inputs)
        except Exception:
            storage.cleanup()
            raise
        return {"id": job_id, "status": "queued", "fraction": 0}, 202

    @app.get("/api/ai/jobs/<job_id>")
    def training_status(job_id):
        return training_response(job_id, find_training_job(job_id))

    @app.post("/api/ai/jobs/<job_id>/cancel")
    def cancel_training(job_id):
        job = find_training_job(job_id)
        with job.lock:
            if job.status in {"queued", "running"}:
                job.cancel.set()
                job.message = "Đang dừng huấn luyện…"
        return training_response(job_id, job)

    @app.post("/api/image")
    def submit_image():
        upload, source_name = upload_file(IMAGE_EXTENSIONS)
        selected_method = request.form.get("method", "otsu")
        ai = selected_method in AI_METHODS
        method = IMAGE_METHODS.get(selected_method)
        foreground = request.form.get("foreground", "dark")
        if method is None or (not ai and foreground not in {"dark", "light"}):
            raise ValueError("Phương pháp hoặc cực tính ảnh không hợp lệ.")
        model = require_model(request.form.get("model_id"), yolo=selected_method == "yolo") if ai else None
        detector = load_model_predictor(model, still_image=True)
        settings = ImageSettings() if ai else image_settings(request.form)
        run_id = f"anh_{uuid4().hex}"
        run_url = f"/api/results/{run_id}"
        files_url = f"{run_url}/files"
        results.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory() as input_dir, tempfile.TemporaryDirectory(
            prefix=".dang_xu_ly_", dir=results
        ) as directory:
            source = save_upload(upload, source_name, Path(input_dir))
            pending = Path(directory)
            image = process_image(source, pending, settings, method, foreground == "dark",
                                  detector=detector, detector_label=model_label(model))
            width, height = image.preview.original.shape[1::-1]
            result = {
                "id": run_id, "kind": "image", "source": source_name, "method": image.method,
                "count": image.count, "info": {"width": width, "height": height}, "stages": stage_urls(pending, files_url),
                "files": download_files(files_url, ["ket_qua.png", "dem_anh.csv", "thong_tin.json"]),
                "download_url": f"{run_url}/download",
            }
            metadata = {"source": source_name, "method": image.method, "detected": image.count}
            if model is not None:
                metadata["model_id"] = result["model_id"] = model["id"]
            else:
                metadata.update(foreground=foreground, image_settings=asdict(settings))
            (pending / "thong_tin.json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")
            write_record(pending, result)
            pending.rename(results / run_id)
        return result, 201

    @app.post("/api/video/source")
    def upload_video():
        upload, name = upload_file({".mp4", ".avi", ".mov"})
        storage = tempfile.TemporaryDirectory(prefix="dem_tom_ca_", ignore_cleanup_errors=True)
        try:
            path = save_upload(upload, name, Path(storage.name))
            info, preview = video_metadata(path)
        except Exception:
            storage.cleanup()
            raise
        source_id = uuid4().hex
        with registry_lock:
            sources[source_id] = VideoSource(path, name, info, preview, storage)
        source_url = f"/api/video/source/{source_id}"
        return {"id": source_id, "source": name, "info": info_json(info),
                "preview_url": f"{source_url}/preview", "frame_url": f"{source_url}/frame",
                "stream_url": f"{source_url}/play", "video_url": f"{source_url}/file"}, 201

    @app.get("/api/video/source/<source_id>/preview")
    def source_preview(source_id):
        return jpeg_response(find_source(source_id).preview)

    @app.get("/api/video/source/<source_id>/file")
    def source_file(source_id):
        return send_file(find_source(source_id).path)

    @app.get("/api/video/source/<source_id>/frame")
    @app.get("/api/video/source/<source_id>/play")
    def source_playback(source_id):
        source = find_source(source_id)
        return serve_preview(source.path, asdict(source.info), stream=request.path.endswith("/play"))

    @app.post("/api/video")
    def submit_video():
        payload = request.get_json(silent=True) if request.is_json else request.form
        if not isinstance(payload, Mapping):
            raise ValueError("Tham số xử lý video không hợp lệ.")
        source_id, method = payload.get("source_id"), payload.get("method", "both")
        if not isinstance(source_id, str):
            raise ValueError("Hãy chọn video trước khi bắt đầu xử lý.")
        if not isinstance(method, str) or method not in VIDEO_METHODS:
            raise ValueError("Phương pháp phân đoạn video không hợp lệ.")
        source = find_source(source_id)
        ai = method in AI_METHODS
        model = require_model(payload.get("model_id"), for_video=True, yolo=method == "yolo") if ai else None
        common = ImageSettings() if ai else image_settings(payload)
        settings = video_settings(payload, ai=ai)
        if source.info.total_frames and settings.preview_frame is not None:
            if settings.preview_frame >= source.info.total_frames:
                raise ValueError("Chỉ số frame xem trước nằm ngoài phạm vi video.")
        run_id, job = f"video_{uuid4().hex}", VideoJob(source, common, settings)
        with registry_lock:
            if closing.is_set():
                abort(503)
            jobs[run_id] = job
            executor.submit(video_worker, run_id, job, VIDEO_METHODS[method], model)
        return {"id": run_id, "status": "queued"}, 202

    @app.get("/api/jobs/<job_id>")
    def job_status(job_id):
        return job_response(job_id, find_job(job_id))

    @app.post("/api/jobs/<job_id>/cancel")
    def cancel_job(job_id):
        job = find_job(job_id)
        with job.lock:
            if job.status in {"queued", "running"}:
                job.cancel.set()
                if job.status == "queued":
                    job.status = "cancelled"
        return job_response(job_id, job)

    @app.get("/api/jobs/<job_id>/preview/<stage>")
    def job_preview(job_id, stage):
        job = find_job(job_id)
        with job.lock:
            data = job.previews.get(stage)
            result = job.result
        if data is not None:
            return jpeg_response(data)
        if result is not None:
            last_method = result["methods"][-1]
            if stage in last_method["stages"]:
                return send_from_directory(results / job_id / f"{last_method['method']}_cac_buoc", STAGE_FILENAMES[stage])
        abort(404, "Chưa có ảnh xem trước cho bước này.")

    @app.get("/api/jobs/<job_id>/video/<method>/<stage>/frame")
    @app.get("/api/jobs/<job_id>/video/<method>/<stage>/play")
    def job_stage_playback(job_id, method, stage):
        job = find_job(job_id)
        with job.lock:
            methods = job.result["methods"] if job.result is not None else ()
            result = next((entry for entry in methods if entry["method"] == method), None)
        if result is None or stage not in result["stage_playback"]:
            abort(404, "Bước này không có luồng phát trong lượt xử lý.")
        if closing.is_set():
            abort(503)
        index = frame_index(result["info"])
        frames = replay_video_stage(job.source.path, job.image_settings, job.video_settings, method, stage, index, closing)
        if request.path.endswith("/play"):
            return mjpeg_response(stream_frames(frames, result["info"]["fps"], index))
        with close_generator(frames):
            frame = next(frames, None)
            if frame is None:
                abort(503)
            return jpeg_response(encode_jpeg(frame))

    @app.get("/api/results")
    def list_results():
        records = (record for record in results.glob(f"*/{RESULT_RECORD}") if RESULT_ID.fullmatch(record.parent.name))
        records = sorted(records, key=lambda path: path.stat().st_mtime, reverse=True)
        return [read_result(record.parent) for record in records]

    @app.get("/api/results/<run_id>")
    def get_result(run_id):
        return read_result(find_result(run_id))

    @app.get("/api/results/<run_id>/files/<path:filename>")
    def result_file(run_id, filename):
        if any(part.startswith(".") or part == RESULT_RECORD for part in filename.split("/")):
            abort(404)
        return send_from_directory(find_result(run_id), filename, as_attachment=request.args.get("download") == "1")

    @app.get("/api/results/<run_id>/video/<method>/frame")
    @app.get("/api/results/<run_id>/video/<method>/play")
    def result_playback(run_id, method):
        path = find_result(run_id)
        result = read_result(path)
        info = next((entry["info"] for entry in result.get("methods", ()) if entry["method"] == method), None)
        if info is None:
            abort(404, "Không tìm thấy video kết quả cho phương pháp này.")
        return serve_preview(path / f"{method}.mp4", info, stream=request.path.endswith("/play"))

    @app.get("/api/results/<run_id>/download")
    def download_result(run_id):
        return export_response(find_result(run_id), f"{run_id}.zip")

    def video_evaluation(path: Path, result: dict, pending: Path, evaluation_id: str) -> dict:
        upload, name = upload_file({".csv"})
        run_id = path.name
        evaluation_url = f"/api/results/{run_id}/evaluations/{evaluation_id}"
        files_url = f"/api/results/{run_id}/files"
        with tempfile.TemporaryDirectory() as input_dir:
            labels = save_upload(upload, name, Path(input_dir))
            metrics = evaluate_video(path, labels, pending)
        with chart_lock:
            evaluation_chart(pending, {entry["method"]: entry["label"] for entry in result["methods"]})
        summary = [{"method": method, "mae": float(mae), "frames": int(frames), "accuracy": float(accuracy)}
                   for method, mae, frames, accuracy in metrics.itertuples(index=False, name=None)]
        return {
            "id": evaluation_id, "metrics": summary, "chart_url": f"{files_url}/{evaluation_id}/doi_chieu.png",
            "files": download_files(files_url, [f"{evaluation_id}/{name}" for name in
                                               ("danh_gia.csv", "dem_thu_cong.csv", "doi_chieu.png")]),
            "download_url": f"{evaluation_url}/download",
        }

    @app.post("/api/results/<run_id>/evaluate")
    def submit_evaluation(run_id):
        path = find_result(run_id)
        result = read_result(path)
        evaluation_id = f"danh_gia_{time.time_ns()}_{uuid4().hex}"
        with tempfile.TemporaryDirectory(prefix=".dang_danh_gia_", dir=path) as directory:
            pending = Path(directory)
            if result["kind"] == "image":
                payload = request.get_json(silent=True)
                manual_count = payload.get("manual_count") if isinstance(payload, Mapping) else None
                if type(manual_count) is not int or manual_count < 0:
                    raise ValueError("Số đếm tay phải là số nguyên không âm.")
                detected_count = result["count"]
                evaluation = {
                    "id": evaluation_id, "kind": "image", "manual_count": manual_count,
                    "detected_count": detected_count, "absolute_error": abs(detected_count - manual_count),
                }
            elif result["kind"] == "video":
                evaluation = video_evaluation(path, result, pending, evaluation_id)
            else:
                raise ValueError("Không hỗ trợ đánh giá loại kết quả này.")
            write_record(pending, evaluation)
            pending.rename(path / evaluation_id)
        return evaluation, 201

    @app.get("/api/results/<run_id>/evaluations/<evaluation_id>/download")
    def download_evaluation(run_id, evaluation_id):
        if not EVALUATION_ID.fullmatch(evaluation_id):
            abort(404)
        evaluation = find_result(run_id) / evaluation_id
        if not (evaluation / RESULT_RECORD).is_file():
            abort(404, "Không tìm thấy lượt đánh giá.")
        return export_response(evaluation, f"{evaluation_id}.zip")

    return app
