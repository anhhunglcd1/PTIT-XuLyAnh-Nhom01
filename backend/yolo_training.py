"""Huấn luyện YOLOv8n trên tập ảnh hoặc khung hình đã gán nhãn cho AquaCount."""

import argparse
import hashlib
import json
import math
import os
import shutil
import sys
import tempfile
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

from . import PROJECT_ROOT
from .public_training import SEED, metrics, read_frame, write_json
from .web_app import activate_training_result


SPLITS = {"train": "train", "valid": "val", "test": "test"}
BACKEND = "yolov8-onnx"


def load_manifest(data_dir: Path, manifest: Path | None = None) -> tuple[dict, str]:
    manifest = manifest or data_dir / "manifest.json"
    if not manifest.is_file():
        raise ValueError(f"Không tìm thấy tệp mô tả dữ liệu huấn luyện {manifest}.")
    raw = manifest.read_bytes()
    return json.loads(raw), hashlib.sha256(raw).hexdigest()


def yolo_label(box: list) -> str:
    x, y, width, height = map(float, box)
    if not (all(math.isfinite(value) for value in (x, y, width, height)) and x >= 0 and y >= 0
            and width > 0 and height > 0 and x + width <= 1.000001 and y + height <= 1.000001):
        raise ValueError(f"Nhãn huấn luyện không hợp lệ: {box}")
    return f"0 {x + width / 2:.9f} {y + height / 2:.9f} {width:.9f} {height:.9f}"


def materialize_dataset(source: Path, dataset: dict, output: Path) -> Path:
    rows = dataset["records"]
    if any(split not in {row["split"] for row in rows} for split in SPLITS):
        raise ValueError("Manifest cần có đủ tập huấn luyện, kiểm tra tham số và kiểm thử độc lập.")
    for split in SPLITS.values():
        for kind in ("images", "labels"):
            (output / kind / split).mkdir(parents=True, exist_ok=True)

    for index, record in enumerate(rows):
        split = SPLITS[record["split"]]
        image = (source / record["image"]).resolve()
        if not image.is_relative_to(source) or image.suffix.lower() not in {".jpg", ".jpeg", ".png"}:
            raise ValueError(f"Tệp ảnh trong manifest không hợp lệ: {record['image']}")
        stem = f"{index:05d}"
        target = output / "images" / split / f"{stem}{image.suffix.lower()}"
        shutil.copyfile(image, target)
        labels = [yolo_label(box) for box in record["boxes"]]
        label_path = output / "labels" / split / f"{stem}.txt"
        label_path.write_text("\n".join(labels) + ("\n" if labels else ""), encoding="ascii")

    configuration = output / "dataset.yaml"
    # JSON cũng là YAML hợp lệ và giữ nguyên tên đường dẫn Unicode trên Windows.
    configuration.write_text(json.dumps({
        "path": output.as_posix(), "train": "images/train", "val": "images/val", "test": "images/test",
        "names": ["tom_ca"],
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    return configuration


def open_yolo(work_dir: Path):
    # Không dùng hoặc sửa cấu hình Ultralytics của người dùng.
    os.environ["YOLO_CONFIG_DIR"] = str(work_dir / "config")
    os.environ["YOLO_AUTOINSTALL"] = "false"
    os.environ["WANDB_MODE"] = "disabled"
    from ultralytics import YOLO, settings

    local_only = ("sync", "hub", "clearml", "comet", "dvc", "mlflow", "neptune", "raytune", "tensorboard", "wandb")
    settings.update({name: False for name in local_only if name in settings})
    return YOLO


def fine_tune(yolo, weights: Path, config: Path, options, work_dir: Path) -> tuple[Path, Path]:
    model = yolo(str(weights), task="detect")
    model.train(
        data=str(config), project=str(work_dir / "runs"), name="aquacount", exist_ok=True,
        pretrained=True, single_cls=True, epochs=options.epochs, imgsz=options.image_size,
        batch=options.batch, device=options.device, workers=options.workers, seed=SEED,
        amp=False, cache=False, plots=False, patience=options.epochs,
        close_mosaic=min(5, max(1, options.epochs // 4)),
    )
    checkpoint = Path(model.trainer.best)
    if not checkpoint.is_file():
        raise RuntimeError("Không tìm thấy checkpoint tốt nhất sau huấn luyện.")
    return checkpoint, Path(model.trainer.save_dir) / "results.csv"


def publish_model(yolo, checkpoint: Path, metrics_csv: Path | None, manifest: dict, digest: str, options) -> dict:
    from .yolo_detector import load_yolo_detector

    model = yolo(str(checkpoint), task="detect")
    if len(model.names) != 1:
        raise ValueError("Checkpoint phải có một lớp chung cho tôm/cá.")
    onnx_path = Path(model.export(
        format="onnx", imgsz=options.image_size, opset=12, dynamic=False,
        simplify=False, nms=False, batch=1, device="cpu",
    ))

    records = manifest["records"]
    train_rows = [row for row in records if row["split"] == "train"]
    counts = Counter(f"{row['source']}/{row['split']}" for row in records)
    metadata = {
        "backend": BACKEND, "algorithm": "YOLOv8n", "image_size": options.image_size,
        "trained_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "image_count": len(train_rows), "labeled_image_count": sum(bool(row["boxes"]) for row in train_rows),
        "box_count": sum(len(row["boxes"]) for row in train_rows), "score_threshold": 0.25,
    }
    models = options.results / ".models"
    models.mkdir(parents=True, exist_ok=True)
    model_id = uuid4().hex
    with tempfile.TemporaryDirectory(prefix=".dang_huan_luyen_", dir=models) as folder:
        pending = Path(folder)
        shutil.copyfile(onnx_path, pending / "model.onnx")
        shutil.copyfile(checkpoint, pending / "best.pt")
        if metrics_csv is not None and metrics_csv.is_file():
            shutil.copyfile(metrics_csv, pending / "training_metrics.csv")

        valid = [(read_frame(options.data / row["image"]), row["boxes"])
                 for row in records if row["split"] == "valid"]
        trials = []
        for threshold in (0.15, 0.25, 0.40):
            detector = load_yolo_detector(pending, {**metadata, "score_threshold": threshold})
            result = metrics(detector, valid)
            trials.append({"score_threshold": threshold, **result})
            print(f"Ngưỡng {threshold:.2f} · F1 {result['f1']:.3f} · MAE {result['mae_count']:.2f}", flush=True)

        best = max(trials, key=lambda trial: (trial["f1"], -trial["mae_count"]))
        metadata["score_threshold"] = best["score_threshold"]
        detector = load_yolo_detector(pending, metadata)
        test = [row for row in records if row["split"] == "test"]
        groups = {source: [row for row in test if row["source"] == source] for source in sorted({row["source"] for row in test})}
        by_source = {
            source: metrics(detector, ((read_frame(options.data / row["image"]), row["boxes"]) for row in rows))
            for source, rows in groups.items()
        }
        metadata["public_test"] = by_source
        report = {
            "model_id": model_id, "seed": SEED, "manifest_sha256": digest, "sources": manifest["sources"],
            "image_counts": dict(sorted(counts.items())), "model": metadata,
            "training": {"pretrained": options.weights.name, "epochs_requested": options.epochs,
                         "batch": options.batch, "device": options.device, "checkpoint_supplied": bool(options.checkpoint)},
            "validation": trials, "test_iou_05": by_source,
        }
        write_json(pending / "public_training_report.json", report)
        activate_training_result(models, pending, model_id, metadata, video_only=options.video_model)
    print(json.dumps({"model_id": model_id, "score_threshold": metadata["score_threshold"],
                      "test_iou_05": by_source}, ensure_ascii=False, indent=2), flush=True)
    return report


def run_training(options, work_dir: Path) -> None:
    manifest, digest = load_manifest(options.data, options.manifest)
    if options.checkpoint is None:
        if not options.weights.is_file():
            raise ValueError(f"Không tìm thấy trọng số YOLOv8n chính thức tại {options.weights}.")
        config = materialize_dataset(options.data, manifest, work_dir / "dataset")
        print(f"Đã chuẩn bị {len(manifest['records'])} ảnh. Bắt đầu huấn luyện YOLOv8n.", flush=True)
        yolo = open_yolo(work_dir)
        checkpoint, metrics_csv = fine_tune(yolo, options.weights, config, options, work_dir)
    else:
        if not options.checkpoint.is_file():
            raise ValueError(f"Không tìm thấy checkpoint đã huấn luyện tại {options.checkpoint}.")
        yolo, checkpoint = open_yolo(work_dir), options.checkpoint
        metrics_csv = checkpoint.parent.parent / "results.csv"
    publish_model(yolo, checkpoint, metrics_csv, manifest, digest, options)


def main():
    parser = argparse.ArgumentParser(prog="python -m backend.yolo_training", description=__doc__)
    parser.add_argument("--data", type=Path, default=PROJECT_ROOT / "data" / "public_training")
    parser.add_argument("--manifest", type=Path, help="Tệp JSON mô tả nhãn. Đường dẫn ảnh tính từ --data.")
    parser.add_argument("--video-model", action="store_true", help="Đặt mô hình tinh chỉnh làm mặc định cho video.")
    parser.add_argument("--results", type=Path, default=PROJECT_ROOT / "results")
    parser.add_argument("--weights", type=Path, default=Path("yolov8n.pt"), help="Đường dẫn trọng số gốc đã tải về.")
    parser.add_argument("--checkpoint", type=Path, help="Xuất và kiểm thử một checkpoint đã huấn luyện.")
    parser.add_argument("--work-dir", type=Path, help="Lưu thư mục huấn luyện để có thể xuất lại checkpoint.")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--image-size", type=int, default=640)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--device", default="0")
    parser.add_argument("--workers", type=int, default=0)
    options = parser.parse_args()
    if min(options.epochs, options.batch, options.image_size) < 1 or options.image_size % 32 or options.workers < 0:
        parser.error("epochs và batch phải dương, image-size là bội số dương của 32 và workers không âm.")
    for name in ("data", "manifest", "results", "weights", "checkpoint", "work_dir"):
        value = getattr(options, name)
        if value is not None:
            setattr(options, name, value.expanduser().resolve())

    if options.work_dir is not None:
        options.work_dir.mkdir(parents=True, exist_ok=True)
        run_training(options, options.work_dir)
    else:
        with tempfile.TemporaryDirectory(prefix="aquacount-yolo-") as folder:
            run_training(options, Path(folder))


if __name__ == "__main__":
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8")
    main()
