"""Chuẩn bị, huấn luyện và kiểm tra mô hình từ các bộ dữ liệu công khai."""

import argparse
import json
import math
import random
import tempfile
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path, PurePosixPath
from urllib.error import HTTPError
from urllib.parse import urlencode
from urllib.request import Request, urlopen
from uuid import uuid4
from zipfile import ZipFile

import cv2
import numpy as np

from . import PROJECT_ROOT
from .learned_detector import TrainingImage, load_detector, train_detector
from .web_app import activate_training_result


POND_ARCHIVE = "https://data.mendeley.com/public-api/zip/7w45jx35hd/download/1"
KAGGLE_MIRROR = "FriedParrot/a-large-scale-fish-dataset"
BRACKISH_MIRROR = "moondream/brackish_underwater"
SEED = 4816
SOURCES = {
    "pond": {"name": "Annotated underwater fish detection dataset from pond environments",
             "authors": "Vijayalakshmi M and Sasithradevi A", "license": "CC BY 4.0",
             "url": "https://doi.org/10.17632/7w45jx35hd.1"},
    "brackish": {"name": "Brackish Underwater", "authors": "Pedersen, Haurum, Gade and Moeslund",
                 "license": "CC BY 4.0", "url": "https://universe.roboflow.com/brad-dwyer/brackish-underwater",
                 "mirror": f"https://huggingface.co/datasets/{BRACKISH_MIRROR}"},
    "kaggle": {"name": "A Large Scale Fish Dataset", "authors": "Ulucan, Karakaya and Turkan",
               "license": "CC BY-NC 4.0", "url": "https://www.kaggle.com/datasets/crowww/a-large-scale-fish-dataset",
               "mirror": f"https://huggingface.co/datasets/{KAGGLE_MIRROR}"},
}


def fetch(url: str) -> bytes:
    for attempt in range(4):
        try:
            with urlopen(Request(url, headers={"User-Agent": "Mozilla/5.0 AquaCount"}), timeout=40) as response:
                return response.read()
        except HTTPError as error:
            if error.code != 429 or attempt == 3:
                raise
            retry_after = error.headers.get("Retry-After", "")
            delay = int(retry_after) if retry_after.isdecimal() else 8 * (2 ** attempt)
            time.sleep(max(1, delay))
        except OSError:
            if attempt == 3:
                raise
            time.sleep(1 + attempt)
    raise RuntimeError("Không tải được dữ liệu.")


def normalize_box(x0, y0, x1, y1):
    left, top = max(0.0, float(x0)), max(0.0, float(y0))
    right, bottom = min(1.0, float(x1)), min(1.0, float(y1))
    if right <= left or bottom <= top:
        raise ValueError("Nhãn chứa khung không hợp lệ.")
    return left, top, right - left, bottom - top


def sample_record(root: Path, source: str, split: str, identifier: str, image: bytes, boxes, **extra):
    relative = Path(source) / split / f"{identifier}.jpg"
    path = root / relative
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.is_file():
        path.write_bytes(image() if callable(image) else image)
    return {"source": source, "split": split, "image": relative.as_posix(), "boxes": boxes, **extra}


def pond_data(root: Path):
    path = root / "pond-v1.zip"
    if not path.is_file():
        path.write_bytes(fetch(POND_ARCHIVE))

    records = []
    rng = random.Random(SEED)
    with ZipFile(path) as archive:
        names = list(map(PurePosixPath, archive.namelist()))
        for split, limit in (("train", 150), ("valid", 30), ("test", 59)):
            images = sorted(name for name in names if name.suffix.lower() == ".jpg"
                            and name.parent.parent.name.lower() == split)
            if not images:
                raise ValueError(f"Không tìm thấy phần {split} trong bộ dữ liệu ao.")
            for name in sorted(rng.sample(images, min(len(images), limit))):
                label = name.parent.parent / "Labels" / name.with_suffix(".txt").name
                boxes = []
                for line in archive.read(label.as_posix()).decode().splitlines():
                    if not line.strip():
                        continue
                    _, cx, cy, width, height = map(float, line.split())
                    boxes.append(normalize_box(cx - width / 2, cy - height / 2, cx + width / 2, cy + height / 2))
                records.append(sample_record(root, "pond", split, name.stem, archive.read(name.as_posix()), boxes))
    return records


def mirror_rows(dataset: str, split: str, offset: int, length: int):
    query = urlencode(dict(dataset=dataset, config="default", split=split, offset=offset, length=length))
    response = json.loads(fetch(f"https://datasets-server.huggingface.co/rows?{query}"))
    return response["rows"]


def brackish_group(row):
    names = {entry["name"] for entry in row["objects"]}
    if "shrimp" in names:
        return "shrimp"
    if names & {"fish", "small_fish"}:
        return "fish"
    return "background"


def brackish_data(root: Path):
    rng = random.Random(SEED)
    records = []
    with ThreadPoolExecutor(max_workers=3) as executor:
        for split, offsets, quotas in (
            ("train", rng.sample(list(range(0, 9800, 100)), 12), {"fish": 36, "shrimp": 36, "background": 20}),
            ("valid", [0, 200, 400, 600, 800, 1000], {"fish": 10, "shrimp": 10, "background": 5}),
            ("test", [100, 300, 500, 700, 900, 1100], {"fish": 16, "shrimp": 16, "background": 8}),
        ):
            pages = executor.map(lambda offset: mirror_rows(BRACKISH_MIRROR, split, offset, 90), offsets)
            rows = [record for page in pages for record in page]
            rng.shuffle(rows)
            selected = []
            groups = Counter()
            for row in rows:
                group = brackish_group(row["row"])
                if groups[group] < quotas[group]:
                    groups[group] += 1
                    selected.append(row)

            def save(record):
                row = record["row"]
                boxes = [normalize_box(*box) for entry in row["objects"]
                         if entry["name"] in {"fish", "small_fish", "shrimp"} for box in entry["boxes"]]
                return sample_record(root, "brackish", split, str(record["row_idx"]), lambda: fetch(row["image"]["src"]),
                                     boxes, group=brackish_group(row))

            records.extend(executor.map(save, selected))
    return records


def kaggle_data(root: Path):
    rng = random.Random(SEED)
    offsets = rng.sample(list(range(0, 7200, 8)), 8)
    with ThreadPoolExecutor(max_workers=3) as executor:
        pages = executor.map(lambda offset: mirror_rows(KAGGLE_MIRROR, "train", offset, 8), offsets)
        rows = [record for page in pages for record in page]

        def save(record):
            row = record["row"]
            width, height = row["image"]["width"], row["image"]["height"]
            # Bản mirror đặt chiều rộng trước khi lưu Array2D. Khôi phục pixel theo thứ tự dòng gốc.
            mask = np.asarray(row["mask"], dtype=np.uint8).reshape(height, width)
            x, y, box_width, box_height = cv2.boundingRect(mask)
            box = normalize_box(x / width, y / height, (x + box_width) / width, (y + box_height) / height)
            return sample_record(root, "kaggle", "train", str(record["row_idx"]), lambda: fetch(row["image"]["src"]),
                                 [box], group=row["class_name"])

        return list(executor.map(save, rows))


def write_json(path: Path, contents):
    pending = path.with_suffix(".tmp")
    pending.write_text(json.dumps(contents, ensure_ascii=False, indent=2), encoding="utf-8")
    pending.replace(path)


def prepare(root: Path):
    manifest = root / "manifest.json"
    if manifest.is_file():
        return json.loads(manifest.read_text(encoding="utf-8"))
    root.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(max_workers=3) as executor:
        jobs = [executor.submit(make_records, root) for make_records in (pond_data, brackish_data, kaggle_data)]
        records = []
        for job in jobs:
            source_records = job.result()
            print(f"Đã chuẩn bị {len(source_records)} ảnh từ {source_records[0]['source']}.", flush=True)
            records.extend(source_records)
    dataset = {"seed": SEED, "sources": SOURCES, "records": records}
    write_json(manifest, dataset)
    return dataset


def read_frame(path: Path):
    frame = cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_COLOR)
    if frame is None:
        raise ValueError(f"Không đọc được ảnh đánh giá {path.name}.")
    return frame


def metrics(detector, samples):
    images = annotations = predictions = matches = absolute_error = exact = 0
    for frame, labels in samples:
        height, width = frame.shape[:2]
        truth = np.array(labels, dtype=float).reshape(-1, 4) * [width, height, width, height]
        remaining = np.ones(len(truth), dtype=bool)
        detected = detector.detect(frame)
        for detection in detected:
            x, y, w, h = detection.box
            if not remaining.any():
                break
            overlaps = np.maximum(0, np.minimum(truth[:, :2] + truth[:, 2:], [x + w, y + h])
                                  - np.maximum(truth[:, :2], [x, y]))
            intersection = np.prod(overlaps, axis=1)
            iou = intersection / (w * h + np.prod(truth[:, 2:], axis=1) - intersection)
            iou[~remaining] = 0
            index = iou.argmax()
            if iou[index] >= 0.5:
                matches += 1
                remaining[index] = False
        images += 1
        annotations += len(truth)
        predictions += len(detected)
        absolute_error += abs(len(truth) - len(detected))
        exact += int(len(truth) == len(detected))
    precision = matches / max(1, predictions)
    recall = matches / max(1, annotations)
    return {"images": images, "annotations": annotations, "predictions": predictions, "matched_iou_05": matches,
            "precision": precision, "recall": recall, "f1": 2 * precision * recall / max(1e-12, precision + recall),
            "mae_count": absolute_error / max(1, images), "exact_count": exact / max(1, images)}


def train(root: Path, results: Path, dataset):
    records = dataset["records"]
    samples = []
    ignored_boxes = 0
    for row in records:
        if row["split"] != "train":
            continue
        path = root / row["image"]
        height, width = read_frame(path).shape[:2]
        factor = min(1.0, 800 / max(height, width))
        height, width = round(height * factor), round(width * factor)
        boxes = [(x, y, w, h) for x, y, w, h in row["boxes"]
                 if round((x + w) * width) - round(x * width) >= 6
                 and round((y + h) * height) - round(y * height) >= 6]
        ignored_boxes += len(row["boxes"]) - len(boxes)
        if boxes or not row["boxes"]:
            samples.append(TrainingImage(path, boxes))
    model_id = uuid4().hex
    models = results / ".models"
    models.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".dang_huan_luyen_", dir=models) as directory:
        path = Path(directory)
        last = -1

        def progress(fraction, description):
            nonlocal last
            step = min(10, math.floor(fraction * 10))
            if step > last:
                print(f"{step * 10}% · {description}", flush=True)
                last = step

        metadata = train_detector(samples, path, on_progress=progress)
        detector = load_detector(path)
        valid = [(read_frame(root / row["image"]), row["boxes"]) for row in records if row["split"] == "valid"]
        trials = []
        for threshold in sorted({0.0, 0.12, 0.25, 0.42, 0.6, metadata["score_threshold"]}):
            detector.metadata["score_threshold"] = threshold
            result = metrics(detector, valid)
            trials.append({"score_threshold": threshold, **result})
            print(f"Ngưỡng {threshold:.2f} · F1 {result['f1']:.3f} · MAE {result['mae_count']:.2f}", flush=True)
        best = max(trials, key=lambda row: (row["f1"], -row["mae_count"]))
        metadata["score_threshold"] = detector.metadata["score_threshold"] = best["score_threshold"]
        test = [row for row in records if row["split"] == "test"]
        by_source = {}
        for source in sorted({row["source"] for row in test}):
            rows = [row for row in test if row["source"] == source]
            by_source[source] = metrics(detector, ((read_frame(root / row["image"]), row["boxes"]) for row in rows))
        counts = Counter(f"{row['source']}/{row['split']}" for row in records)
        report = {"model_id": model_id, "seed": dataset["seed"], "sources": dataset["sources"],
                  "boxes_below_training_resolution": ignored_boxes,
                  "image_counts": dict(sorted(counts.items())), "model": metadata, "validation": trials,
                  "test_iou_05": by_source}
        write_json(path / "model_info.json", metadata)
        write_json(path / "public_training_report.json", report)
        activate_training_result(models, path, model_id, metadata)
    print(json.dumps({"model_id": model_id, "test_iou_05": by_source}, ensure_ascii=False, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser(prog="python -m backend.public_training", description=__doc__)
    parser.add_argument("--data", type=Path, default=PROJECT_ROOT / "data" / "public_training")
    parser.add_argument("--results", type=Path, default=PROJECT_ROOT / "results")
    parser.add_argument("--prepare-only", action="store_true", help="Chỉ tải ảnh, chuyển nhãn và lưu manifest.")
    options = parser.parse_args()
    dataset = prepare(options.data.resolve())
    if not options.prepare_only:
        train(options.data.resolve(), options.results.resolve(), dataset)


if __name__ == "__main__":
    main()
