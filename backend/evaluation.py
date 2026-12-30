import json
from dataclasses import asdict
from pathlib import Path

import pandas as pd
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure

from .image_processing import AI_METHOD, ImageSettings, write_image
from .video_processing import METHOD_LABELS, VideoResult, VideoSettings, open_video, read_video_frame


def export_video_report(
    result: VideoResult, output: Path, image_settings: ImageSettings, settings: VideoSettings,
    *, model_id: str | None = None, model_label: str | None = None,
) -> None:
    summary = []
    figure = Figure(figsize=(9, 4), layout="constrained")
    FigureCanvasAgg(figure)
    axes = figure.subplots()
    colors = {"FrameDiff": "#B65B26", "MOG2": "#0D8078", AI_METHOD: "#6057B0"}
    labels = METHOD_LABELS | {AI_METHOD: model_label or METHOD_LABELS[AI_METHOD]}
    for method in result.methods:
        label = labels[method.method]
        summary.append({
            "Phương pháp": label,
            "FPS xử lý": round(method.processing_fps, 2),
            "Số frame đánh giá": method.analyzed_frames,
            "Số ID qua vạch": method.counted,
        })
        rows = pd.read_csv(output / f"{method.method}.csv", usecols=["Time", "Detected"])
        axes.plot(rows["Time"], rows["Detected"], label=label, color=colors[method.method])
    pd.DataFrame(summary).to_csv(output / "tong_hop.csv", index=False, encoding="utf-8-sig")
    detections_label = "Số đối tượng phát hiện" if any(item.method == AI_METHOD for item in result.methods) else "Số vùng phát hiện"
    axes.set(xlabel="Thời gian (giây)", ylabel=detections_label, title=f"{detections_label} theo thời gian")
    axes.grid(alpha=0.2)
    axes.legend()
    figure.savefig(output / "so_sanh.png", dpi=140)

    # Chọn cùng các frame gốc cho cả hai phương pháp, để người xem tự gán nhãn.
    sample_dir = output / "mau_dem_tay"
    sample_dir.mkdir(exist_ok=True)
    with open_video(result.source) as capture:
        for index in result.sample_frames:
            frame = read_video_frame(capture, index)
            write_image(sample_dir / f"frame_{index:06d}.jpg", frame)
    pd.DataFrame({"Frame": result.sample_frames, "Manual": ""}).to_csv(
        output / "dem_tay.csv", index=False, encoding="utf-8-sig"
    )

    metadata = {
        "source": result.source.name,
        "image_settings": asdict(image_settings),
        "video_settings": asdict(settings),
        "methods": [asdict(method) for method in result.methods],
        "sample_frames": result.sample_frames,
    }
    if model_id is not None:
        metadata["model_id"] = model_id
        metadata["model_label"] = labels[AI_METHOD]
    (output / "thong_tin.json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")


def evaluate_video(run: Path, labels: Path, output: Path) -> pd.DataFrame:
    metadata_path = run / "thong_tin.json"
    if not metadata_path.is_file():
        raise ValueError("Không tìm thấy thong_tin.json. Hãy chọn thư mục của một lượt xử lý video.")
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    frames = metadata.get("sample_frames")
    methods = [method["method"] for method in metadata.get("methods", [])]
    if not frames or not methods or any(method not in METHOD_LABELS for method in methods):
        raise ValueError("Thông tin đánh giá của lượt video không hợp lệ.")
    method_labels = METHOD_LABELS | {AI_METHOD: metadata.get("model_label") or METHOD_LABELS[AI_METHOD]}

    manual = pd.read_csv(labels, usecols=["Frame", "Manual"], dtype="string", encoding="utf-8-sig")
    for column in ("Frame", "Manual"):
        values = manual[column].str.strip()
        if not values.str.fullmatch(r"[0-9]+", na=False).all():
            raise ValueError(f"Điền đủ số nguyên không âm vào cột {column} trong {labels.name}.")
        manual[column] = values.astype("int64")
    if len(manual) != len(frames) or set(manual["Frame"]) != set(frames):
        raise ValueError("Danh sách frame phải khớp với mẫu, mỗi frame xuất hiện đúng một lần.")

    comparison = manual.set_index("Frame").loc[frames]
    summary = []
    for method in methods:
        rows = pd.read_csv(run / f"{method}.csv", usecols=["Frame", "Detected"], index_col="Frame")
        predictions = rows["Detected"].reindex(frames)
        if predictions.isna().any():
            raise ValueError(f"CSV {method} thiếu frame cần đánh giá.")
        comparison[method] = predictions
        errors = (comparison[method] - comparison["Manual"]).abs()
        summary.append({
            "Phương pháp": method_labels[method],
            "MAE": errors.mean(),
            "Số frame": len(errors),
            "Tỉ lệ đếm đúng (%)": 100 * errors.eq(0).mean(),
        })

    metrics = pd.DataFrame(summary)
    output.mkdir(parents=True, exist_ok=True)
    comparison.to_csv(output / "dem_thu_cong.csv", encoding="utf-8-sig")
    metrics.to_csv(output / "danh_gia.csv", index=False, encoding="utf-8-sig", float_format="%.4f")
    return metrics
