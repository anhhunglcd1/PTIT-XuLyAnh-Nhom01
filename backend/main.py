import argparse
import json
import sys
import tempfile
import time
from collections.abc import Sequence
from contextlib import contextmanager
from dataclasses import asdict
from datetime import datetime
from pathlib import Path

import cv2

from . import PROJECT_ROOT
from .evaluation import evaluate_video, export_video_report
from .image_processing import ImageSettings, process_image
from .video_processing import METHOD_LABELS, VideoProgress, VideoSettings, process_video


PROJECT_RESULTS = PROJECT_ROOT / "results"
IMAGE_TYPES = {".jpg", ".jpeg", ".png"}
VIDEO_TYPES = {".mp4", ".avi", ".mov"}
VIDEO_METHODS = {"both": ("FrameDiff", "MOG2"), "frame-diff": ("FrameDiff",), "mog2": ("MOG2",)}
IMAGE_METHODS = {"otsu": "Otsu", "adaptive": "Adaptive Threshold"}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m backend", description="Đếm tôm/cá bằng xử lý ảnh truyền thống với OpenCV.",
    )
    commands = parser.add_subparsers(dest="command", required=True)
    web = commands.add_parser("web", help="Mở giao diện web cục bộ (mặc định).")
    web.add_argument("--port", type=int, default=8000, help="Cổng HTTP cục bộ.")
    commands.add_parser("prompt", help="Nhập đường dẫn ảnh hoặc video trong Terminal.")
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("source", type=Path, help="Đường dẫn tệp đầu vào.")
    common.add_argument("--output-dir", type=Path, default=PROJECT_RESULTS, help="Thư mục lưu các lượt chạy.")
    common.add_argument("--blur-size", type=int, default=5, help="Kích thước kernel Gaussian, số lẻ.")
    common.add_argument("--morph-size", type=int, default=5, help="Kích thước kernel hình thái, số lẻ.")
    common.add_argument("--min-area", type=int, default=100, help="Diện tích nhỏ nhất, tính theo pixel.")
    common.add_argument("--max-area", type=int, default=0, help="Diện tích lớn nhất. Dùng 0 để bỏ giới hạn.")
    common.add_argument("--clahe", action="store_true", help="Tăng tương phản bằng CLAHE.")

    image = commands.add_parser("image", parents=[common], help="Phân đoạn và đếm trên ảnh JPG/PNG.")
    image.add_argument("--method", choices=IMAGE_METHODS, default="otsu", help="Thuật toán phân đoạn ảnh.")
    image.add_argument("--foreground", choices=("dark", "light"), default="dark", help="Độ sáng tôm/cá so với nền.")

    video = commands.add_parser("video", parents=[common], help="Phân đoạn chuyển động và đếm ID qua vạch.")
    video.add_argument("--method", choices=VIDEO_METHODS, default="both", help="Mặc định so sánh cả hai phương pháp.")
    video.add_argument("--diff-threshold", type=int, default=25, help="Ngưỡng phân đoạn hiệu khung.")
    video.add_argument("--mog-threshold", type=float, default=16, help="Ngưỡng phương sai MOG2.")
    video.add_argument("--max-distance", type=float, default=50, help="Khoảng cách ghép tâm tối đa, tính theo pixel.")
    video.add_argument("--max-lost", type=int, default=10, help="Số frame tối đa giữ ID chưa ghép được.")
    video.add_argument("--line-percent", type=float, default=50, help="Vị trí vạch đứng theo phần trăm chiều rộng.")
    video.add_argument("--warmup-seconds", type=float, default=1, help="Số giây bỏ qua để khởi tạo nền.")
    video.add_argument("--preview-frame", type=int, help="Frame xuất ảnh các bước. Chỉ số bắt đầu từ 0.")

    evaluation = commands.add_parser("evaluate", help="Tính MAE và tỉ lệ đếm đúng từ số đếm tay.")
    evaluation.add_argument("run", type=Path, help="Thư mục kết quả của một lượt xử lý video.")
    evaluation.add_argument("--labels", type=Path, help="CSV có cột Frame và Manual. Mặc định dùng dem_tay.csv.")
    return parser


@contextmanager
def result_folder(root: Path, kind: str):
    root.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".dang_xu_ly_", dir=root) as temporary:
        pending = Path(temporary)
        destination = root / f"{kind}_{datetime.now():%Y%m%d_%H%M%S_%f}"
        yield pending, destination
        # Chỉ công bố thư mục kết quả sau khi đã đóng hết các tệp đầu ra.
        pending.rename(destination)


def print_progress():
    last_update = 0.0

    def update(progress: VideoProgress) -> None:
        nonlocal last_update
        info = progress.info
        if progress.frames_read == 1 and progress.method_index == 0:
            duration = f", khoảng {info.duration:.2f} giây" if info.total_frames else ""
            print(f"Video {info.width}×{info.height}, {info.fps:.2f} FPS{duration}.", flush=True)
        beginning = progress.frames_read == 1
        complete = progress.frames_read == info.total_frames and not progress.initializing
        now = time.monotonic()
        if not beginning and not complete and now - last_update < 1:
            return
        frame_total = f"/{info.total_frames}" if info.total_frames else ""
        status = (
            "khởi tạo nền" if progress.initializing else
            f"{progress.detected} vùng hiện tại, {progress.counted} ID qua vạch"
        )
        label = METHOD_LABELS[progress.method]
        print(f"[{progress.method_index + 1}/{progress.method_total}] {label} · "
              f"frame {progress.frames_read}{frame_total} · {status}", flush=True)
        last_update = now

    return update


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    arguments = list(sys.argv[1:] if argv is None else argv)
    try:
        if not arguments:
            arguments = ["web"]
        if arguments == ["prompt"]:
            given = input("Nhập đường dẫn ảnh JPG/PNG hoặc video MP4/AVI/MOV: ").strip().strip('"')
            suffix = Path(given).suffix.lower()
            if suffix not in IMAGE_TYPES | VIDEO_TYPES:
                raise ValueError("Hãy nhập đường dẫn ảnh JPG/PNG hoặc video MP4/AVI/MOV.")
            arguments = ["image" if suffix in IMAGE_TYPES else "video", given]
        args = parser.parse_args(arguments)

        if args.command == "web":
            if not 1 <= args.port <= 65535:
                raise ValueError("Cổng HTTP phải nằm trong khoảng từ 1 đến 65535.")
            from .web_app import create_app

            app = create_app()
            print(f"Mở AquaCount tại http://127.0.0.1:{args.port}", flush=True)
            try:
                app.run(host="127.0.0.1", port=args.port, threaded=True)
            finally:
                app.extensions["stop_video_jobs"]()
            return 0

        if args.command == "evaluate":
            run = args.run.expanduser().resolve()
            if not run.is_dir():
                raise ValueError(f"Không tìm thấy thư mục {run}.")
            labels = args.labels.expanduser().resolve() if args.labels else run / "dem_tay.csv"
            with result_folder(run, "danh_gia") as (pending, destination):
                metrics = evaluate_video(run, labels, pending)
            print(metrics.to_string(index=False))
        else:
            source = args.source.expanduser().resolve()
            if not source.is_file():
                raise ValueError(f"Không tìm thấy tệp {source}.")
            extensions = IMAGE_TYPES if args.command == "image" else VIDEO_TYPES
            if source.suffix.lower() not in extensions:
                raise ValueError(f"Định dạng được hỗ trợ: {', '.join(sorted(extensions))}.")
            root = args.output_dir.expanduser().resolve()
            common = ImageSettings(args.blur_size, args.morph_size, args.min_area, args.max_area, args.clahe)
            if args.command == "image":
                with result_folder(root, "anh") as (pending, destination):
                    result = process_image(
                        source, pending, common, IMAGE_METHODS[args.method], args.foreground == "dark"
                    )
                    metadata = {
                        "source": source.name, "method": result.method, "foreground": args.foreground,
                        "detected": result.count, "image_settings": asdict(common),
                    }
                    (pending / "thong_tin.json").write_text(
                        json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8"
                    )
                print(f"{result.method} phát hiện {result.count} vùng trong ảnh.")
            else:
                settings = VideoSettings(
                    args.diff_threshold, args.mog_threshold, args.max_distance,
                    args.max_lost, args.line_percent, args.warmup_seconds, args.preview_frame,
                )
                with result_folder(root, "video") as (pending, destination):
                    result = process_video(
                        source, pending, common, settings, VIDEO_METHODS[args.method], print_progress()
                    )
                    export_video_report(result, pending, common, settings)
                for method in result.methods:
                    print(f"{METHOD_LABELS[method.method]} · {method.counted} ID qua vạch · "
                          f"{method.processing_fps:.2f} FPS xử lý")
                print("Chưa đánh giá MAE. Điền số đếm tay vào dem_tay.csv rồi chạy lệnh evaluate.")
        print(f"Kết quả lưu tại {destination}")
        return 0
    except KeyboardInterrupt:
        print("\nĐã dừng xử lý.", file=sys.stderr)
        return 130
    except EOFError:
        parser.print_usage(sys.stderr)
        return 2
    except (ValueError, OSError, cv2.error) as error:
        print(f"Lỗi: {error}", file=sys.stderr)
        return 1


def run_cli() -> None:
    # Giữ dấu tiếng Việt khi PyCharm hoặc Terminal chuyển hướng đầu vào và đầu ra.
    for stream in (sys.stdin, sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8")
    raise SystemExit(main())


if __name__ == "__main__":
    run_cli()
