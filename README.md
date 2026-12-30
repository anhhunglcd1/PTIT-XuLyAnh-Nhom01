# AquaCount — Đếm tôm, cá trên ảnh và video

AquaCount là ứng dụng web chạy cục bộ bằng Flask và OpenCV. Ứng dụng đánh dấu tôm, cá trên ảnh, theo dõi đối tượng qua các khung hình video và đếm các ID đã đi qua vạch. Các mô hình AI gộp tôm và cá vào một lớp đếm.

## Cài đặt và chạy local trên Windows

Bạn cần Python 64-bit và một trình duyệt. Các bước dưới đây đã được kiểm tra trên Windows với Python 3.14.5.

1. Mở PowerShell hoặc Terminal trong WebStorm/PyCharm tại thư mục gốc có `requirements.txt` và `backend/`.
2. Nếu chưa có môi trường ảo, tạo `.venv` bằng lệnh `py -m venv .venv`. Nếu máy dùng lệnh `python`, chạy `python -m venv .venv`.
3. Cài thư viện và khởi động ứng dụng.

   ```powershell
   .\.venv\Scripts\python.exe -m pip install -r requirements.txt
   .\.venv\Scripts\python.exe -m backend
   ```

4. Giữ Terminal mở và truy cập [AquaCount tại 127.0.0.1:8000](http://127.0.0.1:8000/). Nhấn `Ctrl+C` trong Terminal để dừng máy chủ.

Nếu cổng 8000 đã được dùng, chạy `.\.venv\Scripts\python.exe -m backend web --port 8001` và mở [127.0.0.1:8001](http://127.0.0.1:8001/). Nếu Python báo thiếu mô-đun `backend`, kiểm tra lại thư mục hiện tại bằng `Get-Location`.

Web chạy trên CPU và dùng OpenCV để đọc mô hình YOLOv8n đã xuất sang ONNX. Khi chuyển các mô hình đã huấn luyện sang máy khác, sao chép toàn bộ `results/.models/`, gồm `active.json` và các thư mục mô hình. Khi thư mục mô hình còn trống, bạn có thể dùng ngay các phương pháp OpenCV hoặc huấn luyện HOG + SVM trên web. Sau khi cài thư viện và có dữ liệu, ứng dụng có thể chạy ngoại tuyến.

Kho Git gồm mã nguồn, tài liệu, video mẫu và báo cáo huấn luyện. Môi trường `.venv`, bộ ảnh huấn luyện, trọng số và lịch sử xử lý được lưu trên máy chạy ứng dụng.

## Các chức năng chính

| Mục trên web | Chức năng |
| --- | --- |
| **Xử lý ảnh** | Vẽ khung bao và đếm vùng phát hiện trên ảnh JPG, JPEG hoặc PNG. |
| **Xử lý video** | Phân tích MP4, AVI hoặc MOV, xem số phát hiện theo khung hình và số ID qua vạch đếm. |
| **Huấn luyện AI** | Gán nhãn ảnh hoặc khung trích từ video để huấn luyện HOG + SVM trên CPU. |
| **Thống kê** | Xem số liệu, biểu đồ video và đối chiếu với số đếm tay. |
| **Kết quả** | Mở lại ảnh, video và số đếm của các lượt đã xử lý. |

## Hướng dẫn sử dụng

### Xử lý ảnh

1. Mở **Xử lý ảnh** và chọn hoặc kéo thả một ảnh.
2. Trong **Phương pháp xử lý**, chọn **YOLOv8n** để nhận diện cá ở nhiều kích thước, **HOG + SVM** để thử mô hình đã huấn luyện trên web, hoặc **Otsu** hay **Adaptive Threshold** để xem quy trình OpenCV. Với OpenCV, đặt **Độ sáng của đối tượng** theo ảnh.
3. Bấm **Bắt đầu**. Ảnh có khung bao và số vùng phát hiện hiện ngay bên dưới.

YOLOv8n quét ảnh lớn theo các vùng chồng lấn và kết hợp thêm góc xoay để dễ thấy cá nhỏ. AquaCount ghép kết quả về tọa độ ảnh gốc và lọc khung trùng. HOG + SVM phù hợp để thử trên cảnh tương tự dữ liệu huấn luyện. Mức che khuất, phản sáng và góc chụp có thể ảnh hưởng đến số phát hiện.

### Xử lý video

1. Mở **Xử lý video** và chọn một clip. Có thể thử ngay với [video cá koi trong ao](data/demo/ca-koi-trong-ao.mp4). Nguồn và giấy phép nằm trong [ghi chú video mẫu](data/demo/README.md).
2. Chọn **YOLOv8n**, **HOG + SVM**, **Frame Differencing**, **MOG2** hoặc chế độ so sánh hai phương pháp OpenCV. Khi có cả hai bản YOLOv8n, mục **Mô hình AI cho video** cho phép chọn **bể cá** hoặc **tổng quát**.
3. Đặt **Vị trí vạch đếm** và bấm **Bắt đầu**. Bấm **Dừng** để hủy lượt đang chạy.
4. Xem video có khung bao, số liệu và biểu đồ ở phần kết quả bên dưới. Dùng thanh khung hình để xem số phát hiện tại một thời điểm.

**Số phát hiện** là số vùng trong khung đang xem. **Số ID qua vạch** là số đối tượng mà bộ theo dõi ghi nhận đã đi qua vạch, mỗi ID được tính một lần. Khi dùng YOLOv8n hoặc HOG + SVM và để trống chỉ số xem trước, ứng dụng mở khung đầu tiên có nhiều phát hiện nhất.

### Xem các bước OpenCV

Nếu đang chọn AI, bấm **Dùng OpenCV** trong **Xem trước**. Chọn phương pháp, xử lý tệp rồi bấm **Xem từng bước** để xem ảnh xám, CLAHE nếu đã bật, Gaussian Blur, mặt nạ, Erosion, Dilation, Opening và Closing. Với video, bấm **Phát** hoặc kéo thanh khung hình để xem từng bước thay đổi theo thời gian. Chuỗi bước trung gian dùng tệp nguồn của phiên máy chủ hiện tại.

| Thiết lập | Ý nghĩa |
| --- | --- |
| **Ngưỡng Frame Diff** mặc định 25 | Mức chênh lệch độ sáng mà điểm ảnh cần vượt qua giữa hai khung liên tiếp để được đưa vào mặt nạ. |
| **Ngưỡng MOG2** mặc định 16 | Mức khác biệt của điểm ảnh so với nền đã học, có tính đến độ dao động của nền. |
| **Tăng tương phản với CLAHE** | Tăng tương phản trong từng vùng nhỏ của ảnh xám trước Gaussian Blur. |

### Huấn luyện HOG + SVM từ ảnh hoặc video

1. Mở **Huấn luyện AI** rồi bấm **Thêm ảnh** hoặc **Thêm video**. Khi thêm video, ứng dụng lấy tối đa 8 khung rải đều theo thời lượng.
2. Chọn ảnh trong danh sách và khoanh từng đối tượng nhìn rõ. Mỗi khung bao ứng với một tôm hoặc cá. Cần ít nhất **3 ảnh có nhãn và tổng cộng 5 khung bao**. Đánh dấu **Ảnh nền** cho ảnh chỉ có cảnh nền.
3. Bấm **Gửi huấn luyện** ngay dưới ảnh đang gán nhãn. Lượt huấn luyện dùng ảnh đã vẽ khung và ảnh đã đánh dấu nền.
4. Khi hoàn tất, bấm **Dùng cho ảnh** hoặc **Dùng cho video**. Bạn cũng có thể chọn **HOG + SVM** trong **Phương pháp xử lý** để dùng mô hình vừa huấn luyện.

### Thống kê và xem lại kết quả

- Với **ảnh**, mở **Thống kê**, chọn ảnh ở **Lượt xử lý**, nhập số đếm tay rồi bấm **Đối chiếu số đếm**. Web lưu sai số tuyệt đối cùng lượt xử lý.
- Với **video**, chọn lượt để xem FPS xử lý, số khung đã phân tích, ID qua vạch và biểu đồ số vùng theo thời gian. Để đánh giá, tải mẫu đếm tay, điền cột `Manual` theo các khung mẫu rồi gửi lại CSV bằng nút **Tính chỉ số**. Ứng dụng tính sai số trung bình mỗi khung (MAE) và tỉ lệ khung có số đếm đúng.
- Mục **Kết quả** mở lại các lượt đã lưu. Ứng dụng ghi lịch sử vào `results/` và lưu mô hình trong `results/.models/`.

## Cấu trúc dự án

```text
backend/          Mã Python, xử lý ảnh/video và huấn luyện
templates/        Giao diện HTML do Flask phục vụ
static/           JavaScript, CSS và ảnh nền
data/             Video mẫu và dữ liệu đã chuẩn bị để huấn luyện
results/          Lịch sử xử lý và mô hình đã lưu
tests/            Kiểm thử ảnh, video, theo dõi và API
requirements.txt  Thư viện cần để chạy web
```

## Huấn luyện YOLOv8n bằng dòng lệnh

Phần này dành cho người cần tạo hoặc cập nhật mô hình YOLOv8n. Mô hình xuất ra có trọng số `best.pt` và tệp `model.onnx` để web sử dụng. [Mã tinh chỉnh](backend/yolo_training.py)

Trong môi trường Python dùng để huấn luyện, cài PyTorch và torchvision phù hợp với CPU hoặc CUDA, sau đó cài thêm `ultralytics` và `onnx`. Ví dụ dưới đây dùng môi trường `.venv`. Nếu dùng một môi trường huấn luyện riêng, thay đường dẫn `python.exe` bằng interpreter tương ứng. [Hướng dẫn cài PyTorch](https://pytorch.org/get-started/locally/)

```powershell
.\.venv\Scripts\python.exe -m pip install ultralytics onnx
```

### Dữ liệu công khai và cách tái lập

| Nguồn | Dữ liệu dùng trong AquaCount | Giấy phép |
| --- | --- | --- |
| [Annotated underwater fish detection dataset from pond environments](https://doi.org/10.17632/7w45jx35hd.1) | Ảnh cá trong ao của Vijayalakshmi M và Sasithradevi A. Đọc khung YOLO và giữ phân chia gốc. | CC BY 4.0 |
| [Brackish Underwater](https://universe.roboflow.com/brad-dwyer/brackish-underwater) | Ảnh dưới nước của Pedersen, Haurum, Gade và Moeslund. Tải từ [bản mirror](https://huggingface.co/datasets/moondream/brackish_underwater), giữ phân chia gốc và dùng nhãn cá, cá nhỏ, tôm. | CC BY 4.0 |
| [A Large Scale Fish Dataset](https://www.kaggle.com/datasets/crowww/a-large-scale-fish-dataset) | Ảnh của Ulucan, Karakaya và Turkan từ [bản mirror](https://huggingface.co/datasets/FriedParrot/a-large-scale-fish-dataset). Chuyển mặt nạ thành khung bao. Chỉ dùng để huấn luyện vì ảnh đã qua tăng cường. | CC BY-NC 4.0 theo thông tin bản mirror và ghi chú gốc đi kèm |

Bộ Fish Count trên Ultralytics nằm ngoài các lượt huấn luyện được báo cáo tại đây. [Fish Count](https://platform.ultralytics.com/yash-petkar/datasets/fish-count)

Lệnh chuẩn bị dùng Internet nếu chưa có `data/public_training/manifest.json`. Nếu tệp này đã có, ứng dụng dùng lại bộ ảnh đã lưu. Đặt trọng số khởi tạo tại `data/public_training/yolo/yolov8n.pt` nếu bản sao dự án thiếu tệp này. [Trọng số YOLOv8n](https://github.com/ultralytics/assets/releases/download/v8.3.0/yolov8n.pt)

```powershell
.\.venv\Scripts\python.exe -X utf8 -m backend.public_training --prepare-only
.\.venv\Scripts\python.exe -X utf8 -m backend.yolo_training --weights data/public_training/yolo/yolov8n.pt --epochs 20 --image-size 640 --batch 8 --device cpu
```

Thay `--device cpu` bằng `--device 0` để dùng GPU CUDA đầu tiên khi môi trường huấn luyện hỗ trợ CUDA. [Huấn luyện bằng Ultralytics](https://docs.ultralytics.com/modes/train/)

Ngưỡng của mô hình được chọn trên phần kiểm định. Chỉ số kiểm thử gồm precision/recall/F1 với IoU ≥ 0,50 và sai số tuyệt đối trung bình (MAE, số đối tượng/ảnh), tính riêng theo nguồn. Báo cáo `public_training_report.json` nằm cùng mô hình dưới `results/.models/`. Web lưu lựa chọn YOLOv8n và HOG + SVM để dùng trong **Phương pháp xử lý** sau khi huấn luyện. Bộ dữ liệu Kaggle dùng cho đồ án theo điều khoản phi thương mại. [Giấy phép Ultralytics](https://www.ultralytics.com/license)

Lượt YOLOv8n công khai dùng 306 ảnh huấn luyện, 55 ảnh kiểm định và 99 ảnh kiểm thử. Mô hình chạy 20 vòng trên RTX 4060. MAE dưới đây đo sai lệch số vùng trên mỗi ảnh. Phép đo số ID qua vạch cần video có số đếm thủ công tương ứng. [Báo cáo lượt huấn luyện](results/.models/8672a03f154440f4bc256ae3eaa356ab/public_training_report.json)

| Tập kiểm thử | Ảnh | F1, IoU ≥ 0,50 | MAE đếm |
| --- | ---: | ---: | ---: |
| Cá trong ao | 59 | 85,6% | 1,97 |
| Brackish | 40 | 70,8% | 0,40 |

### Tinh chỉnh YOLO từ clip bể cá

Thư mục cục bộ `data/public_training/aquarium_video/` lưu dữ liệu từ clip `5548179-uhd_3840_2160_25fps.mp4`. Tệp mô tả kết hợp dữ liệu công khai với 5 khung video đã gán nhãn, 35 biến thể ảnh cắt hoặc tăng sáng và 2 khung kiểm thử giữ riêng trong cùng clip. Để tái lập lượt huấn luyện này trên máy khác, sao chép thư mục dữ liệu đó và trọng số đã chỉ định trong lệnh.

```powershell
.\.venv\Scripts\python.exe -X utf8 -m backend.yolo_training --manifest data/public_training/aquarium_video/manifest.json --weights results/.models/8672a03f154440f4bc256ae3eaa356ab/best.pt --epochs 14 --image-size 640 --batch 8 --device 0 --video-model
```

Tùy chọn `--video-model` đặt mô hình tinh chỉnh làm mặc định khi chọn **YOLOv8n** trong **Xử lý video**. Mục **Mô hình AI cho video** cho phép chọn bản bể cá hoặc bản tổng quát. Phương pháp YOLOv8n trong **Xử lý ảnh** dùng bản tổng quát.

Trên hai khung kiểm thử trong clip bể cá, YOLOv8n đã tinh chỉnh ghép đúng 26 trong 37 khung cá với IoU ≥ 0,50, so với 1 khung ở mô hình tổng quát. Khi chạy đủ 150 khung của clip, mô hình mới phát hiện trung bình 16,21 vùng mỗi khung, với mức cao nhất là 21. Bộ theo dõi ghi nhận 2 ID qua vạch giữa. [Báo cáo tinh chỉnh](results/.models/1cbf05cad0d245a28d4698d8a1337b51/public_training_report.json)

Lượt tinh chỉnh tiếp theo chạy thêm 8 vòng từ trọng số của bản bể cá trên cùng dữ liệu. Trên hai khung giữ riêng, số khung bao ghép đúng tăng lên 29/37 và sai số đếm trung bình giảm từ 2,0 xuống 0,5 con mỗi khung. Mô hình này được chọn cho cấu hình **YOLOv8n (bể cá)**. [Báo cáo lượt 8 vòng](results/.models/30227c058ddd457e9206932da71cd0d4/public_training_report.json)

## Chạy OpenCV bằng dòng lệnh

Với video, mặc định chương trình chạy cả Frame Differencing và MOG2 trên cùng một tệp. Trong lệnh xử lý ảnh dưới đây, thay `duong-dan-anh.jpg` bằng ảnh trên máy.

```powershell
.\.venv\Scripts\python.exe -m backend video "data/demo/ca-koi-trong-ao.mp4"
.\.venv\Scripts\python.exe -m backend video "data/demo/ca-koi-trong-ao.mp4" --method mog2 --line-percent 60 --min-area 80
.\.venv\Scripts\python.exe -m backend image "duong-dan-anh.jpg" --method adaptive --foreground light --clahe
```

Dùng `.\.venv\Scripts\python.exe -m backend prompt` để nhập đường dẫn theo lời nhắc hoặc thêm `--help` sau `image` hay `video` để xem các tham số. Terminal in đường dẫn thư mục chứa kết quả sau mỗi lượt chạy.

## Cách xử lý và đọc kết quả

1. Chương 2 chuyển ảnh xám, tăng tương phản CLAHE khi bật và lọc Gaussian.
2. Chương 5 phân đoạn ảnh bằng Otsu hoặc Adaptive Threshold. Với video, Frame Differencing ngưỡng hóa hiệu tuyệt đối của hai frame, còn MOG2 học nền thích nghi. Cả hai cùng bỏ khoảng một giây đầu theo cấu hình mặc định.
3. Chương 4 dùng Opening và Closing với kernel ellipse, sau đó lọc các thành phần liên thông 8 hướng theo diện tích. Ảnh các bước còn minh họa Erosion và Dilation trên mặt nạ gốc.
4. Với video, bộ theo dõi ghép một-một theo khoảng cách Euclid và giữ ID qua tối đa 10 frame mất dấu theo mặc định. Một ID được đếm khi đi từ một phía vạch đến phía kia, qua vùng đệm 3 pixel ở mỗi bên.

Mỗi lượt tạo một thư mục riêng trong `results/`. Kết quả ảnh có `ket_qua.png`, ảnh các bước và `dem_anh.csv`. Kết quả video có MP4 và CSV tương ứng với phương pháp đã chạy, cùng `so_sanh.png` và `tong_hop.csv`. Các thư mục `*_cac_buoc` chứa ảnh trích từ khung xem trước. `thong_tin.json` lưu tham số và thông tin đầu vào. FPS xử lý bao gồm thời gian đọc và ghi video.

`Detected` là số vùng hợp lệ trong một khung hình. `Counted` là số ID đã qua vạch tính đến khung hình đó. Cá đứng yên có thể biến mất khỏi mặt nạ chuyển động. Hai con chồng lấp có thể nhập thành một vùng và đổi ID sau khi tách. Sóng nước và phản chiếu có thể tạo vùng nhiễu. Hiệu khung hình có thể tách vùng phía trước và phía sau cùng một con đang bơi. Các giá trị mặc định là điểm khởi đầu để thử nghiệm theo độ phân giải và kích thước đối tượng.

## Đánh giá bằng dữ liệu thật

1. Ghi lại nguồn, giấy phép, độ phân giải, FPS và điều kiện quay. Ưu tiên camera cố định, chọn tham số trên tập phát triển và dùng clip khác để kiểm thử khi có thể.
2. Mở các ảnh gốc trong `mau_dem_tay/` và điền số nhìn thấy vào cột `Manual` của `dem_tay.csv`. Giữ nguyên cột `Frame`. Mỗi lượt có tối đa 20 khung mẫu, rải đều trong phần video được phân tích.
3. Chạy `.\.venv\Scripts\python.exe -m backend evaluate "results/video_<ten_luot_chay>"` sau khi thay `<ten_luot_chay>` bằng tên thư mục thực tế. Kết quả đánh giá nằm trong thư mục `danh_gia_*` của lượt video.

MAE là trung bình sai lệch tuyệt đối giữa số vùng máy phát hiện và số đếm tay. Tỉ lệ đếm đúng là phần trăm frame có hai số bằng nhau. Nếu đánh giá số lượt qua vạch, hãy đếm tay riêng trên cùng đoạn video và ghi quy ước đếm.

## Kiểm thử và ghép mô-đun

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

Kiểm thử dùng ảnh và video tổng hợp trong thư mục tạm. `backend/web_app.py` kết nối giao diện trong `templates/` và `static/` với các hàm `process_image`, `process_video` và `evaluate_video`. Pipeline video xử lý ngoài luồng HTTP chính, trả khung hình xem trước qua `on_progress` và nhận `threading.Event` để dừng.

## Phân công và sử dụng AI

| Hạng mục | Thành viên phụ trách |
| --- | --- |
| Chuẩn bị dữ liệu và ghi nguồn | |
| Xử lý ảnh, video và theo dõi | |
| Đếm tay và phân tích sai số | |
| Báo cáo, slide và demo | |

AI hỗ trợ chuyển thuật toán từ notebook Colab sang các mô-đun Python, xây dựng giao diện web, viết lệnh chạy, hướng dẫn và kiểm thử. ImageGen tạo ảnh nền tĩnh `static/media/pond-day.webp` từ mô tả mặt ao xanh ngọc dưới nắng. Báo cáo mô hình công khai dùng bộ ảnh đã có nhãn đi kèm. Đánh giá trên video của nhóm dùng số đếm tay từ video đó.
