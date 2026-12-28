# Badminton Player Activity Heatmap (`FootNet`)

Hệ thống xác định vị trí bàn chân vận động viên cầu lông bằng mạng CNN `FootNet` tự huấn luyện từ đầu, biến đổi phối cảnh Homography tự động bằng OpenCV và tạo bản đồ nhiệt (Heatmap) thời gian thực trên mặt sân 2D kiểu Pixel.

## Cấu trúc dự án

```text
├── data/               # Video mẫu (match.mp4), ảnh kết quả (heatmap.png) & nhãn dữ liệu (dataset/)
├── docs/               # Tài liệu kỹ thuật hệ thống
├── notebooks/          # Jupyter Notebook quá trình huấn luyện & đánh giá mạng CNN FootNet
├── src/                # Mã nguồn cốt lõi (FootNet CNN, nhận diện sân OpenCV, sân Pixel & giao diện Web)
├── tests/              # Kiểm thử tự động (Unit tests)
├── tools/              # Công cụ trích xuất dữ liệu & chạy huấn luyện qua CLI
├── weights/            # Trọng số mô hình CNN tự train (footnet.pth)
├── main.py / run.py    # Khởi chạy ứng dụng giao diện trực quan thời gian thực
└── demo.mp4            # Video demo kết quả
```

## Cài đặt & Khởi chạy

```bash
pip install -r requirements.txt
python3 main.py
```
*(Hoặc chạy `python3 run.py` — trình duyệt sẽ tự động mở giao diện kéo-thả, cắt video và hiển thị Heatmap thời gian thực).*
