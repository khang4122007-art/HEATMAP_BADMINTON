# Kiến trúc kỹ thuật

- **`src/footnet.py`**: Mạng CNN Anchor-Free `FootNet` (4 tầng Conv-BN-ReLU + Dilated Conv + FPN Neck + 5 kênh đầu ra tại lưới `48x80`) dự đoán trực tiếp điểm tiếp đất giữa hai bàn chân và kích thước khung người.
- **`src/court_heatmap.py`**: Bộ lọc `Morphological Top-Hat` + `HoughLinesP` + kiểm chứng khung dây sân chuẩn BWF qua Homography để tự động tìm 4 góc sân, dựng sân 2D kiểu lưới ô Pixel và kết xuất Heatmap.
- **`src/ui.html` & `main.py`**: Giao diện kéo-thả video, cắt đoạn video và truyền luồng Heatmap thời gian thực ở tốc độ FPS tối đa.
- **`notebooks/train_footnet.ipynb`**: Quy trình tiền xử lý dữ liệu, huấn luyện `FootNet` từ trọng số ngẫu nhiên (40 epochs) và đánh giá sai số trên tập Validation.
