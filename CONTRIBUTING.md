# Contributing Guide

1. Fork hoặc tạo nhánh tính năng từ `main` (`git checkout -b feat/ten-tinh-nang`).
2. Mọi mô hình phát hiện vận động viên/bàn chân phải được tự định nghĩa và huấn luyện từ đầu trong `src/footnet.py` hoặc `notebooks/train_footnet.ipynb` (không thêm thư viện pose/detector có sẵn).
3. Chạy bộ kiểm thử trước khi tạo Pull Request:
   ```bash
   python3 -m unittest discover -s tests
   ```
