# 🏸 Badminton Heatmap

Dự án **Badminton Heatmap** là một hệ thống thị giác máy tính (Computer Vision) và học sâu (Deep Learning) dùng để phân tích video trận đấu cầu lông. Mục tiêu chính của dự án là tự động phát hiện vị trí di chuyển của vận động viên trên sân thông qua mô hình nhận diện bước chân/bàn chân (`FootNet`), sau đó ánh xạ tọa độ về mặt sân phẳng và trực quan hóa dưới dạng **bản đồ nhiệt (Heatmap)**.

---

## 🎯 Mục tiêu & Ứng dụng

* **Phân tích chiến thuật:** Giúp huấn luyện viên và người chơi nhìn thấy rõ vùng hoạt động chủ yếu, thói quen di chuyển, khu vực bao quát sân và những khoảng trống thường bị bỏ ngỏ.
* **Trực quan hóa dữ liệu thể thao:** Chuyển đổi các video trận đấu thô thành video minh họa trực quan (`demo.mp4`) và biểu đồ mật độ di chuyển (`heatmap.png`).
* **Tối ưu hóa hiệu suất:** Cung cấp cả quy trình suy luận (inference) sử dụng trọng số huấn luyện sẵn lẫn mã nguồn huấn luyện lại mô hình để dễ dàng thích ứng với các góc quay camera khác nhau.

---

## 📁 Cấu trúc thư mục

```text
badminton_heatmap/
├── court_heatmap.py    # Module xử lý ánh xạ tọa độ sân cầu lông và tạo bản đồ nhiệt (heatmap)
├── main.py             # Script chính điều phối luồng phân tích video, suy luận mô hình và xuất kết quả
├── train.py            # Script huấn luyện mô hình học sâu (FootNet) bằng PyTorch
├── ui.html             # Giao diện web tĩnh hỗ trợ hiển thị kết quả và tương tác trực quan
├── footnet.pth         # Tệp trọng số mô hình FootNet đã được huấn luyện sẵn (PyTorch checkpoint)
├── requirements.txt    # Danh sách các thư viện Python phụ thuộc cần thiết
├── match.mp4           # Video trận đấu cầu lông đầu vào
├── demo.mp4            # Video kết quả demo sau khi được hệ thống xử lý và gắn lớp phủ
├── heatmap.png         # Ảnh bản đồ nhiệt mật độ di chuyển được xuất ra
├── .gitignore          # Cấu hình bỏ qua các tệp tạm/không cần theo dõi trên Git
└── README.md           # Tài liệu hướng dẫn chi tiết về dự án
```

---

## 🔄 Luồng hoạt động (Pipeline)

Hệ thống xử lý dữ liệu theo 4 bước tuần tự:

1. **Đọc & Tiền xử lý video (`main.py`):** Tải video trận đấu cầu lông (`match.mp4`), tách từng khung hình (frame) và chuẩn hóa kích thước/định dạng trước khi đưa vào mô hình.
2. **Phát hiện vị trí bàn chân (`footnet.pth`):** Sử dụng mô hình `FootNet` đã huấn luyện để suy luận và trích xuất tọa độ vị trí chân của người chơi trên từng khung hình.
3. **Ánh xạ tọa độ & Tổng hợp mật độ (`court_heatmap.py`):** Chuyển đổi tọa độ điểm ảnh trên góc quay camera sang tọa độ chuẩn trên sơ đồ mặt sân cầu lông 2D, đồng thời cộng dồn tần suất xuất hiện theo thời gian.
4. **Xuất kết quả & Trực quan hóa:**
   * Vẽ bản đồ nhiệt cuối cùng và lưu thành ảnh `heatmap.png`.
   * Kết xuất video minh họa `demo.mp4` với các thông tin trực quan hóa chồng lên video gốc.
   * Hiển thị trực quan thông qua giao diện `ui.html`.

---

## ✨ Chi tiết các thành phần chính

### 1. Huấn luyện mô hình (`train.py`)

* Chứa toàn bộ kiến trúc/quy trình huấn luyện cho mô hình `FootNet` trên nền tảng PyTorch.
* Hỗ trợ tối ưu hóa trọng số, tính toán hàm mất mát (loss) và lưu lại tệp checkpoint tốt nhất thành `footnet.pth` để sử dụng trong quá trình phân tích video.

### 2. Ánh xạ sân & Vẽ bản đồ nhiệt (`court_heatmap.py`)

* Đảm nhận logic toán học để quy đổi tọa độ từ góc nhìn phối cảnh của camera về góc nhìn từ trên xuống (bird's-eye view) của sân cầu lông.
* Áp dụng các kỹ thuật làm mượt và tô màu mật độ (color map) nhằm làm nổi bật những khu vực người chơi di chuyển nhiều nhất trên tệp `heatmap.png`.

### 3. Điều phối & Suy luận chính (`main.py`)

* Đóng vai trò là điểm vào (entry point) chính của toàn bộ dự án.
* Nạp mô hình từ tệp `footnet.pth`, đọc dữ liệu từ `match.mp4`, gọi các hàm xử lý từ `court_heatmap.py` và xuất đồng thời `demo.mp4` cùng `heatmap.png`.

### 4. Giao diện Web (`ui.html`)

* Cung cấp giao diện người dùng gọn nhẹ chạy trực tiếp trên trình duyệt (không yêu cầu cài đặt thêm server phức tạp).
* Giúp người dùng dễ dàng xem lại kết quả phân tích, so sánh hình ảnh bản đồ nhiệt và tương tác trực quan với dự án.

---

## ⚙️ Cài đặt môi trường

1. **Di chuyển vào thư mục dự án:**

   ```bash
   cd badminton_heatmap
   ```

2. **Cài đặt các thư viện phụ thuộc:**

   ```bash
   pip install -r requirements.txt
   ```

---

## 🚀 Hướng dẫn sử dụng

### 1. Chạy phân tích video và tạo Heatmap

Sử dụng script `main.py` với mô hình có sẵn (`footnet.pth`) và video đầu vào (`match.mp4`):

```bash
python main.py
```

Sau khi quá trình xử lý hoàn tất, hệ thống sẽ tạo hoặc cập nhật:

* `demo.mp4`: Video trận đấu đã được xử lý kèm thông tin trực quan.
* `heatmap.png`: Bản đồ nhiệt tổng hợp toàn bộ quá trình di chuyển của người chơi.

### 2. Huấn luyện lại mô hình (Tùy chọn)

Trong trường hợp bạn muốn tinh chỉnh mô hình với tập dữ liệu mới hoặc thay đổi siêu tham số huấn luyện để cập nhật tệp `footnet.pth`:

```bash
python train.py
```

### 3. Mở giao diện trực quan hóa

Bạn chỉ cần nhấp đúp hoặc mở trực tiếp tệp `ui.html` bằng bất kỳ trình duyệt web hiện đại nào (Chrome, Edge, Firefox, Safari) để xem giao diện hiển thị của dự án.

---

## 🛠️ Tùy chỉnh & Mở rộng

* **Thay đổi video đầu vào:** Bạn có thể thay thế tệp `match.mp4` bằng video trận đấu cầu lông khác (ưu tiên góc quay cố định từ phía sau sân hoặc trên cao để độ chính xác ánh xạ tọa độ đạt mức tốt nhất).
* **Tùy chỉnh bản đồ nhiệt:** Chỉnh sửa các thông số về bảng màu, độ mịn hoặc kích thước sân trực tiếp trong tệp `court_heatmap.py`.
* **Cải thiện độ chính xác mô hình:** Khi đổi sang góc quay camera hoàn toàn mới hoặc điều kiện ánh sáng khác biệt, hãy huấn luyện lại thông qua `train.py` để tạo tệp `footnet.pth` phù hợp hơn.