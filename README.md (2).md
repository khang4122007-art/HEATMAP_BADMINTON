# Hệ Thống Phân Tích & Tạo Bản Đồ Nhiệt (Heatmap) Vận Động Viên Cầu Lông

---

## 1. Cấu trúc

Hệ thống được thiết kế tối giản chỉ với **3 tệp mã nguồn Python** chính cùng giao diện Web trực quan:

```text
badminton_heatmap/
├── train.py            # Bước 1: Thu thập dữ liệu tự động từ video + Định nghĩa & tự train mạng CNN FootNet
├── court_heatmap.py    # Bước 2 & 3a: Tự động bắt vạch trắng/4 góc sân OpenCV + Tạo sân 2D kiểu Pixel + Vẽ Heatmap
├── main.py             # Bước 3b: Server giao diện Web kéo-thả/cắt video & luồng Heatmap thời gian thực (+ hỗ trợ CLI)
├── ui.html             # Giao diện trực quan: Trái (Video gốc + Kéo thả & Cắt video) | Phải (Heatmap thời gian thực)
├── footnet.pth         # Trọng số mạng CNN đã tự huấn luyện từ đầu (1.8 MB)
├── heatmap.png         # Kết quả Heatmap vùng hoạt động thống kê trong 10 phút
├── demo.mp4            # Video demo trực quan (< 2 phút)
├── requirements.txt    # Chỉ gồm 3 thư viện nền tảng: opencv-python, numpy, torch
└── README.md           # Báo cáo phương pháp thực hiện & hướng dẫn chạy
```

---

## 2. Tổng quan bài toán

Trong các video truyền hình cầu lông, camera thường đặt ở trên cao phía cuối sân với góc nghiêng khoảng $25^\circ - 35^\circ$ chứ không vuông góc thẳng đứng từ trên xuống. Nếu lấy tâm khung người (torso center) để chiếu xuống mặt sân sẽ gây sai số thị sai (parallax error) từ $1.5\,\text{m} - 2.5\,\text{m}$.

Vì mặt phẳng Homography chỉ bảo toàn ánh xạ đối với các điểm nằm trên mặt đất ($Z = 0$), vị trí **điểm tiếp đất giữa hai bàn chân vận động viên** là tọa độ chuẩn xác nhất để quy đổi sang vị trí thực trên sân.

**Mục tiêu của hệ thống:**

* Tự động phát hiện 4 góc sân và lọc bỏ các cảnh quay không hợp lệ (cận mặt, quay chậm, khán giả).
* Tự xây dựng và huấn luyện mạng CNN nhẹ (`FootNet`) để xác định chính xác điểm giữa hai bàn chân vận động viên mà không phụ thuộc vào các mô hình có sẵn (YOLO/MediaPipe).
* Chuyển đổi tọa độ bàn chân sang hệ tọa độ thực 2D bằng phép biến đổi Homography, xử lý nội suy khi vận động viên bật nhảy.
* Trực quan hóa vùng hoạt động bằng bản đồ nhiệt (Heatmap) kiểu Pixel theo thời gian thực và thống kê sau trận đấu.

---

## 3. Tư duy thực hiện

Để đảm bảo tính độc lập, gọn nhẹ và độ chính xác cao trong việc ánh xạ tọa độ mặt sân, quy trình được thiết kế theo 4 giai đoạn liên kết chặt chẽ:

```mermaid
flowchart LR
    A["1. Thu dữ liệu & Tự train CNN<br/>(train.py -> footnet.pth)"] --> C["3. Suy luận bàn chân + Homography<br/>Nội suy bật nhảy & Thống kê 10 phút (main.py)"]
    B["2. Tự động bắt 4 góc sân OpenCV<br/>& Tạo sân 2D Pixel (court_heatmap.py)"] --> C
    C --> D["4. Xuất kết quả<br/>heatmap.png & demo.mp4 (<2 phút)"]
```

* **Tư duy dữ liệu (Self-supervised data extraction):** Lợi dụng đặc điểm góc quay cố định trong mỗi pha cầu (rally), sử dụng **trung vị thời gian** để tái tạo mặt sân trống, kết hợp khử bóng đổ bằng sắc độ (chromaticity) giúp tự động trích xuất đúng đế giày VĐV làm nhãn huấn luyện.
* **Tư duy mô hình (Anchor-Free Keypoint):** Thay vì dùng mạng phát hiện vật thể nặng nề để tìm khung bao rồi suy ngược ra chân, mạng `FootNet` dự đoán trực tiếp **bản đồ xác suất điểm giữa hai bàn chân** tại lưới đầu ra độ phân giải cao, giúp giảm mạnh số lượng tham số (chỉ 1.8 MB).
* **Tư duy hình học (Homography & BWF Verification):** Sử dụng phép biến đổi hình thái học (Top-Hat) để bất biến với màu thảm sân, sau đó chiếu ngược khung dây chuẩn BWF để kiểm chứng tính hợp lệ của 4 góc sân trước khi tính toán.

---

## 4. Bước pháp thực hiện

### 4.1. Bước 1: Thu thập dữ liệu & Tự huấn luyện mạng CNN `FootNet` (`train.py`)

#### a) Thu thập và gán nhãn dữ liệu không dùng model có sẵn

1. Chương trình duyệt video thi đấu và gom các khung hình liên tiếp có góc máy cố định của từng pha cầu (rally) thông qua bộ phát hiện góc sân tự động.
2. Trên mỗi pha cầu tĩnh ($N \ge 12$ frame), nền sân trống (empty court background) được tái tạo bằng **trung vị thời gian** theo từng điểm ảnh:

   $$
   B(x, y) = \text{median}_{t \in [1..N]} I_t(x, y)
   $$

   Nhờ hai vận động viên liên tục di chuyển trong pha cầu, vạch kẻ sân, lưới và trọng tài ngồi yên sẽ thuộc về nền $B(x, y)$ và bị triệt tiêu hoàn toàn khi lấy hiệu $|I_t - B|$.
3. **Khử bóng đổ trên mặt sân (Chromaticity Shadow Suppression):** Bóng của vận động viên đổ xuống mặt thảm chỉ làm giảm cường độ sáng nhẹ nhưng giữ nguyên sắc độ màu nền. Hệ thống tính tỉ số sáng $r = \frac{\sum_c I_c}{\sum_c B_c}$ và độ lệch sắc độ $\Delta_{chrom}$, loại bỏ các điểm bóng mờ ($0.52 < r < 0.98$ và $\Delta_{chrom} < 0.055$) để đáy khung bao (`y2`) bám sát đúng **đế giày tiếp đất** thay vì bị kéo lệch xuống vùng bóng đổ.
4. Giới hạn vùng quan tâm (ROI) trong đa giác sân và lọc tỷ lệ khung hình người hợp lệ ở cả nửa sân gần và nửa sân xa, loại bỏ các frame hai người chồng lấp để thu được **769 ảnh sạch (1.538 mẫu vận động viên + tọa độ bàn chân)**.

#### b) Kiến trúc mạng CNN `FootNet` tự thiết kế (Train from Scratch)

Nhóm thiết kế kiến trúc **`FootNet`** theo hướng *Anchor-Free Keypoint Detector* bằng `torch.nn` thuần với **475.501 tham số** (file trọng số chỉ **1.8 MB**):

* **Đầu vào:** Khung hình RGB kích thước $320 \times 192$ chuẩn hóa về $[0, 1]$ (huấn luyện kèm tăng cường dữ liệu lật ngang, hoán vị kênh màu để tổng quát hóa trên nhiều màu thảm sân xanh/đỏ và màu áo, biến thiên độ sáng/tương phản).
* **Backbone 4 tầng:** Các khối `Conv3x3 - BatchNorm - ReLU` giảm chiều không gian xuống các tỷ lệ $1/2, 1/4, 1/8, 1/16$; tầng sâu nhất dùng tích chập giãn nở (`dilation = 2`) để mở rộng vùng cảm nhận bao quát bối cảnh mặt sân (giúp phân biệt vận động viên trong sân với trọng tài biên ngoài sân).
* **Nhánh giải mã FPN nhẹ:** Kết hợp đặc trưng ngữ nghĩa tầng $1/16, 1/8$ với đặc trưng không gian độ phân giải cao ở tầng $1/4$ ($80 \times 48$).
* **Đầu ra 5 kênh tại lưới $80 \times 48$ (stride = 4):**
  * $1$ kênh bản đồ xác suất vị trí điểm giữa hai bàn chân $\hat{Y} \in (0, 1)^{48 \times 80}$ (hàm kích hoạt `Sigmoid`).
  * $2$ kênh độ lệch dưới mức điểm ảnh (sub-pixel offset) $(\Delta x, \Delta y) \in (0, 1)^2$.
  * $2$ kênh kích thước khung bao vận động viên $(w_g, h_g)$ tính từ bàn chân trở lên đầu (`Softplus`).
* **Hàm mất mát đa nhiệm:** Kết hợp *Modified Focal Loss* cho điểm bàn chân và *L1 Loss* cho độ lệch cùng kích thước khung bao:

  $$
  \mathcal{L} = \mathcal{L}_{\text{focal}}(\hat{Y}, Y) + 1.0 \cdot \mathcal{L}_{L1}(\hat{O}, O) + 0.25 \cdot \mathcal{L}_{L1}(\hat{S}, S)
  $$
* **Giải mã suy luận (1 bước Max-Pooling NMS):** Tìm cực đại cục bộ bằng phép `F.max_pool2d` kích thước $5 \times 5$ ngay trong PyTorch thuần, không cần thư viện NMS bên ngoài.

### 4.2. Bước 2: Tự động tìm 4 góc sân & Dựng sân 2D kiểu Pixel (`court_heatmap.py`)

#### a) Tự động nhận diện vạch trắng và 4 góc sân bằng OpenCV

1. **Lọc vạch trắng bất biến màu sân (Morphological Top-Hat):** Áp dụng phép toán hình thái học $\text{TopHat}(I_{gray}) = I_{gray} - \text{Opening}(I_{gray})$ giúp làm nổi bật các vạch kẻ mảnh màu sáng trên mọi màu thảm sân (xanh lá, xanh dương, đỏ) dưới điều kiện ánh sáng khác nhau.
2. **Trích xuất và gom cụm đường thẳng:** Dùng biến đổi `cv2.HoughLinesP` để tách nhóm đường ngang (biên cuối sân, vạch giao cầu) và hai họ đường chéo hội tụ đối xứng (biên dọc trái và biên dọc phải).
3. **Kiểm chứng khung dây sân chuẩn BWF qua Homography:** Với mỗi bộ tứ giác ứng viên $C = [p_{TL}, p_{TR}, p_{BR}, p_{BL}]$, hệ thống tính ma trận Homography nghịch đảo $H^{-1}$ để chiếu toàn bộ hệ thống vạch kẻ bên trong sân chuẩn BWF ($6.10\,\text{m} \times 13.40\,\text{m}$: biên đơn $0.46\,\text{m}$, vạch giao cầu ngắn $1.98\,\text{m}$, vạch giao cầu dài đôi $0.76\,\text{m}$, đường trung tâm $3.05\,\text{m}$) ngược lên bản đồ vạch trắng Top-Hat.
4. Chỉ khi cả 4 cạnh biên ngoài và hệ thống vạch trong đều khớp trên ngưỡng điểm chuẩn ($\text{score} \ge 0.52$), khung hình mới được công nhận là góc quay hợp lệ; ngoài ra hệ thống còn tích hợp **khung dây dự phòng nửa sân (`DST_NEAR_HALF`)** để tự động bắt chuẩn xác ngay cả với các video đặt máy quay chỉ ghi hình đúng **1 nửa sân của người chơi**.

#### b) Tạo mặt sân cầu lông 2D kiểu Pixel (riêng nửa sân người chơi)

Hàm `build_pixel_court()` khởi tạo trực tiếp ma trận điểm ảnh NumPy cho **nửa sân người chơi** ($6.10\,\text{m} \times 6.70\,\text{m}$, tỷ lệ $1\,\text{m} = 80\,\text{pixel}$, kèm viền lề $0.45\,\text{m}$ quanh sân) theo **đúng chiều nhìn của camera**:

* Mặt sân được tô họa tiết lưới ô vuông caro Pixel (`cell_px = 10`) hai sắc độ xanh lá đặc trưng.
* Với nửa sân mình (`near`): cạnh trên ($y = 0\,\text{m}$) là **vạch lưới**, xuống dưới $1.98\,\text{m}$ là **vạch phát cầu ngắn**, tiếp theo là **đường trung tâm** chia hai ô giao cầu trái/phải chạy xuyên qua **vạch phát cầu dài đánh đôi** ($0.76\,\text{m}$ trước cuối sân) xuống tới **vạch biên cuối sân** ($y = 6.70\,\text{m}$), cùng hai biên đơn ($0.46\,\text{m}$) và biên đôi hai bên.

### 4.3. Bước 3: Chiếu phối cảnh bàn chân, Nội suy bật nhảy & Tích hợp Heatmap (`main.py`)

1. **Biến đổi phối cảnh Planar Homography:** Từ 4 góc sân trên ảnh $(x_i, y_i)$ và 4 góc sân thực $[(0,0), (6.1, 0), (6.1, 13.4), (0, 13.4)]$ (đơn vị mét), ma trận $H \in \mathbb{R}^{3 \times 3}$ được xác định qua `cv2.getPerspectiveTransform`. Tọa độ điểm bàn chân $(x_{foot}, y_{foot})$ do `FootNet` dự đoán được quy đổi sang tọa độ mét thực $(X_m, Y_m)$ trên sân:

   $$
   s \begin{bmatrix} X_m \\ Y_m \\ 1 \end{bmatrix} = H \begin{bmatrix} x_{foot} \\ y_{foot} \\ 1 \end{bmatrix}
   $$
2. **Xử lý khi vận động viên bật nhảy (Jump Interpolation):** Khi vận động viên bật nhảy đập cầu ($Z > 0$), điểm chân trên ảnh nhô cao làm phép chiếu phẳng bị đẩy lùi giả tạo về phía cuối sân. Hệ thống theo dõi tốc độ dịch chuyển đột ngột theo trục dọc của bàn chân; khi phát hiện pha bật nhảy và tiếp đất trở lại, các tọa độ trên không bị tạm ngưng tích lũy và được nội suy tuyến tính mượt giữa điểm giậm nhảy và điểm tiếp đất thực tế.
3. **Tổng hợp Heatmap 10 phút riêng bên sân người chơi:** Hệ thống lọc giữ duy nhất vận động viên đứng trong nửa sân người chơi (`--side near` mặc định, loại bỏ hoàn toàn đối thủ bên kia lưới), quy đổi tọa độ thực trong suốt 10 phút thi đấu (lấy mẫu `10 FPS`) lên mặt sân 2D Pixel, làm mượt bằng nhân Gaussian ($\sigma = 0.24\,\text{m}$), lượng tử hóa theo khối ô pixel (`pixel_block = 6`), đồng thời **chiếu ngược vùng nhiệt phủ trực tiếp lên nửa sân người chơi trên video** để trực quan hóa đồng bộ 1-1.

---

## 5. Kết quả thực nghiệm

### 5.1. Kết quả huấn luyện mạng `FootNet` (40 Epochs từ trọng số ngẫu nhiên)

Tập dữ liệu 769 khung hình (1.538 mẫu vận động viên qua nhiều giải đấu BWF khác nhau) được chia 85% Train (653 ảnh) và 15% Validation (116 ảnh, 232 mẫu VĐV):

| Chỉ số đánh giá trên tập Validation độc lập | Giá trị đạt được |
| :--- | :---: |
| Số lượng tham số mô hình / Dung lượng file `footnet.pth` | `475,501` params / `1.8 MB` |
| Train Loss / Validation Loss (Epoch 40) | `0.9158` / `0.9050` (không overfitting) |
| **Precision / Recall / F1-Score** (ngưỡng sai số chân $\le 20\,\text{px}$) | **96.55% / 96.55% / 96.55%** |
| **Sai số định vị bàn chân trung vị (Median Foot Error)** | **5.51 pixel** (\~11 cm trên sân thực) |
| **Độ chồng lấp khung bao trung bình (Mean Box IoU)** | **0.667** |

### 5.2. Kết quả thống kê Heatmap bên sân người chơi trong 10 phút thi đấu

Chạy phân tích riêng nửa sân người chơi (`--side near`) trên 10 phút đầu của video thi đấu (`match.mp4`, độ phân giải `640x360 @ 30fps`):

* **Số frame sân hợp lệ được nhận diện tự động:** `2,635` frame (loại bỏ hoàn toàn các đoạn cắt cảnh cận mặt, quay chậm góc ngang và khán giả).
* **Tổng số tọa độ bàn chân VĐV bên sân mình thu thập được:** `2,442` điểm tiếp đất.
* **Nhận xét chuyên môn trên Heatmap:** Bản đồ nhiệt thể hiện rõ quy luật chiến thuật đặc trưng của cầu lông đơn — vùng nhiệt đỏ đậm tập trung tại **vị trí trung tâm sân (base position)** ngay sau vạch giao cầu ngắn dọc theo trục giữa sân (nơi VĐV luôn quay về thủ thế sau mỗi cú đánh), tỏa đều hình chữ X ra 4 góc sân (2 góc lưới bỏ nhỏ và 2 góc cuối sân phông/đập cầu).

![Kết quả Heatmap 10 phút](heatmap.png)

---

## 6. Hướng dẫn cài đặt và chạy chương trình

### Cài đặt thư viện

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### Bước 1: Tự thu thập dữ liệu từ video & Huấn luyện lại mạng CNN từ đầu (tùy chọn vì đã kèm sẵn `footnet.pth`)

```bash
python train.py --video match.mp4 --epochs 40 --output footnet.pth
```

### Bước 2 & 3: Mở giao diện Kéo-Thả, Cắt Video & Xem Heatmap Thời Gian Thực

```bash
python main.py
```

Trình duyệt sẽ tự động mở giao diện điều khiển trực quan:

* **Bên trái:** Khung xem **Video gốc** ở trên; bên dưới là ô **Kéo & Thả video** bất kỳ từ máy, thanh **Cắt đoạn video (Bắt đầu – Kết thúc)**, chọn nửa sân (`near` / `far`), nút chạy/tạm dừng, tải video đã cắt / ảnh Heatmap / video Demo và bảng thông số trực tiếp.
* **Bên phải:** **Heatmap sân người chơi 2D Pixel** cập nhật trực tiếp theo thời gian thực.

*(Nếu muốn chạy nhanh bằng dòng lệnh không mở giao diện Web, thêm cờ `--cli`: `python main.py match.mp4 --cli --minutes 10 --side near`).*