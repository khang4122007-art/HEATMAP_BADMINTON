import argparse
import csv
import random
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

try:
    from src.court_heatmap import COURT_L, COURT_W, DST_CORNERS, detect_court_corners
except ImportError:
    from court_heatmap import COURT_L, COURT_W, DST_CORNERS, detect_court_corners

IN_W, IN_H, STRIDE = 320, 192, 4
OUT_W, OUT_H = IN_W // STRIDE, IN_H // STRIDE


class ConvBNReLU(nn.Module):
    def __init__(self, c_in, c_out, stride=1, dilation=1):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(c_in, c_out, 3, stride=stride, padding=dilation, dilation=dilation, bias=False),
            nn.BatchNorm2d(c_out),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.block(x)


class FootNet(nn.Module):
    """Mạng CNN Anchor-Free tự thiết kế & tự train từ đầu để phát hiện bàn chân + khung VĐV."""

    def __init__(self):
        super().__init__()
        self.s1 = nn.Sequential(ConvBNReLU(3, 24, stride=2), ConvBNReLU(24, 24))           # 1/2
        self.s2 = nn.Sequential(ConvBNReLU(24, 48, stride=2), ConvBNReLU(48, 48))          # 1/4
        self.s3 = nn.Sequential(ConvBNReLU(48, 96, stride=2), ConvBNReLU(96, 96))          # 1/8
        self.s4 = nn.Sequential(ConvBNReLU(96, 128, stride=2), ConvBNReLU(128, 128, dilation=2))  # 1/16

        self.lat3 = nn.Conv2d(96, 64, 1)
        self.lat2 = nn.Conv2d(48, 64, 1)
        self.up4 = nn.Conv2d(128, 64, 1)
        self.head = nn.Sequential(ConvBNReLU(64, 64), nn.Conv2d(64, 5, 1))

    def forward(self, x):
        f2 = self.s2(self.s1(x))
        f3 = self.s3(f2)
        f4 = self.up4(self.s4(f3))
        p3 = self.lat3(f3) + F.interpolate(f4, size=f3.shape[-2:], mode="bilinear", align_corners=False)
        p2 = self.lat2(f2) + F.interpolate(p3, size=f2.shape[-2:], mode="bilinear", align_corners=False)
        raw = self.head(p2)
        hm = torch.sigmoid(raw[:, 0:1]).clamp(1e-4, 1 - 1e-4)
        off = torch.sigmoid(raw[:, 1:3])  # [dx, dy] trong [0, 1]
        wh = F.softplus(raw[:, 3:5])      # [w_grid, h_grid] theo đơn vị lưới đầu ra
        return torch.cat([hm, off, wh], dim=1)


@torch.no_grad()
def decode_footnet(pred, orig_w, orig_h, conf=0.32, top_k=6):
    """Giải mã đầu ra mạng FootNet thành danh sách (score, [x1,y1,x2,y2], (fx,fy))."""
    hm = pred[0:1, 0:1]
    peaks = (hm == F.max_pool2d(hm, kernel_size=5, stride=1, padding=2)) & (hm >= conf)
    scores = (hm * peaks.float())[0, 0]
    ys, xs = torch.where(scores > 0)
    if len(scores[ys, xs]) == 0:
        return []
    order = torch.argsort(scores[ys, xs], descending=True)[:top_k]
    dets = []
    for idx in order:
        gy, gx = int(ys[idx]), int(xs[idx])
        sc = float(scores[gy, gx])
        dx, dy, gw, gh = [float(v) for v in pred[0, 1:5, gy, gx]]
        fx = (gx + dx) * STRIDE / IN_W * orig_w
        fy = (gy + dy) * STRIDE / IN_H * orig_h
        bw, bh = gw / OUT_W * orig_w, gh / OUT_H * orig_h
        dets.append((sc, [fx - 0.5 * bw, fy - bh, fx + 0.5 * bw, fy], (fx, fy)))
    return dets


def _extract_rally_samples(frames, corners):
    """Tách VĐV tự động từ chuỗi frame cùng góc máy bằng nền trung vị thời gian + khử bóng đổ."""
    h, w = frames[0].shape[:2]
    H = cv2.getPerspectiveTransform(corners, DST_CORNERS)
    H_inv = np.linalg.inv(H)
    bg = np.median(np.stack(frames, axis=0), axis=0).astype(np.float32)

    poly_m = np.array([[[-0.6, -0.7], [COURT_W + 0.6, -0.7], [COURT_W + 0.6, COURT_L + 0.7], [-0.6, COURT_L + 0.7]]], dtype=np.float32)
    poly_px = cv2.perspectiveTransform(poly_m, H_inv)[0]
    poly_px[0, 1] = max(0, poly_px[0, 1] - h * 0.20)
    poly_px[1, 1] = max(0, poly_px[1, 1] - h * 0.20)
    roi_mask = np.zeros((h, w), dtype=np.uint8)
    cv2.fillConvexPoly(roi_mask, np.rint(poly_px).astype(np.int32), 255)

    samples = []
    for f_u8 in frames:
        f = f_u8.astype(np.float32)
        diff = np.max(np.abs(f - bg), axis=2)
        f_sum, b_sum = f.sum(2, keepdims=True) + 15.0, bg.sum(2, keepdims=True) + 15.0
        ratio = f_sum[..., 0] / b_sum[..., 0]
        chrom = np.max(np.abs(f / f_sum - bg / b_sum), axis=2)
        shadow = (ratio > 0.52) & (ratio < 0.98) & (chrom < 0.055) & (diff < 55.0)

        fg = ((diff > 26.0) & (~shadow) & (roi_mask > 0)).astype(np.uint8) * 255
        fg = cv2.morphologyEx(fg, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)))
        closed = cv2.morphologyEx(fg, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (9, 21)))

        num, _, stats, _ = cv2.connectedComponentsWithStats(closed)
        far_best, near_best = None, None
        for i in range(1, num):
            x, y, bw, bh, area = stats[i]
            if area < 90 or bh < 22 or bw < 10 or bh > h * 0.36 or bw > w * 0.22 or not (0.75 <= bh / float(bw) <= 4.2):
                continue
            ys, xs = np.where(fg[y : y + bh, x : x + bw] > 0)
            if len(ys) < 40:
                continue
            x1, y1 = int(x + xs.min()), int(y + ys.min())
            x2, y2 = int(x + xs.max() + 1), int(y + ys.max() + 1)
            fx, fy = 0.5 * (x1 + x2), float(y2)
            xm, ym = cv2.perspectiveTransform(np.array([[[fx, fy]]], dtype=np.float32), H)[0, 0]
            if not (-0.6 <= xm <= COURT_W + 0.6 and -0.8 <= ym <= COURT_L + 0.8):
                continue
            if ym < COURT_L * 0.5 and ( y2 - y1 ) <= h * 0.24:
                if far_best is None or len(ys) > far_best[0]:
                    far_best = (len(ys), [x1, y1, x2, y2])
            elif ym >= COURT_L * 0.5 and ( y2 - y1 ) >= h * 0.10:
                if near_best is None or len(ys) > near_best[0]:
                    near_best = (len(ys), [x1, y1, x2, y2])

        if near_best:
            b2 = near_best[1]
            if far_best:
                b1 = far_best[1]
                if min(b1[2], b2[2]) <= max(b1[0], b2[0]) or min(b1[3], b2[3]) <= max(b1[1], b2[1]):
                    samples.append((f_u8, [b1, b2]))
            else:
                # Hỗ trợ cả video chỉ quay đúng 1 nửa sân của người chơi
                samples.append((f_u8, [b2]))
    return samples


def collect_dataset(video_path, data_dir, max_samples=900):
    """Bước 1a: Thu thập dữ liệu huấn luyện từ video thi đấu (100% xử lý ảnh cổ điển, không dùng YOLO)."""
    img_dir = Path(data_dir) / "images"
    img_dir.mkdir(parents=True, exist_ok=True)
    cap = cv2.VideoCapture(str(video_path))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    step = max(3, total // 3600)

    rally, r_corners, raw_samples = [], None, []
    idx = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if idx % step == 0:
            corners = detect_court_corners(frame)
            if corners is None or (r_corners is not None and np.mean(np.linalg.norm(corners - r_corners, axis=1)) > 12.0):
                if len(rally) >= 12:
                    raw_samples.extend(_extract_rally_samples(rally, r_corners))
                rally, r_corners = ([frame], corners) if corners is not None else ([], None)
            else:
                rally.append(frame)
                r_corners = corners if r_corners is None else 0.8 * r_corners + 0.2 * corners
        idx += 1
    if len(rally) >= 12:
        raw_samples.extend(_extract_rally_samples(rally, r_corners))
    cap.release()

    if len(raw_samples) > max_samples:
        picks = np.linspace(0, len(raw_samples) - 1, max_samples, dtype=int)
        raw_samples = [raw_samples[i] for i in picks]

    csv_path = Path(data_dir) / "labels.csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["file", "width", "height", "x1", "y1", "x2", "y2", "foot_x", "foot_y"])
        for i, (frame, boxes) in enumerate(raw_samples):
            name = f"sample_{i:04d}.jpg"
            cv2.imwrite(str(img_dir / name), frame, [cv2.IMWRITE_JPEG_QUALITY, 85])
            h_img, w_img = frame.shape[:2]
            for x1, y1, x2, y2 in boxes:
                writer.writerow([name, w_img, h_img, x1, y1, x2, y2, round(0.5 * (x1 + x2), 1), y2])
    print(f"[Data] Đã thu thập {len(raw_samples)} ảnh gán nhãn sạch vào {csv_path}")


def load_labels_csv(csv_path):
    """Đọc nhãn huấn luyện từ file labels.csv và gom nhóm theo từng ảnh."""
    grouped = {}
    with open(csv_path, "r", newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            name = row["file"]
            rec = grouped.setdefault(name, {"file": name, "width": int(row["width"]), "height": int(row["height"]), "boxes": []})
            rec["boxes"].append([int(float(row["x1"])), int(float(row["y1"])), int(float(row["x2"])), int(float(row["y2"]))])
    return list(grouped.values())


class FootDataset(Dataset):
    def __init__(self, data_dir, items, augment=True):
        self.img_dir = Path(data_dir) / "images"
        self.items = items
        self.augment = augment

    def __len__(self):
        return len(self.items)

    def __getitem__(self, idx):
        rec = self.items[idx]
        img = cv2.imread(str(self.img_dir / rec["file"]))
        h, w = img.shape[:2]
        boxes = [list(b) for b in rec["boxes"]]

        if self.augment:
            if random.random() < 0.5:
                img = cv2.flip(img, 1)
                boxes = [[w - b[2], b[1], w - b[0], b[3]] for b in boxes]
            if random.random() < 0.35:
                # Đổi kênh màu để mạng học hình dáng VĐV bất kể màu sân (xanh/đỏ) hay màu áo
                img = img[:, :, random.choice([(0, 1, 2), (2, 1, 0), (1, 0, 2)])]
            alpha = random.uniform(0.75, 1.25)
            beta = random.uniform(-20, 20)
            img = np.clip(img.astype(np.float32) * alpha + beta, 0, 255).astype(np.uint8)

        img_rs = cv2.resize(img, (IN_W, IN_H), interpolation=cv2.INTER_LINEAR)
        tensor_img = torch.from_numpy(cv2.cvtColor(img_rs, cv2.COLOR_BGR2RGB)).permute(2, 0, 1).float() / 255.0

        hm = np.zeros((1, OUT_H, OUT_W), dtype=np.float32)
        reg = np.zeros((4, OUT_H, OUT_W), dtype=np.float32)
        mask = np.zeros((1, OUT_H, OUT_W), dtype=np.float32)
        yy, xx = np.ogrid[:OUT_H, :OUT_W]

        for x1, y1, x2, y2 in boxes:
            fx = np.clip(0.5 * (x1 + x2) / w * OUT_W, 0, OUT_W - 1.001)
            fy = np.clip(y2 / h * OUT_H, 0, OUT_H - 1.001)
            gx, gy = int(fx), int(fy)
            sigma = max(1.6, (y2 - y1) / h * OUT_H * 0.14)
            gauss = np.exp(-((xx - gx) ** 2 + (yy - gy) ** 2) / (2 * sigma * sigma))
            hm[0] = np.maximum(hm[0], gauss)
            reg[:, gy, gx] = [fx - gx, fy - gy, (x2 - x1) / w * OUT_W, (y2 - y1) / h * OUT_H]
            mask[0, gy, gx] = 1.0

        return tensor_img, torch.from_numpy(hm), torch.from_numpy(reg), torch.from_numpy(mask)


def focal_reg_loss(pred, gt_hm, gt_reg, mask):
    hm = pred[:, 0:1]
    pos_m = (gt_hm == 1.0).float()
    neg_w = torch.pow(1.0 - gt_hm, 4)
    pos_loss = -torch.log(hm) * torch.pow(1.0 - hm, 2) * pos_m
    neg_loss = -torch.log(1.0 - hm) * torch.pow(hm, 2) * neg_w * (1.0 - pos_m)
    num_pos = pos_m.sum().clamp(min=1.0)
    l_hm = (pos_loss.sum() + neg_loss.sum()) / num_pos
    denom = mask.sum().clamp(min=1.0)
    l_off = (F.l1_loss(pred[:, 1:3], gt_reg[:, 0:2], reduction="none") * mask).sum() / (denom * 2.0)
    l_wh = (F.l1_loss(pred[:, 3:5], gt_reg[:, 2:4], reduction="none") * mask).sum() / (denom * 2.0)
    return l_hm + 1.0 * l_off + 0.25 * l_wh


def train_footnet(data_dir, model_out="footnet.pth", epochs=35, batch_size=24):
    """Bước 1b: Huấn luyện mạng FootNet từ trọng số ngẫu nhiên (train from scratch)."""
    records = load_labels_csv(Path(data_dir) / "labels.csv")
    random.Random(42).shuffle(records)
    split = int(len(records) * 0.85)
    train_ld = DataLoader(FootDataset(data_dir, records[:split], augment=True), batch_size=batch_size, shuffle=True)
    val_ld = DataLoader(FootDataset(data_dir, records[split:], augment=False), batch_size=batch_size)

    device = torch.device("mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu"))
    print(f"[Train] Thiết bị: {device} | Train: {split} ảnh | Val: {len(records) - split} ảnh | Epochs: {epochs}")

    model = FootNet().to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=2.5e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-4)

    best_val = float("inf")
    for ep in range(1, epochs + 1):
        model.train()
        tr_loss = 0.0
        for imgs, hm, reg, msk in train_ld:
            imgs, hm, reg, msk = imgs.to(device), hm.to(device), reg.to(device), msk.to(device)
            opt.zero_grad()
            loss = focal_reg_loss(model(imgs), hm, reg, msk)
            loss.backward()
            opt.step()
            tr_loss += float(loss.item()) * len(imgs)
        sched.step()

        model.eval()
        va_loss = 0.0
        with torch.no_grad():
            for imgs, hm, reg, msk in val_ld:
                imgs, hm, reg, msk = imgs.to(device), hm.to(device), reg.to(device), msk.to(device)
                va_loss += float(focal_reg_loss(model(imgs), hm, reg, msk).item()) * len(imgs)

        tr_loss /= max(1, split)
        va_loss /= max(1, len(records) - split)
        if va_loss < best_val:
            best_val = va_loss
            torch.save(model.state_dict(), model_out)
        if ep == 1 or ep % 5 == 0 or ep == epochs:
            print(f"  Epoch {ep:02d}/{epochs} | Train Loss: {tr_loss:.4f} | Val Loss: {va_loss:.4f} | Best: {best_val:.4f}")
    print(f"[Train] Hoàn tất! Đã lưu model tự train tại: {Path(model_out).resolve()}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Thu thập dữ liệu và tự train mạng CNN FootNet từ đầu.")
    ap.add_argument("--video", default="data/match.mp4", help="Video cầu lông dùng để trích xuất dữ liệu")
    ap.add_argument("--data", default="data/dataset", help="Thư mục lưu dữ liệu train")
    ap.add_argument("--output", default="weights/footnet.pth", help="Đường dẫn lưu trọng số model")
    ap.add_argument("--epochs", type=int, default=35)
    ap.add_argument("--samples", type=int, default=900)
    args = ap.parse_args()

    if not (Path(args.data) / "labels.csv").is_file():
        collect_dataset(args.video, args.data, max_samples=args.samples)
    train_footnet(args.data, args.output, epochs=args.epochs)
