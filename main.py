import argparse
from pathlib import Path

import cv2
import numpy as np
import torch

from court_heatmap import (
    COURT_L,
    COURT_W,
    DST_CORNERS,
    HALF_L,
    MARGIN_M,
    SCALE,
    court_canvas_size,
    detect_court_corners,
    meter_to_pixel,
    render_heatmap,
)
from train import IN_H, IN_W, FootNet, decode_footnet


def in_player_half(xm, ym, side):
    """Kiểm tra tọa độ bàn chân có nằm trong nửa sân người chơi được chọn hay không."""
    if not (-0.40 <= xm <= COURT_W + 0.40):
        return False
    if side == "near":
        return (HALF_L - 0.10) <= ym <= (COURT_L + 0.40)
    return -0.40 <= ym <= (HALF_L + 0.10)


def update_player_state(state, box, foot_px, H, side, frame_h):
    """Quy đổi tọa độ bàn chân VĐV bên sân mình sang mét thực và nội suy khi bật nhảy."""
    fx, fy = foot_px
    bh = max(1.0, box[3] - box[1])
    xm, ym = [float(v) for v in cv2.perspectiveTransform(np.array([[[fx, fy]]], dtype=np.float32), H)[0, 0]]
    if not in_player_half(xm, ym, side):
        return []

    thr = max(8.0, frame_h * 0.014)
    prev_y = state.get("last_fy")
    base_h = state.get("base_h", bh)

    if state.get("jump_from") is not None:
        state["jump_n"] += 1
        if prev_y is not None and (fy - prev_y > thr * 0.25) and bh >= base_h * 0.85:
            sx, sy = state["jump_from"]
            steps = max(1, state["jump_n"])
            pts = [(sx + (xm - sx) * k / steps, sy + (ym - sy) * k / steps) for k in range(1, steps + 1)]
            state.update({"last_ground": (xm, ym), "jump_from": None, "jump_n": 0, "last_fy": fy, "base_h": 0.8 * base_h + 0.2 * bh})
            return pts
        if state["jump_n"] >= 12:
            state.update({"jump_from": None, "jump_n": 0})
        state["last_fy"] = fy
        return []

    if prev_y is not None and (prev_y - fy > thr) and state.get("last_ground") is not None:
        state.update({"jump_from": state["last_ground"], "jump_n": 1, "last_fy": fy})
        return []

    state.update({"last_fy": fy, "last_ground": (xm, ym), "base_h": 0.9 * base_h + 0.1 * bh})
    return [(xm, ym)]


def map_to_accumulator(acc, xm, ym, side):
    """Ánh xạ tọa độ thực (mét) của VĐV sân mình vào ma trận tích lũy sân 2D Pixel."""
    # Giữ nguyên hướng nhìn camera: near -> y_local = ym - 6.7 (0m ở lưới trên, 6.7m ở cuối sân dưới)
    tx = xm
    ty = (ym - HALF_L) if side == "near" else ym
    if not (-0.40 <= tx <= COURT_W + 0.40 and -0.15 <= ty <= HALF_L + 0.40):
        return False
    px, py = meter_to_pixel(tx, ty)
    if 0 <= px < acc.shape[1] and 0 <= py < acc.shape[0]:
        acc[py, px] += 1.0
        return True
    return False


def draw_demo_frame(frame, corners, player_det, acc, hm_panel, side, elapsed_s, count):
    """Vẽ khung nửa sân người chơi, phủ nhiệt trực tiếp lên nửa sân đó và ghép sân 2D Pixel."""
    vis = frame.copy()
    H_inv = cv2.getPerspectiveTransform(DST_CORNERS, corners)
    y0, y1 = (HALF_L, COURT_L) if side == "near" else (0.0, HALF_L)

    # Chiếu ngược vùng nhiệt từ sân 2D phủ nhẹ lên đúng nửa sân người chơi trên video
    if float(acc.max()) > 0:
        heat = cv2.GaussianBlur(acc, (0, 0), sigmaX=SCALE * 0.24, sigmaY=SCALE * 0.24)
        pos = heat[heat > heat.max() * 0.01]
        sc = max(float(np.percentile(pos, 97)) if len(pos) else float(heat.max()), 1e-6)
        norm = np.uint8(np.power(np.clip(heat / sc, 0.0, 1.0), 0.65) * 255)
        cmap = cv2.applyColorMap(norm, cv2.COLORMAP_JET)

        src_canvas = np.array(
            [
                meter_to_pixel(0, 0),
                meter_to_pixel(COURT_W, 0),
                meter_to_pixel(COURT_W, HALF_L),
                meter_to_pixel(0, HALF_L),
            ],
            dtype=np.float32,
        )
        dst_half_m = np.array([[[0, y0], [COURT_W, y0], [COURT_W, y1], [0, y1]]], dtype=np.float32)
        dst_half_px = cv2.perspectiveTransform(dst_half_m, H_inv)[0].astype(np.float32)
        M_warp = cv2.getPerspectiveTransform(src_canvas, dst_half_px)
        w_color = cv2.warpPerspective(cmap, M_warp, (vis.shape[1], vis.shape[0]))
        w_mask = cv2.warpPerspective(norm, M_warp, (vis.shape[1], vis.shape[0])) > 20
        vis[w_mask] = cv2.addWeighted(vis[w_mask], 0.50, w_color[w_mask], 0.50, 0)
    else:
        dst_half_m = np.array([[[0, y0], [COURT_W, y0], [COURT_W, y1], [0, y1]]], dtype=np.float32)
        dst_half_px = cv2.perspectiveTransform(dst_half_m, H_inv)[0]

    # Chỉ khoanh vùng đúng nửa sân người chơi (màu vàng) và chỉ vẽ VĐV bên sân đó
    cv2.polylines(vis, [np.rint(dst_half_px).astype(np.int32)], True, (0, 235, 255), 2, cv2.LINE_AA)
    if player_det is not None:
        (bx1, by1, bx2, by2), (fx, fy) = player_det
        cv2.rectangle(vis, (int(bx1), int(by1)), (int(bx2), int(by2)), (0, 0, 255), 2)
        cv2.circle(vis, (int(fx), int(fy)), 5, (0, 255, 0), -1)

    cv2.rectangle(vis, (8, 8), (355, 40), (0, 0, 0), -1)
    cv2.putText(vis, f"Half: {side} | Time: {elapsed_s:5.1f}s | Samples: {count}", (14, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (255, 255, 255), 2, cv2.LINE_AA)
    pw = max(1, int(round(hm_panel.shape[1] * vis.shape[0] / hm_panel.shape[0])))
    panel_rs = cv2.resize(hm_panel, (pw, vis.shape[0]), interpolation=cv2.INTER_NEAREST)
    return np.hstack([vis, panel_rs])


def main():
    ap = argparse.ArgumentParser(description="Tạo Heatmap vùng hoạt động riêng bên sân người chơi từ model FootNet tự train.")
    ap.add_argument("video", nargs="?", default="match.mp4", help="Đường dẫn video trận đấu (mặc định: match.mp4)")
    ap.add_argument("--model", default="footnet.pth", help="Trọng số mạng FootNet tự train")
    ap.add_argument("--minutes", type=float, default=10.0, help="Thời gian thống kê (mặc định: 10 phút)")
    ap.add_argument("--sample-fps", type=float, default=10.0, help="Số frame phân tích mỗi giây")
    ap.add_argument("--side", choices=("near", "far"), default="near", help="Nửa sân người chơi cần thống kê: near = sân mình/gần camera (mặc định), far = sân bên kia")
    ap.add_argument("--conf", type=float, default=0.24, help="Ngưỡng tin cậy phát hiện bàn chân")
    ap.add_argument("--output", default="heatmap.png", help="Ảnh kết quả Heatmap")
    ap.add_argument("--save-demo", default="demo.mp4", help="Xuất video demo (< 2 phút); truyền '' để tắt")
    ap.add_argument("--demo-seconds", type=float, default=50.0, help="Thời lượng video demo xuất ra (< 120s)")
    ap.add_argument("--no-show", action="store_true", help="Chạy ngầm nhanh không mở cửa sổ xem trực tiếp")
    args = ap.parse_args()

    model_path = Path(args.model)
    if not model_path.is_file():
        raise FileNotFoundError(f"Chưa có model {model_path}. Hãy chạy: python train.py --video {args.video}")

    device = torch.device("mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu"))
    model = FootNet().to(device)
    model.load_state_dict(torch.load(model_path, map_location=device, weights_only=True))
    model.eval()

    cap = cv2.VideoCapture(str(args.video))
    if not cap.isOpened():
        raise RuntimeError(f"Không mở được video: {args.video}")

    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    step = max(1, int(round(fps / args.sample_fps)))
    max_frames = int(fps * args.minutes * 60)

    w_px, h_px = court_canvas_size()
    acc = np.zeros((h_px, w_px), dtype=np.float32)

    state = {}
    smooth_corners = None
    writer, demo_frames_written = None, 0
    max_demo_frames = int(args.sample_fps * min(args.demo_seconds, 115.0))

    f_idx, sampled, valid_frames, total_pts = 0, 0, 0, 0
    total_to_process = min(max_frames, int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or max_frames)
    print(f"[Run] Thống kê nửa sân '{args.side}' trên {device.type.upper()} (nhấn Q hoặc ESC trên cửa sổ video để dừng sớm)...")
    while f_idx < max_frames:
        ok, frame = cap.read()
        if not ok:
            break
        if f_idx % step == 0:
            sampled += 1
            corners = detect_court_corners(frame)
            if corners is None:
                smooth_corners = None
                state = {}
            else:
                if smooth_corners is not None and np.mean(np.linalg.norm(corners - smooth_corners, axis=1)) < 12.0:
                    smooth_corners = 0.75 * smooth_corners + 0.25 * corners
                else:
                    smooth_corners = corners
                    state = {}

                H = cv2.getPerspectiveTransform(smooth_corners, DST_CORNERS)
                inp = cv2.resize(frame, (IN_W, IN_H), interpolation=cv2.INTER_LINEAR)
                t_in = torch.from_numpy(cv2.cvtColor(inp, cv2.COLOR_BGR2RGB)).permute(2, 0, 1).unsqueeze(0).float().to(device) / 255.0
                raw_dets = decode_footnet(model(t_in), frame.shape[1], frame.shape[0], conf=args.conf)

                # Chỉ lấy duy nhất VĐV thuộc nửa sân người chơi đang xét (bỏ qua đối thủ bên kia lưới)
                player_det = None
                for sc, box, foot in raw_dets:
                    xm, ym = cv2.perspectiveTransform(np.array([[[foot[0], foot[1]]]], dtype=np.float32), H)[0, 0]
                    if in_player_half(float(xm), float(ym), args.side):
                        player_det = (box, foot)
                        break

                if player_det is not None:
                    box, foot = player_det
                    for xm, ym in update_player_state(state, box, foot, H, args.side, frame.shape[0]):
                        if map_to_accumulator(acc, xm, ym, args.side):
                            total_pts += 1
                valid_frames += 1

                need_demo = bool(args.save_demo and demo_frames_written < max_demo_frames)
                if need_demo or not args.no_show:
                    hm_img = render_heatmap(acc, args.side)
                    combo = draw_demo_frame(frame, smooth_corners, player_det, acc, hm_img, args.side, f_idx / fps, total_pts)
                    if need_demo:
                        if writer is None:
                            writer = cv2.VideoWriter(args.save_demo, cv2.VideoWriter_fourcc(*"avc1"), args.sample_fps, (combo.shape[1], combo.shape[0]))
                            if not writer.isOpened():
                                writer = cv2.VideoWriter(args.save_demo, cv2.VideoWriter_fourcc(*"mp4v"), args.sample_fps, (combo.shape[1], combo.shape[0]))
                        writer.write(combo)
                        demo_frames_written += 1
                    if not args.no_show:
                        cv2.imshow("Badminton FootNet Heatmap Live", combo)
                        if (cv2.waitKey(1) & 0xFF) in (27, ord("q")):
                            break

            if sampled % 300 == 0:
                pct = min(100.0, f_idx / max(1, total_to_process) * 100)
                print(f"  [{pct:5.1f}%] Đã quét {f_idx / fps / 60:.1f} phút | {valid_frames} frame sân | {total_pts} tọa độ chân ({args.side})")
        f_idx += 1

    cap.release()
    if writer is not None:
        writer.release()
    if not args.no_show:
        cv2.destroyAllWindows()

    final_hm = render_heatmap(acc, args.side)
    cv2.imwrite(args.output, final_hm)
    print(f"[Done] Đã xử lý {f_idx / fps / 60:.2f} phút | {valid_frames} frame sân hợp lệ | {total_pts} tọa độ bàn chân bên sân '{args.side}'.")
    print(f"[Done] Lưu Heatmap tại: {Path(args.output).resolve()}")
    if writer is not None:
        print(f"[Done] Lưu Video Demo ({demo_frames_written / args.sample_fps:.1f}s) tại: {Path(args.save_demo).resolve()}")


if __name__ == "__main__":
    main()
