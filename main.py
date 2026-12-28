import argparse
import base64
import json
import socket
import tempfile
import threading
import time
import urllib.parse
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import cv2
import numpy as np
import torch

from court_heatmap import (
    COURT_L,
    COURT_W,
    DST_CORNERS,
    HALF_L,
    SCALE,
    build_pixel_court,
    court_canvas_size,
    detect_court_corners,
    meter_to_pixel,
    render_heatmap,
)
from train import IN_H, IN_W, FootNet, decode_footnet

BASE_DIR = Path(__file__).resolve().parent


def in_player_half(xm, ym, side):
    """Kiểm tra tọa độ bàn chân có nằm trong nửa sân người chơi được chọn hay không."""
    if not (-0.40 <= xm <= COURT_W + 0.40):
        return False
    return ((HALF_L - 0.10) <= ym <= (COURT_L + 0.40)) if side == "near" else (-0.40 <= ym <= (HALF_L + 0.10))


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
    tx, ty = xm, ((ym - HALF_L) if side == "near" else ym)
    if not (-0.40 <= tx <= COURT_W + 0.40 and -0.15 <= ty <= HALF_L + 0.40):
        return False
    px, py = meter_to_pixel(tx, ty)
    if 0 <= px < acc.shape[1] and 0 <= py < acc.shape[0]:
        acc[py, px] += 1.0
        return True
    return False


def annotate_video_frame(frame, corners, player_det, acc, side, show_overlay=True):
    """Vẽ khung nửa sân người chơi, phủ nhiệt trực tiếp lên nửa sân đó trên khung video."""
    if not show_overlay or corners is None:
        return frame
    vis = frame.copy()
    H_inv = cv2.getPerspectiveTransform(DST_CORNERS, corners)
    y0, y1 = (HALF_L, COURT_L) if side == "near" else (0.0, HALF_L)
    dst_half_m = np.array([[[0, y0], [COURT_W, y0], [COURT_W, y1], [0, y1]]], dtype=np.float32)
    dst_half_px = cv2.perspectiveTransform(dst_half_m, H_inv)[0].astype(np.float32)

    if float(acc.max()) > 0:
        heat = cv2.GaussianBlur(acc, (0, 0), sigmaX=SCALE * 0.24, sigmaY=SCALE * 0.24)
        pos = heat[heat > heat.max() * 0.01]
        sc = max(float(np.percentile(pos, 97)) if len(pos) else float(heat.max()), 1e-6)
        norm = np.uint8(np.power(np.clip(heat / sc, 0.0, 1.0), 0.65) * 255)
        cmap = cv2.applyColorMap(norm, cv2.COLORMAP_JET)
        src_canvas = np.array([meter_to_pixel(0, 0), meter_to_pixel(COURT_W, 0), meter_to_pixel(COURT_W, HALF_L), meter_to_pixel(0, HALF_L)], dtype=np.float32)
        M_warp = cv2.getPerspectiveTransform(src_canvas, dst_half_px)
        w_color = cv2.warpPerspective(cmap, M_warp, (vis.shape[1], vis.shape[0]))
        w_mask = cv2.warpPerspective(norm, M_warp, (vis.shape[1], vis.shape[0])) > 20
        vis[w_mask] = cv2.addWeighted(vis[w_mask], 0.50, w_color[w_mask], 0.50, 0)

    cv2.polylines(vis, [np.rint(dst_half_px).astype(np.int32)], True, (0, 235, 255), 2, cv2.LINE_AA)
    if player_det is not None:
        (bx1, by1, bx2, by2), (fx, fy) = player_det
        cv2.rectangle(vis, (int(bx1), int(by1)), (int(bx2), int(by2)), (0, 0, 255), 2)
        cv2.circle(vis, (int(fx), int(fy)), 5, (0, 255, 0), -1)
    return vis


def encode_jpg_b64(img, quality=82):
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, quality])
    return base64.b64encode(buf.tobytes()).decode("ascii") if ok else ""


def inspect_video(path):
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        return None
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    cap.release()
    return {"fps": fps, "frames": frames, "duration": frames / max(fps, 1e-3), "width": w, "height": h}


class HeatmapEngine:
    """Bộ điều phối xử lý video đã cắt & phát luồng Heatmap thời gian thực cho giao diện Web."""

    def __init__(self, model_path):
        self.device = torch.device("mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu"))
        self.model = FootNet().to(self.device)
        state_dict = torch.load(model_path, map_location=self.device, weights_only=True)
        self.model.load_state_dict({k: v.float() for k, v in state_dict.items()})
        self.model.eval()

        self.cond = threading.Condition()
        self.seq = 0
        self.video_path = BASE_DIR / "match.mp4" if (BASE_DIR / "match.mp4").is_file() else None
        self.filename = "match.mp4" if self.video_path else ""
        self.show_overlay = True
        self.stop_flag = False
        self.paused = False
        self.worker = None
        self.payload = {
            "state": "idle",
            "progress": 0.0,
            "current_sec": 0.0,
            "end_sec": 0.0,
            "valid_frames": 0,
            "foot_samples": 0,
            "video_b64": "",
            "heatmap_b64": encode_jpg_b64(build_pixel_court("near"), 90),
        }

    def notify(self, **updates):
        with self.cond:
            self.payload.update(updates)
            self.seq += 1
            self.cond.notify_all()

    def stop(self):
        self.stop_flag = True
        self.paused = False
        if self.worker and self.worker.is_alive():
            self.worker.join(timeout=3.0)

    def start(self, start_sec, end_sec, side="near", sample_fps=0, show_overlay=True):
        if not self.video_path or not Path(self.video_path).is_file():
            return
        self.stop()
        self.stop_flag = False
        self.paused = False
        self.show_overlay = bool(show_overlay)
        self.worker = threading.Thread(target=self._run, args=(start_sec, end_sec, side, sample_fps), daemon=True)
        self.worker.start()

    def _run(self, start_sec, end_sec, side, sample_fps=0):
        cap = cv2.VideoCapture(str(self.video_path))
        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        start_f = max(0, int(round(start_sec * fps)))
        end_f = min(total_frames, max(start_f + 1, int(round(end_sec * fps))))
        # sample_fps <= 0 -> Chạy ở mức FPS tối đa (xử lý toàn bộ các frame, không giới hạn)
        step = 1 if sample_fps <= 0 else max(1, int(round(fps / sample_fps)))
        out_fps = fps if step == 1 else sample_fps

        w_px, h_px = court_canvas_size()
        acc = np.zeros((h_px, w_px), dtype=np.float32)
        hm_img = render_heatmap(acc, side)
        self.notify(state="running", progress=0.0, current_sec=start_sec, end_sec=end_sec, valid_frames=0, foot_samples=0, heatmap_b64=encode_jpg_b64(hm_img, 90))

        cap.set(cv2.CAP_PROP_POS_FRAMES, start_f)
        f_idx = start_f
        smooth_corners, state, prev_small = None, {}, None
        valid_frames, total_pts = 0, 0
        writer, demo_frames, max_demo = None, 0, int(out_fps * 50)
        last_push = 0.0

        while f_idx < end_f and not self.stop_flag:
            ok, frame = cap.read()
            if not ok:
                break
            if (f_idx - start_f) % step == 0:
                small_g = cv2.cvtColor(cv2.resize(frame, (160, 90)), cv2.COLOR_BGR2GRAY)
                scene_cut = prev_small is None or float(np.mean(cv2.absdiff(small_g, prev_small))) > 13.0
                prev_small = small_g

                need_redetect = scene_cut or (smooth_corners is None and (f_idx - start_f) % 3 == 0) or (smooth_corners is not None and (f_idx - start_f) % 8 == 0)
                if need_redetect:
                    corners = detect_court_corners(frame)
                    if corners is None:
                        smooth_corners, state = None, {}
                    elif smooth_corners is not None and not scene_cut and np.mean(np.linalg.norm(corners - smooth_corners, axis=1)) < 12.0:
                        smooth_corners = 0.75 * smooth_corners + 0.25 * corners
                    else:
                        smooth_corners, state = corners, {}

                player_det = None
                if smooth_corners is not None:
                    H = cv2.getPerspectiveTransform(smooth_corners, DST_CORNERS)
                    inp = cv2.resize(frame, (IN_W, IN_H), interpolation=cv2.INTER_LINEAR)
                    t_in = torch.from_numpy(cv2.cvtColor(inp, cv2.COLOR_BGR2RGB)).permute(2, 0, 1).unsqueeze(0).float().to(self.device) / 255.0
                    for _sc, box, foot in decode_footnet(self.model(t_in), frame.shape[1], frame.shape[0], conf=0.24):
                        xm, ym = cv2.perspectiveTransform(np.array([[[foot[0], foot[1]]]], dtype=np.float32), H)[0, 0]
                        if in_player_half(float(xm), float(ym), side):
                            player_det = (box, foot)
                            break

                    if player_det is not None:
                        for xm, ym in update_player_state(state, player_det[0], player_det[1], H, side, frame.shape[0]):
                            if map_to_accumulator(acc, xm, ym, side):
                                total_pts += 1
                    valid_frames += 1

                now = time.monotonic()
                if now - last_push >= 0.016 or f_idx == end_f - 1:
                    last_push = now
                    hm_img = render_heatmap(acc, side)
                    vis_left = annotate_video_frame(frame, smooth_corners, player_det, acc, side, self.show_overlay)
                    pct = min(100.0, (f_idx - start_f + 1) / max(1, end_f - start_f) * 100.0)
                    self.notify(
                        state="running",
                        progress=pct,
                        current_sec=f_idx / fps,
                        valid_frames=valid_frames,
                        foot_samples=total_pts,
                        video_b64=encode_jpg_b64(vis_left, 78),
                        heatmap_b64=encode_jpg_b64(hm_img, 90),
                    )
                    if demo_frames < max_demo and smooth_corners is not None:
                        pw = max(1, int(round(hm_img.shape[1] * vis_left.shape[0] / hm_img.shape[0])))
                        combo = np.hstack([vis_left, cv2.resize(hm_img, (pw, vis_left.shape[0]), interpolation=cv2.INTER_NEAREST)])
                        if writer is None:
                            demo_out = str(BASE_DIR / "demo.mp4")
                            writer = cv2.VideoWriter(demo_out, cv2.VideoWriter_fourcc(*"avc1"), min(30.0, out_fps), (combo.shape[1], combo.shape[0]))
                            if not writer.isOpened():
                                writer = cv2.VideoWriter(demo_out, cv2.VideoWriter_fourcc(*"mp4v"), min(30.0, out_fps), (combo.shape[1], combo.shape[0]))
                        writer.write(combo)
                        demo_frames += 1
            f_idx += 1

        cap.release()
        if writer is not None:
            writer.release()
        final_hm = render_heatmap(acc, side)
        cv2.imwrite(str(BASE_DIR / "heatmap.png"), final_hm)
        self.notify(state="idle" if self.stop_flag else "done", progress=100.0 if not self.stop_flag else self.payload["progress"], heatmap_b64=encode_jpg_b64(final_hm, 92))


ENGINE = None


class AppHandler(BaseHTTPRequestHandler):
    def log_message(self, fmt, *args):
        return

    def _json(self, obj, code=200):
        raw = json.dumps(obj).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def _send_file(self, path, mime, download_name=None):
        p = Path(path)
        if not p.is_file():
            self.send_error(404)
            return
        size = p.stat().st_size
        range_hdr = self.headers.get("Range")
        if range_hdr and range_hdr.startswith("bytes=") and not download_name:
            s_str, e_str = range_hdr[6:].split("-", 1)
            start = int(s_str) if s_str else 0
            end = min(size - 1, int(e_str) if e_str else size - 1)
            length = max(0, end - start + 1)
            self.send_response(206)
            self.send_header("Content-Type", mime)
            self.send_header("Accept-Ranges", "bytes")
            self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
            self.send_header("Content-Length", str(length))
            self.end_headers()
            with open(p, "rb") as f:
                f.seek(start)
                rem = length
                while rem > 0:
                    chunk = f.read(min(262144, rem))
                    if not chunk:
                        break
                    self.wfile.write(chunk)
                    rem -= len(chunk)
            return

        self.send_response(200)
        self.send_header("Content-Type", mime)
        self.send_header("Content-Length", str(size))
        self.send_header("Accept-Ranges", "bytes")
        if download_name:
            self.send_header("Content-Disposition", f'attachment; filename="{download_name}"')
        self.end_headers()
        with open(p, "rb") as f:
            while True:
                chunk = f.read(262144)
                if not chunk:
                    break
                self.wfile.write(chunk)

    def do_GET(self):
        parsed = urllib.parse.urlparse(self.path)
        route = parsed.path
        if route == "/":
            return self._send_file(BASE_DIR / "ui.html", "text/html; charset=utf-8")
        if route == "/api/info":
            meta = inspect_video(ENGINE.video_path) if ENGINE.video_path else None
            return self._json({
                "has_video": bool(meta),
                "filename": ENGINE.filename,
                "duration": meta["duration"] if meta else 0,
                "width": meta["width"] if meta else 0,
                "height": meta["height"] if meta else 0,
                "court_b64": ENGINE.payload["heatmap_b64"],
            })
        if route == "/api/raw_video" and ENGINE.video_path:
            return self._send_file(ENGINE.video_path, "video/mp4")
        if route == "/api/download/heatmap":
            return self._send_file(BASE_DIR / "heatmap.png", "image/png", "heatmap.png")
        if route == "/api/download/demo":
            return self._send_file(BASE_DIR / "demo.mp4", "video/mp4", "demo.mp4")
        if route == "/api/trim" and ENGINE.video_path:
            qs = urllib.parse.parse_qs(parsed.query)
            s_sec = float(qs.get("start", [0])[0])
            e_sec = float(qs.get("end", [60])[0])
            out_trim = Path(tempfile.gettempdir()) / "badminton_trimmed_video.mp4"
            cap = cv2.VideoCapture(str(ENGINE.video_path))
            fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
            w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            sf, ef = max(0, int(s_sec * fps)), int(e_sec * fps)
            wr = cv2.VideoWriter(str(out_trim), cv2.VideoWriter_fourcc(*"avc1"), fps, (w, h))
            if not wr.isOpened():
                wr = cv2.VideoWriter(str(out_trim), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
            cap.set(cv2.CAP_PROP_POS_FRAMES, sf)
            cur = sf
            while cur < ef:
                ok, fr = cap.read()
                if not ok:
                    break
                wr.write(fr)
                cur += 1
            cap.release()
            wr.release()
            return self._send_file(out_trim, "video/mp4", f"cut_{int(s_sec)}s_{int(e_sec)}s.mp4")
        if route == "/api/events":
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Cache-Control", "no-cache")
            self.send_header("Connection", "keep-alive")
            self.end_headers()
            last_seq = -1
            try:
                while True:
                    with ENGINE.cond:
                        if ENGINE.seq == last_seq:
                            ENGINE.cond.wait(timeout=10.0)
                        last_seq = ENGINE.seq
                        msg = json.dumps(ENGINE.payload)
                    self.wfile.write(f"data: {msg}\n\n".encode("utf-8"))
                    self.wfile.flush()
            except (BrokenPipeError, ConnectionResetError):
                return
        self.send_error(404)

    def do_POST(self):
        if self.path == "/api/upload":
            ENGINE.stop()
            length = int(self.headers.get("Content-Length", 0))
            raw_name = urllib.parse.unquote(self.headers.get("X-Filename", "uploaded.mp4"))
            ext = Path(raw_name).suffix or ".mp4"
            dst = Path(tempfile.gettempdir()) / f"badminton_uploaded{ext}"
            with open(dst, "wb") as f:
                rem = length
                while rem > 0:
                    chunk = self.rfile.read(min(1048576, rem))
                    if not chunk:
                        break
                    f.write(chunk)
                    rem -= len(chunk)
            meta = inspect_video(dst)
            if not meta or meta["frames"] <= 0:
                return self._json({"ok": False, "error": "Video không hợp lệ"}, 400)
            ENGINE.video_path = dst
            ENGINE.filename = Path(raw_name).name
            ENGINE.notify(state="idle", progress=0.0, current_sec=0.0, end_sec=meta["duration"], valid_frames=0, foot_samples=0, video_b64="")
            return self._json({"ok": True, "filename": ENGINE.filename, **meta})

        length = int(self.headers.get("Content-Length", 0))
        body = json.loads(self.rfile.read(length).decode("utf-8")) if length > 0 else {}
        if self.path == "/api/start":
            ENGINE.start(float(body.get("start_sec", 0)), float(body.get("end_sec", 600)), body.get("side", "near"), float(body.get("sample_fps", 0)), body.get("show_overlay", True))
            return self._json({"ok": True})
        if self.path == "/api/overlay":
            ENGINE.show_overlay = bool(body.get("show_overlay", True))
            return self._json({"ok": True})
        if self.path == "/api/pause":
            ENGINE.paused = not ENGINE.paused
            ENGINE.notify(state="paused" if ENGINE.paused else "running")
            return self._json({"ok": True, "paused": ENGINE.paused})
        if self.path == "/api/stop":
            ENGINE.stop()
            ENGINE.notify(state="idle", video_b64="")
            return self._json({"ok": True})
        self.send_error(404)


def find_free_port(preferred=8765):
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        if s.connect_ex(("127.0.0.1", preferred)) != 0:
            return preferred
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def main():
    global ENGINE
    ap = argparse.ArgumentParser(description="Ứng dụng kéo-thả, cắt video & tạo Heatmap cầu lông thời gian thực.")
    ap.add_argument("video", nargs="?", default=None, help="Đường dẫn video mặc định (tùy chọn)")
    ap.add_argument("--model", default=str(BASE_DIR / "footnet.pth"), help="Trọng số FootNet tự train")
    ap.add_argument("--port", type=int, default=8765, help="Cổng giao diện Web cục bộ")
    ap.add_argument("--no-browser", action="store_true", help="Không tự mở trình duyệt khi khởi động")
    ap.add_argument("--cli", action="store_true", help="Chạy chế độ dòng lệnh không giao diện")
    ap.add_argument("--start", type=float, default=0.0, help="[CLI] Giây bắt đầu cắt")
    ap.add_argument("--minutes", type=float, default=10.0, help="[CLI] Số phút phân tích")
    ap.add_argument("--side", choices=("near", "far"), default="near", help="Nửa sân người chơi")
    ap.add_argument("--sample-fps", type=float, default=10.0)
    args = ap.parse_args()

    ENGINE = HeatmapEngine(args.model)
    if args.video and Path(args.video).is_file():
        ENGINE.video_path = Path(args.video)
        ENGINE.filename = Path(args.video).name

    if args.cli:
        ENGINE._run(args.start, args.start + args.minutes * 60.0, args.side, args.sample_fps)
        print(f"[Done] Đã lưu Heatmap tại {BASE_DIR / 'heatmap.png'} và Demo tại {BASE_DIR / 'demo.mp4'}")
        return

    port = find_free_port(args.port)
    url = f"http://127.0.0.1:{port}"
    server = ThreadingHTTPServer(("127.0.0.1", port), AppHandler)
    print(f"[UI] Giao diện Kéo-Thả & Cắt Video đang chạy tại: {url}")
    print("[UI] Nhấn Ctrl+C trong Terminal để tắt ứng dụng.")
    if not args.no_browser:
        threading.Timer(0.4, lambda: webbrowser.open(url)).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        ENGINE.stop()
        server.server_close()


if __name__ == "__main__":
    main()
