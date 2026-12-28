import cv2
import numpy as np

# Kích thước chuẩn sân cầu lông BWF (đơn vị: mét)
COURT_W, COURT_L, HALF_L = 6.10, 13.40, 6.70
SCALE = 80          # Tỉ lệ sân pixel: 1 mét = 80 pixel
MARGIN_M = 0.45     # Lề quanh sân (mét) để hiển thị rõ vạch biên và bước chân sát biên
DST_CORNERS = np.array([[0, 0], [COURT_W, 0], [COURT_W, COURT_L], [0, COURT_L]], dtype=np.float32)
DST_NEAR_HALF = np.array([[0, HALF_L], [COURT_W, HALF_L], [COURT_W, COURT_L], [0, COURT_L]], dtype=np.float32)


def _build_wireframe():
    """Tạo tập điểm chuẩn của các vạch kẻ sân BWF (cả toàn sân và nửa sân được quay)."""
    edges = [
        np.column_stack([np.linspace(0, COURT_W, 24), np.zeros(24)]),           # Biên cuối sân xa
        np.column_stack([np.linspace(0, COURT_W, 24), np.full(24, COURT_L)]),   # Biên cuối sân gần
        np.column_stack([np.zeros(32), np.linspace(0, COURT_L, 32)]),           # Biên dọc trái
        np.column_stack([np.full(32, COURT_W), np.linspace(0, COURT_L, 32)]),   # Biên dọc phải
    ]
    inner = []
    for y in (0.76, 4.72, 8.68, 12.64):
        for x in np.linspace(0.1, COURT_W - 0.1, 22):
            inner.append([x, y])
    for x in (0.46, 5.64):
        for y in np.linspace(0.2, COURT_L - 0.2, 30):
            inner.append([x, y])
    for y in np.concatenate([np.linspace(0.2, 4.72, 14), np.linspace(8.68, COURT_L - 0.2, 14)]):
        inner.append([3.05, y])

    # Khung dây dự phòng khi camera chỉ quay đúng 1 nửa sân (sân mình: y từ 6.7m đến 13.4m)
    half_edges = [
        np.column_stack([np.linspace(0, COURT_W, 24), np.full(24, HALF_L + 1.98)]),  # Vạch giao cầu ngắn
        np.column_stack([np.linspace(0, COURT_W, 24), np.full(24, COURT_L)]),        # Biên cuối sân gần
        np.column_stack([np.zeros(20), np.linspace(HALF_L, COURT_L, 20)]),           # Biên dọc trái nửa sân
        np.column_stack([np.full(20, COURT_W), np.linspace(HALF_L, COURT_L, 20)]),   # Biên dọc phải nửa sân
    ]
    half_inner = []
    for x in np.linspace(0.1, COURT_W - 0.1, 22):
        half_inner.append([x, COURT_L - 0.76])
    for x in (0.46, 5.64):
        for y in np.linspace(HALF_L + 0.2, COURT_L - 0.2, 18):
            half_inner.append([x, y])
    for y in np.linspace(HALF_L + 1.98, COURT_L - 0.2, 14):
        half_inner.append([3.05, y])

    edges = [e.astype(np.float32).reshape(-1, 1, 2) for e in edges]
    half_edges = [e.astype(np.float32).reshape(-1, 1, 2) for e in half_edges]
    return edges, np.array(inner, dtype=np.float32).reshape(-1, 1, 2), half_edges, np.array(half_inner, dtype=np.float32).reshape(-1, 1, 2)


OUTER_EDGES, INNER_PTS, HALF_EDGES, HALF_INNER_PTS = _build_wireframe()


def _seg_to_line(x1, y1, x2, y2):
    a, b = float(y1 - y2), float(x2 - x1)
    n = np.hypot(a, b)
    if n < 1e-6:
        return None
    a, b = a / n, b / n
    c = -(a * x1 + b * y1)
    if (abs(a) >= abs(b) and a < 0) or (abs(b) > abs(a) and b < 0):
        a, b, c = -a, -b, -c
    return (a, b, c)


def _cluster_lines(cands, dist_tol, ref_pt, theta_tol=0.06):
    cands.sort(key=lambda item: -item[0])
    rx, ry = ref_pt
    clusters = []
    for weight, (a, b, c) in cands:
        d_ref = a * rx + b * ry + c
        for cl in clusters:
            ca, cb, cc = cl[1]
            if (a * ca + b * cb) > np.cos(theta_tol) and abs(d_ref - (ca * rx + cb * ry + cc)) < dist_tol:
                tw = cl[0] + weight
                na, nb = (ca * cl[0] + a * weight) / tw, (cb * cl[0] + b * weight) / tw
                nn = np.hypot(na, nb)
                cl[0], cl[1] = tw, (na / nn, nb / nn, (cc * cl[0] + c * weight) / (tw * nn))
                break
        else:
            clusters.append([weight, (a, b, c)])
    return [cl[1] for cl in sorted(clusters, key=lambda item: -item[0])]


def _intersect(l1, l2):
    d = l1[0] * l2[1] - l2[0] * l1[1]
    if abs(d) < 1e-7:
        return None
    return np.array([(l1[1] * l2[2] - l2[1] * l1[2]) / d, (l1[2] * l2[0] - l2[2] * l1[0]) / d], dtype=np.float32)


def detect_court_corners(frame):
    """Tự động tìm 4 góc sân [xa-trái, xa-phải, gần-phải, gần-trái] bằng OpenCV Top-Hat + Hough + Homography."""
    h, w = frame.shape[:2]
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    k = max(7, (min(h, w) // 32) | 1)
    tophat = cv2.morphologyEx(gray, cv2.MORPH_TOPHAT, cv2.getStructuringElement(cv2.MORPH_RECT, (k, k)))
    tophat[: int(h * 0.25), :] = 0
    thr = max(16, int(np.percentile(tophat[int(h * 0.25) :], 93)))
    _, bw = cv2.threshold(tophat, thr, 255, cv2.THRESH_BINARY)

    rad = max(2, min(h, w) // 160)
    dilated = cv2.dilate(bw, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * rad + 1, 2 * rad + 1)))
    score_map = cv2.GaussianBlur(dilated, (5, 5), 1.2).astype(np.float32) / 255.0

    segs = cv2.HoughLinesP(bw, 1, np.pi / 180, max(22, w // 22), minLineLength=max(28, w // 14), maxLineGap=max(10, w // 35))
    if segs is None:
        return None

    horiz, left_d, right_d = [], [], []
    for x1, y1, x2, y2 in segs.reshape(-1, 4):
        length = float(np.hypot(x2 - x1, y2 - y1))
        dx, dy = (float(x2 - x1), float(y2 - y1)) if y2 >= y1 else (float(x1 - x2), float(y1 - y2))
        line = _seg_to_line(x1, y1, x2, y2)
        if line is None:
            continue
        if abs(dy) / (abs(dx) + 1e-5) < 0.10:
            if 0.30 * h <= 0.5 * (y1 + y2) <= 0.99 * h:
                horiz.append((length, line))
        else:
            slope, xm = dx / (dy + 1e-5), 0.5 * (x1 + x2)
            if -1.3 <= slope <= -0.18 and xm < 0.55 * w:
                left_d.append((length, line))
            elif 0.18 <= slope <= 1.3 and xm > 0.45 * w:
                right_d.append((length, line))

    ref = (0.5 * w, 0.65 * h)
    hc = _cluster_lines(horiz, max(3.5, h * 0.012), ref)
    top_lines = [l for l in hc if 0.32 * h <= -(l[0] * 0.5 * w + l[2]) / l[1] <= 0.62 * h][:8]
    bot_lines = [l for l in hc if 0.70 * h <= -(l[0] * 0.5 * w + l[2]) / l[1] <= 0.99 * h][:8]
    l_lines = _cluster_lines(left_d, max(4.0, w * 0.012), ref)[:8]
    r_lines = _cluster_lines(right_d, max(4.0, w * 0.012), ref)[:8]

    def sample_score(pts, H_inv):
        p = cv2.perspectiveTransform(pts, H_inv).reshape(-1, 2)
        ok = (p[:, 0] >= 0) & (p[:, 0] < w) & (p[:, 1] >= 0) & (p[:, 1] < h)
        if ok.mean() < 0.85:
            return 0.0
        return float(score_map[p[ok, 1].astype(int), p[ok, 0].astype(int)].mean())

    best_sc, best_corners = 0.0, None
    for tl in top_lines:
        for bl in bot_lines:
            for ll in l_lines:
                for rl in r_lines:
                    pts = [_intersect(tl, ll), _intersect(tl, rl), _intersect(bl, rl), _intersect(bl, ll)]
                    if any(p is None for p in pts):
                        continue
                    p0, p1, p2, p3 = pts
                    tw, bw_len = p1[0] - p0[0], p2[0] - p3[0]
                    ch = 0.5 * (p2[1] + p3[1] - p0[1] - p1[1])
                    if not (0.20 * w <= tw <= 0.65 * w and 0.42 * w <= bw_len <= 0.96 * w and ch >= 0.26 * h):
                        continue
                    if not (0.38 <= tw / bw_len <= 0.80):
                        continue
                    if abs(0.5 * (p0[0] + p1[0]) - 0.5 * w) > 0.14 * w or abs(0.5 * (p2[0] + p3[0]) - 0.5 * w) > 0.14 * w:
                        continue
                    corners = np.array(pts, dtype=np.float32)
                    H_inv = cv2.getPerspectiveTransform(DST_CORNERS, corners)
                    edge_scores = [sample_score(e, H_inv) for e in OUTER_EDGES]
                    if min(edge_scores) < 0.32:
                        continue
                    inner_sc = sample_score(INNER_PTS, H_inv)
                    sc = 0.45 * float(np.mean(edge_scores)) + 0.55 * inner_sc + 0.05 * (cv2.contourArea(corners) / (w * h))
                    if sc > best_sc:
                        best_sc, best_corners = sc, corners
    if best_sc >= 0.52:
        return best_corners

    # Dự phòng cho góc máy chỉ quay đúng 1 nửa sân (nửa sân người chơi, không thấy biên cuối sân đối phương)
    top_half_lines = [l for l in hc if 0.20 * h <= -(l[0] * 0.5 * w + l[2]) / l[1] <= 0.65 * h][:8]
    best_hsc, best_full_from_half = 0.0, None
    for tl in top_half_lines:
        for bl in bot_lines:
            for ll in l_lines:
                for rl in r_lines:
                    pts = [_intersect(tl, ll), _intersect(tl, rl), _intersect(bl, rl), _intersect(bl, ll)]
                    if any(p is None for p in pts):
                        continue
                    p0, p1, p2, p3 = pts
                    tw, bw_len = p1[0] - p0[0], p2[0] - p3[0]
                    ch = 0.5 * (p2[1] + p3[1] - p0[1] - p1[1])
                    if not (0.28 * w <= tw <= 0.80 * w and 0.45 * w <= bw_len <= 0.98 * w and ch >= 0.24 * h):
                        continue
                    if not (0.50 <= tw / bw_len <= 0.92):
                        continue
                    if abs(0.5 * (p0[0] + p1[0]) - 0.5 * w) > 0.14 * w or abs(0.5 * (p2[0] + p3[0]) - 0.5 * w) > 0.14 * w:
                        continue
                    h_corners = np.array(pts, dtype=np.float32)
                    H_inv = cv2.getPerspectiveTransform(DST_NEAR_HALF, h_corners)
                    es = [sample_score(e, H_inv) for e in HALF_EDGES]
                    if min(es) < 0.42:
                        continue
                    isc = sample_score(HALF_INNER_PTS, H_inv)
                    sc = 0.45 * float(np.mean(es)) + 0.55 * isc
                    if sc > best_hsc:
                        best_hsc = sc
                        best_full_from_half = cv2.perspectiveTransform(DST_CORNERS.reshape(-1, 1, 2), H_inv).reshape(4, 2).astype(np.float32)
    return best_full_from_half if best_hsc >= 0.62 else None


def court_canvas_size():
    w_px = int(round((COURT_W + 2 * MARGIN_M) * SCALE))
    h_px = int(round((HALF_L + 2 * MARGIN_M) * SCALE))
    return w_px, h_px


def meter_to_pixel(x_m, y_m):
    return int(round((x_m + MARGIN_M) * SCALE)), int(round((y_m + MARGIN_M) * SCALE))


def build_pixel_court(side="near", cell_px=10):
    """Tạo mặt sân 2D kiểu lưới ô Pixel cho đúng nửa sân người chơi (không dùng ảnh có sẵn)."""
    w_px, h_px = court_canvas_size()
    court = np.zeros((h_px, w_px, 3), dtype=np.uint8)
    yy, xx = np.indices((h_px, w_px))
    checker = ((xx // cell_px) + (yy // cell_px)) % 2
    court[checker == 0] = (58, 126, 66)
    court[checker == 1] = (52, 118, 60)
    return draw_court_lines(court, side)


def draw_court_lines(canvas, side="near"):
    """Vẽ vạch kẻ BWF của nửa sân người chơi theo đúng chiều nhìn của camera."""
    img = canvas.copy()
    white = (245, 245, 245)
    net_color = (180, 255, 255)

    cv2.rectangle(img, meter_to_pixel(0, 0), meter_to_pixel(COURT_W, HALF_L), white, 2)
    for x in (0.46, COURT_W - 0.46):
        cv2.line(img, meter_to_pixel(x, 0), meter_to_pixel(x, HALF_L), white, 2)

    if side == "near":
        # Sân mình (nửa sân gần camera): Cạnh trên (y=0) là LƯỚI, cạnh dưới (y=6.7m) là CUỐI SÂN MÌNH
        cv2.line(img, meter_to_pixel(0, 0), meter_to_pixel(COURT_W, 0), net_color, 3)
        cv2.line(img, meter_to_pixel(0, 1.98), meter_to_pixel(COURT_W, 1.98), white, 2)
        cv2.line(img, meter_to_pixel(0, HALF_L - 0.76), meter_to_pixel(COURT_W, HALF_L - 0.76), white, 2)
        cv2.line(img, meter_to_pixel(3.05, 1.98), meter_to_pixel(3.05, HALF_L), white, 2)
    else:
        # Nửa sân xa: Cạnh trên (y=0) là CUỐI SÂN XA, cạnh dưới (y=6.7m) là LƯỚI
        cv2.line(img, meter_to_pixel(0, 0.76), meter_to_pixel(COURT_W, 0.76), white, 2)
        cv2.line(img, meter_to_pixel(0, HALF_L - 1.98), meter_to_pixel(COURT_W, HALF_L - 1.98), white, 2)
        cv2.line(img, meter_to_pixel(3.05, 0), meter_to_pixel(3.05, HALF_L - 1.98), white, 2)
        cv2.line(img, meter_to_pixel(0, HALF_L), meter_to_pixel(COURT_W, HALF_L), net_color, 3)
    return img


def render_heatmap(acc, side="near", pixel_block=6):
    """Tích hợp dữ liệu mật độ lên nửa sân người chơi 2D Pixel thành bản đồ nhiệt."""
    court = build_pixel_court(side)
    if float(acc.max()) <= 0:
        return court

    sigma = SCALE * 0.24
    heat = cv2.GaussianBlur(acc, (0, 0), sigmaX=sigma, sigmaY=sigma)
    if pixel_block > 1:
        sh, sw = max(1, heat.shape[0] // pixel_block), max(1, heat.shape[1] // pixel_block)
        heat = cv2.resize(cv2.resize(heat, (sw, sh), interpolation=cv2.INTER_AREA), (heat.shape[1], heat.shape[0]), interpolation=cv2.INTER_NEAREST)

    pos = heat[heat > heat.max() * 0.01]
    scale = max(float(np.percentile(pos, 97)) if len(pos) else float(heat.max()), 1e-6)
    norm = np.power(np.clip(heat / scale, 0.0, 1.0), 0.65)
    color_map = cv2.applyColorMap(np.uint8(norm * 255), cv2.COLORMAP_JET)

    active = norm > 0.08
    blended = court.copy()
    alpha = np.clip(0.35 + 0.50 * norm[active], 0.35, 0.82)[:, None]
    blended[active] = np.uint8(court[active] * (1.0 - alpha) + color_map[active] * alpha)
    return draw_court_lines(blended, side)
