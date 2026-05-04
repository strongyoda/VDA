import cv2
import numpy as np
import os
import csv
from datetime import datetime
from tkinter import Tk, filedialog, simpledialog, messagebox, Toplevel, Button, Label, Frame
from scipy.ndimage import map_coordinates, gaussian_filter1d
from PIL import ImageGrab, Image
from ultralytics import YOLO

# ==========================================
# 0. AI 모델 설정
# ==========================================
MODEL_PATH = r"C:\Users\v9704\Desktop\job\rat\auto\Diamete\VDA v1.5.5\runs\pose\vda_training\split_side_run6\weights\best.pt"
print(f"🔄 AI 모델 로딩 중... ({os.path.basename(MODEL_PATH)})")
try:
    ai_model = YOLO(MODEL_PATH)
    print("✅ AI 모델 로딩 성공!")
except Exception as e:
    print(f"❌ AI 모델 로딩 실패: {e}")
    ai_model = None

# ==========================================
# 1. 핵심 측정 엔진 (기존 코드 100% 유지)
# ==========================================
def analyze_profile(img, p1, p2, return_profile=False):
    dist_px = np.linalg.norm(p1 - p2)
    if dist_px < 3: return (None, "ERROR", None) if return_profile else (None, "ERROR")
    
    num_samples = int(dist_px * 5)
    xs = np.linspace(p1[0], p2[0], num_samples)
    ys = np.linspace(p1[1], p2[1], num_samples)
    
    h, w = img.shape
    xs = np.clip(xs, 0, w-1)
    ys = np.clip(ys, 0, h-1)

    profile = map_coordinates(img, [ys, xs], order=3)
    profile = cv2.GaussianBlur(profile.reshape(-1, 1), (1, 5), 0).flatten()
    
    center_idx_approx = len(profile) // 2
    search_radius = int(len(profile) * 0.25)
    start_search = max(0, center_idx_approx - search_radius)
    end_search = min(len(profile), center_idx_approx + search_radius)
    
    local_peak_idx = np.argmax(profile[start_search:end_search])
    peak_idx = start_search + local_peak_idx
    p_max = profile[peak_idx]

    left_foot_idx = 0
    for i in range(peak_idx, 0, -1):
        if i > 0 and profile[i-1] > profile[i] + 0.5: 
            left_foot_idx = i
            break
        left_foot_idx = i

    right_foot_idx = len(profile) - 1
    for i in range(peak_idx, len(profile) - 1):
        if i < len(profile)-1 and profile[i+1] > profile[i] + 0.5:
            right_foot_idx = i
            break
        right_foot_idx = i

    baseline_L = profile[left_foot_idx]
    baseline_R = profile[right_foot_idx]
    
    range_L = p_max - baseline_L
    range_R = p_max - baseline_R
    if min(range_L, range_R) < 5: 
        return (None, "NO_SIGNAL", None) if return_profile else (None, "NO_SIGNAL")

    target_y_L = baseline_L + (range_L * 0.5)
    target_y_R = baseline_R + (range_R * 0.5)
    
    left_idx = float(left_foot_idx)
    for i in range(peak_idx, left_foot_idx, -1):
        if profile[i] < target_y_L:
            y1, y2 = profile[i], profile[i+1]
            if y2 != y1:
                fraction = (target_y_L - y1) / (y2 - y1)
                left_idx = i + fraction
            else: left_idx = float(i)
            break
            
    right_idx = float(right_foot_idx)
    for i in range(peak_idx, right_foot_idx):
        if profile[i] < target_y_R:
            y1, y2 = profile[i], profile[i-1]
            if y2 != y1:
                fraction = (target_y_R - y1) / (y2 - y1)
                right_idx = i - fraction
            else: right_idx = float(i)
            break
            
    width_samples = right_idx - left_idx
    if width_samples < 1.0: return (None, "FAIL", None) if return_profile else (None, "FAIL")
        
    d_px = (width_samples / (num_samples - 1)) * dist_px
    status = "OK"
    
    avg_baseline = (baseline_L + baseline_R) / 2
    
    if return_profile:
        intersects = [left_idx, right_idx]
        return d_px, status, (profile, avg_baseline, p_max, intersects)
    
    return d_px, status

def get_multislice_average(img, p1, p2, pixel_size):
    p1, p2 = np.array(p1, float), np.array(p2, float)
    vec = p2 - p1
    centerline_len_px = np.linalg.norm(vec)
    if centerline_len_px == 0: return None, "FAIL", None, []

    unit_vec = vec / centerline_len_px
    perp_vec = np.array([-unit_vec[1], unit_vec[0]])
    
    initial_scan_mm = 1.0
    initial_radius_px = (initial_scan_mm / pixel_size) / 2
    
    mid_point = p1 + (vec * 0.5)
    test_p1 = mid_point + (perp_vec * initial_radius_px)
    test_p2 = mid_point - (perp_vec * initial_radius_px)
    
    pre_d, pre_status = analyze_profile(img, test_p1, test_p2)
    
    if pre_d is not None and pre_status == "OK":
        scan_width_px = pre_d * 1.8
        min_width_px = (0.6 / pixel_size)
        if scan_width_px < min_width_px:
            scan_width_px = min_width_px
        max_limit_px = (3.0 / pixel_size)
        if scan_width_px > max_limit_px:
            scan_width_px = max_limit_px
    else:
        scan_width_px = (initial_radius_px * 2) * 0.8

    interval_mm = 0.1
    interval_px = interval_mm / pixel_size
    
    num_steps = int(centerline_len_px / interval_px)
    if num_steps < 1: num_steps = 1
    
    valid_diameters = []
    statuses = []
    cross_lines_to_draw = [] 
    
    total_cover_px = (num_steps - 1) * interval_px
    start_offset = (centerline_len_px - total_cover_px) / 2
    
    best_profile_data = None
    min_dist_to_center = float('inf')
    
    for i in range(num_steps):
        dist_from_p1 = start_offset + (i * interval_px)
        center_pt = p1 + (unit_vec * dist_from_p1)
        
        cp_start = center_pt + (perp_vec * (scan_width_px / 2))
        cp_end = center_pt - (perp_vec * (scan_width_px / 2))
        
        d_px, status, data = analyze_profile(img, cp_start, cp_end, return_profile=True)
        
        cross_lines_to_draw.append({'p1': cp_start, 'p2': cp_end, 'status': status})
        
        if d_px is not None and status == "OK":
            d_mm = d_px * pixel_size
            valid_diameters.append(d_mm)
            statuses.append("OK")
            
            dist_to_mid = abs((centerline_len_px / 2) - dist_from_p1)
            if dist_to_mid < min_dist_to_center:
                min_dist_to_center = dist_to_mid
                best_profile_data = data
        else:
            statuses.append("FAIL")

    if not valid_diameters:
        return None, "FAIL", None, cross_lines_to_draw
    
    avg_diameter = np.mean(valid_diameters)
    return avg_diameter, "OK", best_profile_data, cross_lines_to_draw

# ==========================================
# 3. AI 및 유틸리티 함수
# ==========================================
def calculate_symmetry_score(profile_data):
    if profile_data is None: return 0
    profile, _, p_max, intersects = profile_data
    
    peak_region = np.where(profile >= p_max * 0.99)[0]
    if len(peak_region) > 0: true_peak_idx = np.mean(peak_region)
    else: true_peak_idx = np.argmax(profile)
        
    l_dist = abs(true_peak_idx - intersects[0])
    r_dist = abs(true_peak_idx - intersects[-1])
    max_dist = max(l_dist, r_dist)
    if max_dist == 0: max_dist = 0.001
        
    return (min(l_dist, r_dist) / max_dist) * 100

def point_line_distance(pt, line_start, line_end):
    p = np.array(pt)
    a = np.array(line_start)
    b = np.array(line_end)
    line_vec = b - a
    p_vec = p - a
    line_len = np.linalg.norm(line_vec)
    if line_len == 0: return np.linalg.norm(p - a)
    line_unit = line_vec / line_len
    t = np.dot(line_unit, p_vec / line_len)
    if t < 0.0: t = 0.0
    elif t > 1.0: t = 1.0
    nearest = line_vec * t
    return np.linalg.norm(p_vec - nearest)

def run_ai_detection(img_bgr, pixel_size):
    if ai_model is None: return []
    print("🤖 AI 분석 시작...")
    results = ai_model.predict(img_bgr, conf=0.25, verbose=False)
    result = results[0]
    new_measurements = []
    best_candidates = {} 

    if len(result.boxes) == 0:
        print("   -> AI 감지 실패")
        return []

    for i, box in enumerate(result.boxes):
        cls_id = int(box.cls[0])
        cls_name = result.names[cls_id]
        conf = float(box.conf[0])
        if result.keypoints is None: continue
        kpts = result.keypoints.xy[i].cpu().numpy()
        if len(kpts) < 2: continue
        
        if cls_name not in best_candidates:
            best_candidates[cls_name] = {'conf': conf, 'kpts': kpts}
        else:
            if conf > best_candidates[cls_name]['conf']:
                best_candidates[cls_name] = {'conf': conf, 'kpts': kpts}
    
    img_gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    
    for cls_name, data in best_candidates.items():
        kpts = data['kpts']
        c_p1 = np.array([kpts[0][0], kpts[0][1]])
        c_p2 = np.array([kpts[1][0], kpts[1][1]])
        
        if np.linalg.norm(c_p1 - c_p2) < 5: continue
        
        if '-' in cls_name:
            parts = cls_name.split('-')
            side, v_type = parts[0], parts[1]
            if side == 'None': side = 'None'
        else:
            side, v_type = 'Unknown', cls_name

        d_mm, status, profile_data, cross_lines = get_multislice_average(img_gray, c_p1, c_p2, pixel_size)
        
        if status == "OK" and d_mm is not None:
            score = calculate_symmetry_score(profile_data)
            if score > 60:
                new_measurements.append({
                    'p1': c_p1, 'p2': c_p2, 
                    'd': d_mm, 'status': "OK", 
                    'type': v_type, 'side': side,
                    'cross_lines': cross_lines,
                    'manual': False
                })
                print(f"   -> {cls_name}: {d_mm:.3f}mm (Quality: {score:.1f}%) - Added")
            else:
                print(f"   -> {cls_name}: {d_mm:.3f}mm (Quality: {score:.1f}%) - Skipped (Low Quality)")
            
    return new_measurements

# ==========================================
# 4. UI 및 메인 로직 (줌/팬 기능 추가)
# ==========================================
def show_intensity_graph(data):
    if data is None: return
    profile, baseline, p_max, intersects = data 
    w, h = 400, 220 
    graph = np.zeros((h, w, 3), dtype=np.uint8)
    display_min = np.min(profile); display_max = np.max(profile)
    points = []
    for i, val in enumerate(profile):
        px = int(i / (len(profile)-1) * (w-40)) + 20
        py = h - int((val - display_min) / (display_max - display_min + 1e-5) * (h-70)) - 50
        points.append((px, py))
    for i in range(len(points)-1): cv2.line(graph, points[i], points[i+1], (0, 255, 0), 1)
    target_val = baseline + (p_max - baseline) * 0.5
    mid_y = h - int((target_val - display_min) / (display_max - display_min + 1e-5) * (h-70)) - 50
    cv2.line(graph, (20, mid_y), (w-20, mid_y), (0, 0, 255), 1)
    for idx in intersects:
        ix = int(idx / (len(profile)-1) * (w-40)) + 20
        cv2.circle(graph, (ix, mid_y), 5, (255, 255, 0), -1)
    peak_region = np.where(profile >= p_max * 0.99)[0]
    if len(peak_region) > 0: true_peak_idx = np.mean(peak_region)
    else: true_peak_idx = np.argmax(profile)
    l_dist = abs(true_peak_idx - intersects[0])
    r_dist = abs(true_peak_idx - intersects[-1])
    max_dist = max(l_dist, r_dist)
    if max_dist == 0: max_dist = 0.001
    symmetry_score = (min(l_dist, r_dist) / max_dist) * 100
    
    quality_text = f"Symmetry: {symmetry_score:.1f}%"
    if symmetry_score > 85: status_text = "Quality: EXCELLENT"; color = (0, 255, 0)
    elif symmetry_score > 60: status_text = "Quality: GOOD"; color = (0, 255, 255)
    else: status_text = "Quality: CHECK ANGLE"; color = (0, 0, 255)
    center_px = int(true_peak_idx / (len(profile)-1) * (w-40)) + 20
    center_py = h - int((p_max - display_min) / (display_max - display_min + 1e-5) * (h-70)) - 50
    cv2.circle(graph, (center_px, center_py), 3, (255, 0, 255), -1) 
    cv2.putText(graph, quality_text, (20, h-30), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
    cv2.putText(graph, status_text, (20, h-10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)
    win_name = "VDA - Intensity Profile"
    cv2.imshow(win_name, graph)
    cv2.setWindowProperty(win_name, cv2.WND_PROP_TOPMOST, 1)

class VDASelector:
    def __init__(self, parent): self.parent = parent; self.v_type = None; self.v_side = None
    def get_labels(self, win_name):
        self.popup = Toplevel(self.parent); self.popup.title("VDA Labeling")
        pop_w, pop_h = 300, 340
        try:
            rect = cv2.getWindowImageRect(win_name)
            mx, my, mw, mh = rect
            self.popup.geometry(f"{pop_w}x{pop_h}+{mx+(mw//2)-(pop_w//2)}+{my+(mh//2)-(pop_h//2)}")
        except: self.popup.geometry(f"{pop_w}x{pop_h}")
        self.popup.attributes("-topmost", True); self.popup.grab_set() 
        Label(self.popup, text="Vessel Type 선택", font=("Arial", 10, "bold")).pack(pady=10)
        type_frame = Frame(self.popup); type_frame.pack()
        types = [["ACA", "MCA", "ICA"], ["PCA", "SCA", "BA"]]
        for row in types:
            f = Frame(type_frame); f.pack()
            for t in row: Button(f, text=t, width=8, command=lambda x=t: self.on_type_click(x)).pack(side="left", padx=2, pady=2)
        self.side_label = Label(self.popup, text="", font=("Arial", 10)); self.side_label.pack(pady=5)
        self.side_frame = Frame(self.popup); self.side_frame.pack()
        Label(self.popup, text="--------------------------").pack(pady=5)
        Button(self.popup, text="다시 그리기 (Redo)", font=("Arial", 9, "bold"), bg="#FFCCCC", fg="black", width=20, height=2, command=self.on_redo_click).pack(pady=10)
        self.parent.wait_window(self.popup)
        return self.v_type, self.v_side
    def on_type_click(self, t):
        self.v_type = t
        if t == "BA": self.v_side = "None"; self.popup.destroy()
        else:
            self.side_label.config(text=f"Selected: {t}\nSide 선택", font=("Arial", 10, "bold"))
            for widget in self.side_frame.winfo_children(): widget.destroy()
            for s in ["R", "L", "None"]: Button(self.side_frame, text=s, width=8, command=lambda x=s: self.on_side_click(x)).pack(side="left", padx=2)
    def on_side_click(self, s): self.v_side = s; self.popup.destroy()
    def on_redo_click(self): self.v_type = None; self.v_side = None; self.popup.destroy()

def get_initial_image():
    selection = {"img": None, "name": None}
    def from_file():
        path = filedialog.askopenfilename(title="VDA - 이미지 선택", filetypes=[("Images", "*.png *.jpg *.tif *.tiff")])
        if path: selection["img"] = cv2.imread(path); selection["name"] = os.path.basename(path); start_win.destroy()
    def from_clipboard():
        img_pasted = ImageGrab.grabclipboard()
        if isinstance(img_pasted, Image.Image):
            selection["img"] = cv2.cvtColor(np.array(img_pasted), cv2.COLOR_RGB2BGR)
            selection["name"] = f"Pasted_{datetime.now().strftime('%H%M%S')}.jpg"; start_win.destroy()
        else: messagebox.showwarning("VDA", "클립보드에 이미지 데이터가 없습니다!")
    start_win = Toplevel(); start_win.title("VDA Mode Select"); start_win.geometry("300x150"); start_win.attributes("-topmost", True)
    Label(start_win, text="분석할 이미지를 선택하세요", font=("Arial", 10, "bold")).pack(pady=15)
    btn_frame = Frame(start_win); btn_frame.pack()
    Button(btn_frame, text="File Open", width=12, height=3, command=from_file).pack(side="left", padx=10)
    Button(btn_frame, text="Clipboard Paste", width=12, height=3, command=from_clipboard).pack(side="left", padx=10)
    start_win.protocol("WM_DELETE_WINDOW", exit); root.wait_window(start_win)
    return selection["img"], selection["name"]

MAIN_WIN = "VDA - Vascular Diameter Analyzer"
root = Tk(); root.withdraw()
original_bgr, img_name = get_initial_image()
if original_bgr is None: exit()

# -----------------------------------------------
# [ZOOM/PAN Global Variables]
# -----------------------------------------------
screen_h = root.winfo_screenheight()
orig_h, orig_w = original_bgr.shape[:2]
initial_scale = 1.0
if orig_h > int(screen_h * 0.8): initial_scale = int(screen_h * 0.8) / orig_h

# View State
view_scale = initial_scale
view_offset_x = 0
view_offset_y = 0
dragging_pan = False
last_mouse_xy = (0, 0)

# Window Size (Fixed Canvas Size)
disp_w = int(orig_w * initial_scale)
disp_h = int(orig_h * initial_scale)

img_gray = cv2.cvtColor(original_bgr, cv2.COLOR_BGR2GRAY)
points, measurements = [], []
pixel_size, mode = 1.0, "scale"

def mouse_callback(event, x, y, flags, param):
    global points, mode, pixel_size, measurements
    global view_scale, view_offset_x, view_offset_y, dragging_pan, last_mouse_xy

    # --- [ZOOM] Mouse Wheel ---
    if event == cv2.EVENT_MOUSEWHEEL:
        # Wheel delta is in flags. Positive = Zoom In, Negative = Zoom Out
        zoom_factor = 1.1 if flags > 0 else 1/1.1
        
        # Zoom centered on mouse cursor logic:
        # (x - new_offset) / new_scale = (x - old_offset) / old_scale
        # new_offset = x - (x - old_offset) * (new_scale / old_scale)
        new_scale = view_scale * zoom_factor
        if new_scale < 0.1: new_scale = 0.1 # Min zoom limit
        if new_scale > 10.0: new_scale = 10.0 # Max zoom limit
        
        view_offset_x = x - (x - view_offset_x) * (new_scale / view_scale)
        view_offset_y = y - (y - view_offset_y) * (new_scale / view_scale)
        view_scale = new_scale
        return

    # --- [PAN] Middle Button Drag ---
    if event == cv2.EVENT_MBUTTONDOWN:
        dragging_pan = True
        last_mouse_xy = (x, y)
        return
    if event == cv2.EVENT_MOUSEMOVE and dragging_pan:
        dx = x - last_mouse_xy[0]
        dy = y - last_mouse_xy[1]
        view_offset_x += dx
        view_offset_y += dy
        last_mouse_xy = (x, y)
        return
    if event == cv2.EVENT_MBUTTONUP:
        dragging_pan = False
        return

    # --- Coordinate Conversion (Screen -> Image) ---
    real_x = int((x - view_offset_x) / view_scale)
    real_y = int((y - view_offset_y) / view_scale)

    # --- [Right Click] Delete ---
    if event == cv2.EVENT_RBUTTONDOWN:
        if not measurements: return
        min_dist = float('inf')
        del_idx = -1
        for i, m in enumerate(measurements):
            dist = point_line_distance((real_x, real_y), m['p1'], m['p2'])
            if dist < min_dist: min_dist = dist; del_idx = i
        if del_idx != -1 and min_dist < (15 / view_scale): # Zoom dependent tolerance
            removed = measurements.pop(del_idx)
            print(f"🗑️ 삭제됨: {removed['side']} {removed['type']}")
        return

    # --- [Left Click] Draw ---
    if event == cv2.EVENT_LBUTTONDOWN:
        points.append((real_x, real_y))
        
        if len(points) == 2:
            p1, p2 = np.array(points[0]), np.array(points[1])
            if mode == "scale":
                val = simpledialog.askfloat("VDA Scale", "기준 실제 길이(mm):")
                if val:
                    pixel_size = val / np.linalg.norm(p1 - p2)
                    mode = "measure"
                    messagebox.showinfo("모드 변경", "이제 혈관의 '중심선(길이 방향)'을 그려주세요.\n자동으로 0.7mm 간격으로 측정합니다.")
                    measurements.extend(run_ai_detection(original_bgr, pixel_size))

            elif mode == "measure":
                d, status, profile_data, cross_lines = get_multislice_average(img_gray, p1, p2, pixel_size)
                
                if d:
                    show_intensity_graph(profile_data)
                    selector = VDASelector(root)
                    v_type, v_side = selector.get_labels(MAIN_WIN)
                    if v_type and v_side:
                        measurements.append({
                            'p1': p1, 'p2': p2, 
                            'd': d, 'status': status, 
                            'type': v_type, 'side': v_side,
                            'cross_lines': cross_lines,
                            'manual': True
                        })
            points.clear()

cv2.namedWindow(MAIN_WIN)
cv2.resizeWindow(MAIN_WIN, disp_w, disp_h) # Set fixed window size
cv2.setMouseCallback(MAIN_WIN, mouse_callback)

while True:
    # 1. Draw on Full Resolution Canvas (Original Image Copy)
    full_res_canvas = original_bgr.copy()
    
    # Text/Line thickness scales with zoom to remain visible
    thickness = max(1, int(1 / view_scale))
    font_scale = max(0.4, 0.9 / view_scale)

    for m in measurements:
        color = (0, 255, 0) if m['status'] == "OK" else (0, 255, 255)
        cp1 = (int(m['p1'][0]), int(m['p1'][1]))
        cp2 = (int(m['p2'][0]), int(m['p2'][1]))
        cv2.line(full_res_canvas, cp1, cp2, (0, 255, 255), thickness)
        
        if 'cross_lines' in m:
            for cline in m['cross_lines']:
                l_color = (0, 255, 0) if cline['status'] == "OK" else (0, 0, 255)
                lp1 = (int(cline['p1'][0]), int(cline['p1'][1]))
                lp2 = (int(cline['p2'][0]), int(cline['p2'][1]))
                cv2.line(full_res_canvas, lp1, lp2, l_color, thickness)

        text_color = (0, 255, 0) if m.get('manual', True) else (0, 165, 255)
        label = f"{m['side']}-{m['type']}: {m['d']:.3f}mm"
        cv2.putText(full_res_canvas, label, (cp2[0]+5, cp2[1]), 1, font_scale, text_color, thickness)

    for p in points:
        cp = (int(p[0]), int(p[1]))
        cv2.circle(full_res_canvas, cp, int(3/view_scale)+1, (0, 0, 255), -1)

    # 2. Apply Zoom/Pan Transform (Affine Warp)
    # Transformation Matrix: [[scale, 0, offset_x], [0, scale, offset_y]]
    M = np.float32([[view_scale, 0, view_offset_x], [0, view_scale, view_offset_y]])
    
    # Warp to fixed display size
    display_view = cv2.warpAffine(full_res_canvas, M, (disp_w, disp_h), borderValue=(50, 50, 50))

    # UI Overlay (Always fixed size on screen)
    cv2.putText(display_view, f"MODE: {mode.upper()}", (15, 25), 1, 1.2, (0, 255, 255), 2)
    cv2.putText(display_view, f"Zoom: {view_scale:.2f}x", (15, 55), 1, 0.8, (200, 200, 200), 1)
    if mode == "measure":
        cv2.putText(display_view, "[Wheel] Zoom | [Wheel-Click] Pan", (15, 85), 1, 0.7, (200, 200, 200), 1)
        cv2.putText(display_view, "[R] Re-Run AI | [Right-Click] Delete", (15, 110), 1, 0.7, (200, 200, 200), 1)

    cv2.imshow(MAIN_WIN, display_view)
    
    key = cv2.waitKey(20) & 0xFF 
    if key == 27: break
    if key == ord('z') or key == ord('Z'): measurements.pop() if measurements else None
    if key == ord('c') or key == ord('C'): measurements.clear(); mode = "scale"
    
    if key == ord('r') or key == ord('R'):
        if mode == "measure":
            measurements.extend(run_ai_detection(original_bgr, pixel_size))

    # [코드 맨 아래쪽 저장 로직 변경]
    if key == ord('s') or key == ord('S'):
        if not measurements: continue
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        
        # 1. 원래 있던 자동 저장 기능 (기존 방식 100% 유지)
        saved_filename = f"orig_{ts}.jpg" 
        os.makedirs('results/originals', exist_ok=True)
        orig_save_path = f"results/originals/{saved_filename}"
        cv2.imwrite(orig_save_path, original_bgr)
        result_save_path = f"results/result_{ts}.jpg"
        cv2.imwrite(result_save_path, full_res_canvas) # Save Full Res result
        
        with open(f"results/data_{ts}.csv", 'w', newline='') as f:
            writer = csv.writer(f)
            writer.writerow(["Image", "Type", "Side", "Diameter", "Status", "P1_x", "P1_y", "P2_x", "P2_y", "PixelSize"])
            for m in measurements:
                writer.writerow([saved_filename, m['type'], m['side'], f"{m['d']:.6f}", m['status'], m['p1'][0], m['p1'][1], m['p2'][0], m['p2'][1], pixel_size])
        print(f"VDA >> {ts} 기본 폴더 자동 저장 완료")

        # 2. 정렬된 측정 결과만 따로 빼서 저장 (팝업창 호출)
        TYPE_ORDER = {"ACA": 1, "MCA": 2, "ICA": 3, "PCA": 4, "SCA": 5, "BA": 6}
        SIDE_ORDER = {"R": 1, "L": 2, "None": 3}
        
        # 화면에 그려지는 순서가 꼬이지 않도록 원본은 놔두고 복사해서 정렬
        sorted_measurements = sorted(measurements, key=lambda m: (TYPE_ORDER.get(m['type'], 99), SIDE_ORDER.get(m['side'], 99)))

        save_path = filedialog.asksaveasfilename(
            parent=root,
            title="정렬된 측정 결과 따로 저장 (CSV)",
            defaultextension=".csv",
            filetypes=[("CSV Files", "*.csv"), ("All Files", "*.*")],
            initialfile=f"VDA_Result_{ts}.csv"
        )
        
        # 사용자가 경로를 지정하고 저장을 눌렀을 때만 실행
        if save_path:
            with open(save_path, 'w', newline='', encoding='utf-8-sig') as f:
                writer = csv.writer(f)
                writer.writerow(["Image", "Type", "Side", "Diameter(mm)", "Status", "P1_x", "P1_y", "P2_x", "P2_y", "PixelSize"])
                for m in sorted_measurements:
                    writer.writerow([saved_filename, m['type'], m['side'], f"{m['d']:.6f}", m['status'], m['p1'][0], m['p1'][1], m['p2'][0], m['p2'][1], pixel_size])
            print(f"VDA >> 정렬된 CSV 별도 저장 완료: {save_path}")
            messagebox.showinfo("저장 완료", f"정렬된 측정 결과가 따로 저장되었습니다.\n{save_path}")

cv2.destroyAllWindows()