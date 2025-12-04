import cv2
import numpy as np
from dataclasses import dataclass
from typing import List, Tuple, Optional

# config
P = {
    #  body detection (blue box) 
    "GAUSS_KERNEL": (5, 5),
    "ERODE_KERNEL": (25, 25),   

    #  background / chip mask (for pink box + pin rays) 
    "BG_DELTA": 10,              # bg_thresh = bg_mean - BG_DELTA
    "CHIP_MASK_MEDIAN_K": 7,     # median blur kernel on chip mask
    "CHIP_CLOSE_KERNEL": (5, 5), # closing to fill gaps at pin tips
    "CHIP_DILATE_KERNEL": (3, 3),
    "CHIP_DILATE_ITERS": 1,

    #  ray sampling along each side 
    "RAY_STEP": 2,               # pixels between rays
    "MIN_RAY_LENGTH": 15,        # ignore super short blobs / noise (px)

    #  grouping and pin selection on each side 
    "GROUP_MAX_GAP_FACTOR": 2,   # max gap between rays in one pin = factor * RAY_STEP
    "GROUP_MIN_RAYS": 3,         # minimum # of rays to call something a pin
    "GROUP_TRIM_RATIO": 0.8,     # keep only rays >= 80% of group max length
    "GROUP_TRIM_MIN_RAYS": 2,    # require at least this many rays after trim

    # side-level heuristics
    "SIDE_MIN_REF_LEN": 25,      # if 90th percentile < this => probably no pins
    "SIDE_PEAK_RATIO": 0.8,      # keep rays with len >= SIDE_PEAK_RATIO * ref_side_len
    "SIDE_MIN_WIDTH_RATIO": 0.6, # drop groups with width < 0.6 * median_width
    "SIDE_MAX_WIDTH_RATIO": 1.4, # split groups with width > 1.4 * median_width

    # classification of defective pins (shorter / longer)
    "REF_PERCENTILE": 75,        # reference length within each side
    "TOL_RATIO": 0.06,           
    "MIN_TOL_PX": 2,             

    # outer IC box (pink) pad around non-background bounding rect
    "IC_MASK_PAD": 15,           # only affects pink box drawing

    "DEBUG": False,
}


@dataclass
class PinGroup:
    side: str        # 'top', 'bottom', 'left', 'right'
    length: float    # measured length in pixels
    min_pos: int     # min coordinate along side
    max_pos: int     # max coordinate along side
    defective: bool = False

#  BODY BOX (BLUE) + CHIP MASK / PINK BOX 

def compute_body_and_ic_rect(gray: np.ndarray):
    H, W = gray.shape

    # BODY RECT (blue)
    blur = cv2.GaussianBlur(gray, P["GAUSS_KERNEL"], 0)
    _, th = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    body_mask = 255 - th

    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, P["ERODE_KERNEL"])
    body_mask_eroded = cv2.erode(body_mask, kernel, iterations=1)

    contours, _ = cv2.findContours(body_mask_eroded, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None, None, None
    cnt_body = max(contours, key=cv2.contourArea)
    x, y, w, h = cv2.boundingRect(cnt_body)
    body_rect = (x, y, w, h)

    # CHIP MASK (not white background)
    margin = max(5, min(20, H // 8, W // 8))
    border_pixels = np.concatenate([
        gray[:margin, :].ravel(),
        gray[-margin:, :].ravel(),
        gray[:, :margin].ravel(),
        gray[:, -margin:].ravel(),
    ])
    bg_mean = float(np.mean(border_pixels))
    bg_thresh = max(0, min(255, int(round(bg_mean - P["BG_DELTA"]))))

    chip_mask = np.zeros_like(gray, np.uint8)
    chip_mask[gray < bg_thresh] = 255
    chip_mask = cv2.medianBlur(chip_mask, P["CHIP_MASK_MEDIAN_K"])

    close_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, P["CHIP_CLOSE_KERNEL"])
    chip_mask = cv2.morphologyEx(chip_mask, cv2.MORPH_CLOSE, close_kernel, iterations=1)

    dil_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, P["CHIP_DILATE_KERNEL"])
    chip_mask = cv2.dilate(chip_mask, dil_kernel, iterations=P["CHIP_DILATE_ITERS"])

    contours2, _ = cv2.findContours(chip_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if contours2:
        cnt_ic = max(contours2, key=cv2.contourArea)
        ix, iy, iw, ih = cv2.boundingRect(cnt_ic)
    else:
        ix, iy, iw, ih = W // 4, H // 4, W // 2, H // 2

    pad = P["IC_MASK_PAD"]
    x1 = max(0, ix - pad)
    y1 = max(0, iy - pad)
    x2 = min(W - 1, ix + iw + pad)
    y2 = min(H - 1, iy + ih + pad)
    ic_rect = (x1, y1, x2, y2)

    return body_rect, ic_rect, chip_mask



# - DETERMINE WHICH SIDES SHOULD HAVE PINS 

def expected_pin_sides(body_rect: Tuple[int, int, int, int]) -> List[str]:
    _, _, w, h = body_rect
    if h == 0:
        return ["top", "bottom", "left", "right"]

    aspect = w / float(h)
    square_low, square_high = 0.8, 1.25

    if square_low <= aspect <= square_high:
        sides = ["top", "bottom", "left", "right"]
    elif aspect > square_high:
        sides = ["top", "bottom"]
    else:
        sides = ["left", "right"]
    return sides


#  ray scan from image edges

def scan_side_lengths_mask(mask, body_rect, side):
    H, W = mask.shape
    x, y, w, h = body_rect
    step = P["RAY_STEP"]
    min_len = P["MIN_RAY_LENGTH"]
    res = []

    if side == "top":
        if y <= 0: return res
        for col in range(x, x + w, step):
            if not (0 <= col < W): continue
            ray = mask[0:y, col]
            idx = np.where(ray > 0)[0]
            if len(idx) == 0: continue
            tip_y = int(idx[0])
            length = y - tip_y
            if length >= min_len:
                res.append((col, float(length)))

    elif side == "bottom":
        if y + h >= H: return res
        for col in range(x, x + w, step):
            if not (0 <= col < W): continue
            ray = mask[y + h:H, col]
            idx = np.where(ray > 0)[0]
            if len(idx) == 0: continue
            tip_y = (y + h) + int(idx[-1])
            length = tip_y - (y + h)
            if length >= min_len:
                res.append((col, float(length)))

    elif side == "left":
        if x <= 0: return res
        for row in range(y, y + h, step):
            if not (0 <= row < H): continue
            ray = mask[row, 0:x]
            idx = np.where(ray > 0)[0]
            if len(idx) == 0: continue
            tip_x = int(idx[0])
            length = x - tip_x
            if length >= min_len:
                res.append((row, float(length)))

    elif side == "right":
        if x + w >= W: return res
        for row in range(y, y + h, step):
            if not (0 <= row < H): continue
            ray = mask[row, x + w:W]
            idx = np.where(ray > 0)[0]
            if len(idx) == 0: continue
            tip_x = (x + w) + int(idx[-1])
            length = tip_x - (x + w)
            if length >= min_len:
                res.append((row, float(length)))

    return res



# group rays into individual pins


def process_side(mask, body_rect, side) -> List[PinGroup]:
    rays = scan_side_lengths_mask(mask, body_rect, side)
    if not rays:
        return []

    rays = sorted(rays, key=lambda x: x[0])
    positions = np.array([p for p, _ in rays], int)
    lengths = np.array([L for _, L in rays], float)

    ref_side_len = float(np.percentile(lengths, 90))
    if ref_side_len < P["SIDE_MIN_REF_LEN"]:
        return []

    length_thr = ref_side_len * P["SIDE_PEAK_RATIO"]
    max_gap = P["GROUP_MAX_GAP_FACTOR"] * P["RAY_STEP"]

    pin_groups_raw, current = [], []
    prev_pos = None

    for pos, L in zip(positions, lengths):
        if L >= length_thr:
            if not current:
                current = [(pos, L)]
            else:
                if prev_pos is not None and pos - prev_pos <= max_gap:
                    current.append((pos, L))
                else:
                    if len(current) >= P["GROUP_MIN_RAYS"]:
                        pin_groups_raw.append(current)
                    current = [(pos, L)]
        else:
            if current and len(current) >= P["GROUP_MIN_RAYS"]:
                pin_groups_raw.append(current)
            current = []
        prev_pos = pos

    if current and len(current) >= P["GROUP_MIN_RAYS"]:
        pin_groups_raw.append(current)

    pins: List[PinGroup] = []

    # trim inside each raw group
    for g in pin_groups_raw:
        g_positions = np.array([p for p, _ in g], int)
        g_lengths   = np.array([L for _, L in g], float)

        Lmax = float(np.max(g_lengths))
        trim_thr = Lmax * P["GROUP_TRIM_RATIO"]
        core_mask = g_lengths >= trim_thr
        core_positions = g_positions[core_mask]
        core_lengths   = g_lengths[core_mask]

        if core_positions.size < P["GROUP_TRIM_MIN_RAYS"]:
            core_positions = g_positions
            core_lengths   = g_lengths

        group_len = float(np.percentile(core_lengths, 95))
        pins.append(
            PinGroup(
                side=side,
                length=group_len,
                min_pos=int(core_positions.min()),
                max_pos=int(core_positions.max()),
                defective=False,
            )
        )

    # width-based filtering / splitting
    if len(pins) >= 3:
        widths = np.array([p.max_pos - p.min_pos + 1 for p in pins], float)
        median_w = float(np.median(widths))
        min_w = median_w * P["SIDE_MIN_WIDTH_RATIO"]
        max_w = median_w * P["SIDE_MAX_WIDTH_RATIO"]

        new_pins: List[PinGroup] = []
        for p, w in zip(pins, widths):
            if w < min_w:
                continue
            if w > max_w:
                ratio = w / median_w
                n_split = max(2, min(4, int(round(ratio))))
                step = w / n_split
                for i in range(n_split):
                    sub_min = int(round(p.min_pos + i * step))
                    sub_max = int(round(p.min_pos + (i + 1) * step - 1))
                    new_pins.append(
                        PinGroup(
                            side=side,
                            length=p.length,
                            min_pos=sub_min,
                            max_pos=sub_max,
                            defective=False,
                        )
                    )
            else:
                new_pins.append(p)
        pins = new_pins

    return pins


def collect_all_pins(mask, body_rect) -> List[PinGroup]:
    pins: List[PinGroup] = []
    for side in expected_pin_sides(body_rect):
        pins.extend(process_side(mask, body_rect, side))
    return pins

#  classify defects 

def classify_pins_by_length(pins: List[PinGroup]):
    if not pins:
        return None, None

    ref_info = {}
    for side in ["top", "bottom", "left", "right"]:
        side_pins = [p for p in pins if p.side == side]
        if len(side_pins) < 3:
            continue

        side_lengths = np.array([p.length for p in side_pins], float)
        ref_len = float(np.percentile(side_lengths, P["REF_PERCENTILE"]))
        tol = max(P["MIN_TOL_PX"], P["TOL_RATIO"] * ref_len)
        ref_info[side] = (ref_len, tol)

        for p in side_pins:
            p.defective = abs(p.length - ref_len) > tol

    return ref_info, None

# drawing helpers

def draw_ic_boxes(img, body_rect, ic_rect):
    out = img.copy()
    x, y, w, h = body_rect
    x1, y1, x2, y2 = ic_rect
    cv2.rectangle(out, (x, y), (x + w, y + h), (255, 0, 0), 2)
    cv2.rectangle(out, (x1, y1), (x2, y2), (255, 0, 255), 2)
    return out


def draw_pin_boxes(img, body_rect, pins, good_color=(0, 255, 0), bad_color=(0, 0, 255)):
    out = img.copy()
    x, y, w, h = body_rect
    for p in pins:
        L = p.length
        side = p.side
        if side == "top":
            x1, x2 = p.min_pos - 1, p.max_pos + 1
            y2, y1 = y, int(round(y - L))
        elif side == "bottom":
            x1, x2 = p.min_pos - 1, p.max_pos + 1
            y1, y2 = y + h, int(round(y + h + L))
        elif side == "left":
            y1, y2 = p.min_pos - 1, p.max_pos + 1
            x2, x1 = x, int(round(x - L))
        else:  # right
            y1, y2 = p.min_pos - 1, p.max_pos + 1
            x1, x2 = x + w, int(round(x + w + L))

        color = bad_color if p.defective else good_color
        cv2.rectangle(out, (x1, y1), (x2, y2), color, 2)
    return out

#  main 

def detect_pins(image_path: str, output_path: str) -> None:
    img = cv2.imread(image_path)
    if img is None:
        raise ValueError(f"Could not read image: {image_path}")

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    body_rect, ic_rect, chip_mask = compute_body_and_ic_rect(gray)
    if body_rect is None:
        print(f"[WARN] Could not detect IC body in {image_path}")
        cv2.imwrite(output_path, img)
        return

    pins = collect_all_pins(chip_mask, body_rect)
    classify_pins_by_length(pins)

    out = draw_ic_boxes(img, body_rect, ic_rect)
    out = draw_pin_boxes(out, body_rect, pins)
    cv2.imwrite(output_path, out)