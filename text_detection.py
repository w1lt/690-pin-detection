# text_detection.py
import cv2
import numpy as np
import easyocr
import os
import re

DEBUG_SAVE = True
DEBUG_DIR = "ocr_debug"

# Initialize EasyOCR reader once
reader = easyocr.Reader(["en"])


# ==========================================================
# CLEANING: KEEP ONLY A–Z, a–z, 0–9
# ==========================================================
def clean_alphanumeric(s: str) -> str:
    return re.sub(r'[^A-Za-z0-9]', '', s)



# ==========================================================
# CONFIG
# ==========================================================
P = {
    # --- body detection (blue box) ---
    "GAUSS_KERNEL": (5, 5),
    "ERODE_KERNEL": (25, 25),   # large so pins vanish, only body remains

    # --- background / chip mask (pink box logic, unused for OCR crop) ---
    "BG_DELTA": 10,
    "CHIP_MASK_MEDIAN_K": 7,
    "CHIP_CLOSE_KERNEL": (5, 5),
    "CHIP_DILATE_KERNEL": (3, 3),
    "CHIP_DILATE_ITERS": 1,

    # outer IC box pad (used only to compute pink mask, not OCR box)
    "IC_MASK_PAD": 15,
}



# ==========================================================
# BODY BOX (BLUE) + CHIP MASK (PINK)
# ==========================================================
def compute_body_and_ic_rect(gray: np.ndarray):
    H, W = gray.shape

    # body rectangle (blue)
    blur = cv2.GaussianBlur(gray, P["GAUSS_KERNEL"], 0)
    _, th = cv2.threshold(blur, 0, 255,
                          cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    body_mask = 255 - th

    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, P["ERODE_KERNEL"])
    body_mask_eroded = cv2.erode(body_mask, kernel, iterations=1)

    contours, _ = cv2.findContours(body_mask_eroded,
                                   cv2.RETR_EXTERNAL,
                                   cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None, None, None

    cnt_body = max(contours, key=cv2.contourArea)
    bx, by, bw, bh = cv2.boundingRect(cnt_body)
    body_rect = (bx, by, bw, bh)

    # chip mask (pink box)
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

    close_kernel = cv2.getStructuringElement(cv2.MORPH_RECT,
                                             P["CHIP_CLOSE_KERNEL"])
    chip_mask = cv2.morphologyEx(chip_mask, cv2.MORPH_CLOSE, close_kernel)

    dil_kernel = cv2.getStructuringElement(cv2.MORPH_RECT,
                                           P["CHIP_DILATE_KERNEL"])
    chip_mask = cv2.dilate(chip_mask, dil_kernel,
                           iterations=P["CHIP_DILATE_ITERS"])

    contours2, _ = cv2.findContours(chip_mask, cv2.RETR_EXTERNAL,
                                    cv2.CHAIN_APPROX_SIMPLE)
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



# ==========================================================
# PREPROCESS (GRAYSCALE, NO HARSH THRESHOLD)
# ==========================================================
def preprocess_single(gray: np.ndarray) -> np.ndarray:
    """
    Pipeline tuned for: bright text on darker, noisy IC body.

    1) light blur to reduce sensor noise
    2) CLAHE to boost local contrast (prof's suggestion)
    3) subtract a heavily blurred background to flatten the IC texture
    4) small morphological opening to kill isolated bright specks
       while keeping letter strokes intact
    """

    blur = cv2.GaussianBlur(gray, (3, 3), 0)

    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    cla = clahe.apply(blur)

    bg = cv2.GaussianBlur(cla, (41, 41), 0)
    enhanced = cv2.addWeighted(cla, 1.5, bg, -0.5, 0)
    enhanced = np.clip(enhanced, 0, 255).astype("uint8")

    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
    opened = cv2.morphologyEx(enhanced, cv2.MORPH_OPEN, kernel)

    return opened



# ==========================================================
# MAIN TEXT EXTRACTION
# ==========================================================
def extract_ic_text(image_path):
    img = cv2.imread(image_path)
    if img is None:
        return ["ERROR: cannot load image"]

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    H, W = gray.shape

    body_rect, ic_rect, chip_mask = compute_body_and_ic_rect(gray)
    if body_rect is None:
        return ["ERROR: IC body not found"]

    bx, by, bw, bh = body_rect

    shrink_pct = 0.075
    min_dim = min(bw, bh)
    shrink_px = int(min_dim * shrink_pct)

    nx1 = bx + shrink_px
    ny1 = by + shrink_px
    nx2 = bx + bw - shrink_px
    ny2 = by + bh - shrink_px

    nx1 = max(0, nx1)
    ny1 = max(0, ny1)
    nx2 = min(W - 1, nx2)
    ny2 = min(H - 1, ny2)

    chip = gray[ny1:ny2, nx1:nx2]

    pre = preprocess_single(chip)

    lines = reader.readtext(
        pre,
        detail=0,
        paragraph=False,
    )

    final = []
    for line in lines:
        cleaned = clean_alphanumeric(line)
        if cleaned:
            final.append(cleaned)

    # debug images
    if DEBUG_SAVE:
        os.makedirs(DEBUG_DIR, exist_ok=True)
        base = os.path.splitext(os.path.basename(image_path))[0]

        dbg = img.copy()
        cv2.rectangle(dbg, (nx1, ny1), (nx2, ny2), (255, 0, 0), 2)
        cv2.imwrite(f"{DEBUG_DIR}/{base}_bbox_body_tight.png", dbg)
        cv2.imwrite(f"{DEBUG_DIR}/{base}_pre_gray_clahe.png", pre)

    return final
