"""
Fit horizontal translations inside their speech bubbles.

The default renderer draws each translation into the detected *source* text box and then stretches it to that
box. For Japanese manga that box is a tall, narrow column, so horizontal English either gets squeezed, overflows
the bubble, or runs off the page. Here, for every region rendered horizontally, we:

1. find the speech bubble around the text (``extract_ballon_region``) and take the largest rectangle inside it,
   falling back to a slightly widened text box when there is no clear bubble;
2. split that area between regions that share one bubble;
3. pick the largest font size whose wrapped text fits the area;
4. draw the text centered, unstretched, and clipped to the page.
"""
import os
from typing import List, Optional, Tuple

import cv2
import numpy as np

from . import text_render
from .ballon_extractor import extract_ballon_region
from ..utils import TextBlock, get_logger

logger = get_logger('render.bubble_fit')

Rect = Tuple[int, int, int, int]  # x1, y1, x2, y2 (exclusive)

BUBBLE_SEARCH_SCALES = (1.6, 2.2, 3.0)  # search window sizes around the text (see _bubble_rect)
COLOR_TOLERANCE = 28        # max per-channel difference from the bubble's colour
MAX_EDGE_TOUCH = 0.03       # max share of the search window's (inner) border covered by a detected bubble
INNER_COVERAGE = 0.97      # share of the inner rectangle that must lie inside the bubble
BUBBLE_PADDING = 0.08       # keep text this far (relative to bubble size) from the bubble outline
MIN_FONT_SIZE = 10


def _rect_area(r: Rect) -> int:
    return max(0, r[2] - r[0]) * max(0, r[3] - r[1])


def _intersection(a: Rect, b: Rect) -> int:
    return _rect_area((max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])))


def _inner_rect_of_mask(mask: np.ndarray) -> Optional[Rect]:
    """Largest (approximately) centered axis-aligned rectangle inside a binary mask."""
    ys, xs = np.nonzero(mask)
    if len(xs) == 0:
        return None
    bx1, by1, bx2, by2 = xs.min(), ys.min(), xs.max() + 1, ys.max() + 1
    cx, cy = xs.mean(), ys.mean()
    bw, bh = bx2 - bx1, by2 - by1
    filled = mask > 0
    for scale in np.arange(1.0, 0.35, -0.03):
        w, h = bw * scale, bh * scale
        x1 = int(np.clip(cx - w / 2, bx1, bx2 - w))
        y1 = int(np.clip(cy - h / 2, by1, by2 - h))
        x2, y2 = int(x1 + w), int(y1 + h)
        if x2 - x1 < 4 or y2 - y1 < 4:
            break
        if filled[y1:y2, x1:x2].mean() >= INNER_COVERAGE:
            return x1, y1, x2, y2
    return None


def _bubble_rect(img: np.ndarray, region: TextBlock) -> Optional[Rect]:
    """Text area inside the speech bubble that contains ``region``, in image coordinates, or None."""
    x, y, w, h = [int(v) for v in region.xywh]
    if w <= 0 or h <= 0:
        return None
    # Bubbles around vertical Japanese columns are much wider than the column itself, so search windows centred on
    # the text that are wider than the text box, growing until one fully contains a bubble outline.
    H, W = img.shape[:2]
    cx, cy = x + w / 2, y + h / 2
    for detector in (_color_fill_mask, _edge_mask):
        for scale in BUBBLE_SEARCH_SCALES:
            half_w, half_h = max(w, h * 0.5) * scale, max(h, w * 0.5) * 0.75 * scale
            x1, y1 = int(max(0, cx - half_w)), int(max(0, cy - half_h))
            x2, y2 = int(min(W, cx + half_w)), int(min(H, cy + half_h))
            if x2 - x1 < 8 or y2 - y1 < 8:
                continue
            mask = detector(img, (x, y, w, h), (x1, y1, x2, y2))
            rect = _validated_rect(img, (x, y, w, h), (x1, y1), mask) if mask is not None else None
            if rect is not None:
                return rect
    return None


def _color_fill_mask(img: np.ndarray, text_xywh: Tuple[int, int, int, int], window: Rect) -> Optional[np.ndarray]:
    """Bubble = the evenly coloured area around the text. Works on the inpainted page, where the text is gone."""
    x, y, w, h = text_xywh
    wx1, wy1, wx2, wy2 = window
    crop = img[wy1:wy2, wx1:wx2].astype(np.int16)
    tx1, ty1 = max(0, x - wx1), max(0, y - wy1)
    tx2, ty2 = min(crop.shape[1], x + w - wx1), min(crop.shape[0], y + h - wy1)
    if tx2 <= tx1 or ty2 <= ty1:
        return None
    ref = np.median(crop[ty1:ty2, tx1:tx2].reshape(-1, crop.shape[2]), axis=0)
    same = (np.abs(crop - ref).max(axis=2) < COLOR_TOLERANCE).astype(np.uint8)
    # Cut thin bridges (gaps in a bubble outline, touching screentone) before picking the connected area
    same = cv2.morphologyEx(same, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    _, labels = cv2.connectedComponents(same, connectivity=4)
    inside_text = labels[ty1:ty2, tx1:tx2]
    candidates = inside_text[inside_text > 0]
    if candidates.size < 0.3 * inside_text.size:
        return None
    label = np.bincount(candidates).argmax()
    component = (labels == label).astype(np.uint8) * 255
    # Fill holes (leftover specks, inpainting noise) inside the bubble
    contours, _ = cv2.findContours(component, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    filled = np.zeros_like(component)
    cv2.drawContours(filled, contours, -1, 255, thickness=cv2.FILLED)
    return filled


def _edge_mask(img: np.ndarray, text_xywh: Tuple[int, int, int, int], window: Rect) -> Optional[np.ndarray]:
    """Fallback: the project's edge-based balloon extractor."""
    wx1, wy1, wx2, wy2 = window
    try:
        mask, _ = extract_ballon_region(img, [wx1, wy1, wx2 - wx1, wy2 - wy1], enlarge_ratio=1)
    except Exception as e:  # bubble detection is best-effort
        logger.debug(f'bubble detection failed: {e}')
        return None
    return mask


def _validated_rect(img: np.ndarray, text_xywh: Tuple[int, int, int, int], origin: Tuple[int, int],
                    mask: np.ndarray) -> Optional[Rect]:
    """Inner text area of a detected bubble mask (window coordinates at ``origin``), or None if it looks wrong."""
    x, y, w, h = text_xywh
    wx1, wy1 = origin
    if mask.size == 0:
        return None

    bubble_area = int((mask > 0).sum())
    window_area = mask.shape[0] * mask.shape[1]
    # A real bubble contains the text and does not fill the whole search window (that means no outline was found).
    if bubble_area < w * h or bubble_area > 0.9 * window_area:
        return None
    tcx, tcy = x + w // 2 - wx1, y + h // 2 - wy1
    if not (0 <= tcy < mask.shape[0] and 0 <= tcx < mask.shape[1]) or mask[tcy, tcx] == 0:
        return None
    # A closed bubble lies inside the window. If the detected area runs into the window's edges it leaked into the
    # background (or the window is too small) — except along the page edge, where bubbles are legitimately cut off.
    H, W = img.shape[:2]
    mh, mw = mask.shape[:2]
    inside = mask > 0
    edges = []
    if wx1 > 0:
        edges.append(inside[:, 0])
    if wy1 > 0:
        edges.append(inside[0, :])
    if wx1 + mw < W:
        edges.append(inside[:, -1])
    if wy1 + mh < H:
        edges.append(inside[-1, :])
    if edges and np.concatenate(edges).mean() > MAX_EDGE_TOUCH:
        return None

    inner = _inner_rect_of_mask(mask)
    if inner is None:
        return None
    ix1, iy1, ix2, iy2 = inner
    pad_x, pad_y = int((ix2 - ix1) * BUBBLE_PADDING / 2), int((iy2 - iy1) * BUBBLE_PADDING / 2)
    rect = (wx1 + ix1 + pad_x, wy1 + iy1 + pad_y, wx1 + ix2 - pad_x, wy1 + iy2 - pad_y)
    # The inner rectangle must still cover most of the original text box, otherwise detection went wrong.
    if _intersection(rect, (x, y, x + w, y + h)) < 0.5 * min(w * h, _rect_area(rect)):
        return None
    return rect


def _fallback_rect(img: np.ndarray, region: TextBlock) -> Rect:
    """No bubble found (narration, sound effects, borderless text): widen the text box a little."""
    x, y, w, h = [int(v) for v in region.xywh]
    new_w = max(w, min(int(h * 0.6), w * 3)) if h > w else int(w * 1.15)
    new_h = int(h * 1.05)
    cx, cy = x + w / 2, y + h / 2
    return (int(cx - new_w / 2), int(cy - new_h / 2), int(cx + new_w / 2), int(cy + new_h / 2))


def _clip(rect: Rect, img: np.ndarray) -> Rect:
    H, W = img.shape[:2]
    x1, y1, x2, y2 = rect
    return (max(0, x1), max(0, y1), min(W, x2), min(H, y2))


def _separate(rects: List[Rect], regions: List[TextBlock]) -> List[Rect]:
    """When two regions share a bubble, give each its own part of the bubble, cut between their text boxes."""
    rects = list(rects)
    for i in range(len(rects)):
        for j in range(i + 1, len(rects)):
            a, b = rects[i], rects[j]
            inter = _intersection(a, b)
            if inter == 0:
                continue
            ax1, ay1, ax2, ay2 = regions[i].xyxy
            bx1, by1, bx2, by2 = regions[j].xyxy
            dx = (bx1 + bx2) / 2 - (ax1 + ax2) / 2
            dy = (by1 + by2) / 2 - (ay1 + ay2) / 2
            if abs(dx) >= abs(dy):  # side by side: cut vertically between the two text boxes
                cut = int(((ax2 + bx1) / 2) if dx > 0 else ((bx2 + ax1) / 2))
                if dx > 0:
                    rects[i] = (a[0], a[1], min(a[2], cut), a[3]); rects[j] = (max(b[0], cut), b[1], b[2], b[3])
                else:
                    rects[i] = (max(a[0], cut), a[1], a[2], a[3]); rects[j] = (b[0], b[1], min(b[2], cut), b[3])
            else:                   # stacked: cut horizontally
                cut = int(((ay2 + by1) / 2) if dy > 0 else ((by2 + ay1) / 2))
                if dy > 0:
                    rects[i] = (a[0], a[1], a[2], min(a[3], cut)); rects[j] = (b[0], max(b[1], cut), b[2], b[3])
                else:
                    rects[i] = (a[0], max(a[1], cut), a[2], a[3]); rects[j] = (b[0], b[1], b[2], min(b[3], cut))
    return rects


def _fits(font_size: int, text: str, max_w: int, max_h: int, lang: str, hyphenate: bool,
          line_spacing: Optional[float]) -> bool:
    """Whether ``text`` wrapped at ``font_size`` fits a max_w x max_h box (as put_text_horizontal would draw it)."""
    lines, widths = text_render.calc_horizontal(font_size, text, max_w, max_h, lang, hyphenate)
    if not lines:
        return False
    if not hyphenate and ' '.join(lines).split() != text.split():
        return False  # a word was split across lines without a hyphen
    n = len(lines)
    spacing = int(font_size * (line_spacing or 0.01))
    border = int(max(font_size * 0.07, 1)) * 2
    width = max(widths) + border
    height = font_size * n + spacing * (n - 1) + border
    return width <= max_w and height <= max_h


def _fit_font_size(text: str, rect: Rect, lo: int, hi: int, lang: str, hyphenate: bool,
                   line_spacing: Optional[float]) -> int:
    """Largest font size in [lo, hi] whose wrapped text fits the rectangle (lo if none does).

    Line wrapping is not monotonic in the font size (a smaller size can wrap worse), so try every size downwards.
    """
    w, h = rect[2] - rect[0], rect[3] - rect[1]
    for size in range(hi, lo - 1, -1):
        if _fits(size, text, w, h, lang, hyphenate, line_spacing):
            return size
    return lo


def _paste(img: np.ndarray, box: np.ndarray, rect: Rect, render_mask: Optional[np.ndarray]) -> None:
    """Alpha-blend an RGBA text box centered in ``rect``, clipped to the image."""
    H, W = img.shape[:2]
    bh, bw = box.shape[:2]
    cx, cy = (rect[0] + rect[2]) / 2, (rect[1] + rect[3]) / 2
    x1 = int(np.clip(round(cx - bw / 2), 0, max(0, W - bw)))
    y1 = int(np.clip(round(cy - bh / 2), 0, max(0, H - bh)))
    x2, y2 = min(W, x1 + bw), min(H, y1 + bh)
    box = box[: y2 - y1, : x2 - x1]
    alpha = box[..., 3:4].astype(np.float32) / 255.0
    region = img[y1:y2, x1:x2].astype(np.float32)
    img[y1:y2, x1:x2] = np.clip(region * (1 - alpha) + box[..., :3].astype(np.float32) * alpha, 0, 255).astype(np.uint8)
    if render_mask is not None:
        render_mask[y1:y2, x1:x2] = 1


def render_horizontal_in_bubbles(img: np.ndarray, regions: List[TextBlock], font_size_fixed: Optional[int],
                                 font_size_offset: int, font_size_minimum: int, hyphenate: bool,
                                 render_mask: Optional[np.ndarray], line_spacing: Optional[float],
                                 disable_font_border: bool) -> np.ndarray:
    if not regions:
        return img
    from . import fg_bg_compare  # avoid a circular import at module load

    detected_sizes = [r.font_size for r in regions if r.font_size and r.font_size > 0]
    typical_size = int(np.median(detected_sizes)) if detected_sizes else max(12, (img.shape[0] + img.shape[1]) // 100)
    floor = max(MIN_FONT_SIZE, font_size_minimum if font_size_minimum and font_size_minimum > 0 else 0)

    rects, found = [], []
    for region in regions:
        rect = _bubble_rect(img, region)
        found.append(rect is not None)
        rects.append(_clip(rect if rect is not None else _fallback_rect(img, region), img))
    rects = _separate(rects, regions)
    debug = os.getenv('MT_BUBBLE_FIT_DEBUG') == '1'

    for region, rect in zip(regions, rects):
        text = region.get_translation_for_rendering()
        if not text or not text.strip() or _rect_area(rect) == 0:
            continue
        # Upper bound: the source text's size (or the page's typical size, if OCR under-estimated it)
        if font_size_fixed:
            hi = int(font_size_fixed)
        else:
            hi = int(max(region.font_size or 0, typical_size) * 1.1) + int(font_size_offset or 0)
        hi = max(hi, floor)
        measured = text_render.compact_special_symbols(text)  # what put_text_horizontal actually draws
        lang = region.target_lang

        def fit(lo: int, top: int, hyphens: bool) -> int:
            return _fit_font_size(measured, rect, lo, top, lang, hyphens, line_spacing)

        # Prefer whole words; only break words with hyphens when that allows clearly larger text.
        font_size, use_hyphens = fit(floor, hi, False), False
        if hyphenate:
            hyphenated = fit(floor, hi, True)
            if hyphenated >= font_size * 1.25:
                font_size, use_hyphens = hyphenated, True
        if font_size == floor:
            # Nothing fits at the normal minimum: allow smaller text rather than overflowing the bubble
            font_size = fit(MIN_FONT_SIZE // 2 + 2, floor, hyphenate)
            use_hyphens = hyphenate
        region.font_size = font_size

        fg, bg = fg_bg_compare(*region.get_font_colors())
        if disable_font_border:
            bg = None
        box = text_render.put_text_horizontal(
            font_size, text, rect[2] - rect[0], rect[3] - rect[1], 'center', region.direction == 'hl',
            fg, bg, lang, use_hyphens, line_spacing,
        )
        if box is None or box.size == 0:
            continue
        _paste(img, box, rect, render_mask)
    if debug:  # outline the chosen areas: green = speech bubble found, red = fallback text box
        for rect, ok in zip(rects, found):
            cv2.rectangle(img, rect[:2], (rect[2] - 1, rect[3] - 1), (0, 200, 0) if ok else (230, 0, 0), 2)
    return img
