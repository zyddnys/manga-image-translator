import os
import cv2
import numpy as np
from typing import List
from tqdm import tqdm

from . import text_render
from .text_render_eng import render_textblock_list_eng
from .text_render_pillow_eng import render_textblock_list_eng as render_textblock_list_eng_pillow
from ..utils import (
    BASE_PATH,
    TextBlock,
    color_difference,
    get_logger,
)

logger = get_logger('render')
DEFAULT_FONTS = {'CHS': 'msyh.ttc', 'ENG': 'anime_ace_3.ttf'}


def parse_font_paths(path: str, default: List[str] = None) -> List[str]:
    if path:
        parsed = path.split(',')
        parsed = list(filter(lambda p: os.path.isfile(p), parsed))
    else:
        parsed = default or []
    return parsed

def fg_bg_compare(fg, bg):
    fg_avg = np.mean(fg)
    if color_difference(fg, bg) < 40:
        bg = (255, 255, 255) if fg_avg <= 127 else (0, 0, 0)
    return fg, bg


def _clear_width(strip, pad):
    """Measure the distance to the first non-background pixel on each scanline."""
    if not strip.shape[1]:
        return np.zeros(len(strip), np.int32)
    blocked = strip == 0
    width = np.where(blocked.any(axis=1), blocked.argmax(axis=1), strip.shape[1])
    return np.maximum(0, width - pad)


def _available_rects(img, region, regions, size):
    """Return safe alternative widths and heights around one block of cleared text."""
    if region.angle:
        return region.min_rect
    height, width = img.shape[:2]
    x0, y0, x1, y1 = map(int, region.xyxy)
    x0, y0 = max(0, x0), max(0, y0)
    x1, y1 = min(width, x1), min(height, y1)
    if x0 >= x1 or y0 >= y1:
        return None

    def rect(l, t, r, b):
        return [[l, t], [r, t], [r, b], [l, b]]

    original = np.int32([rect(x0, y0, x1, y1)])
    vertical = region.vertical
    if not vertical and region.alignment != 'center':
        return original

    size = min(size, max(x1 - x0, y1 - y0))
    pad = max(2, round(min(size * 0.25, (x1 - x0) * 0.15)))
    extra = min(3 * size, max(x1 - x0, y1 - y0))
    left, right = max(0, x0 - extra), min(width, x1 + extra)
    sample = img[y0:y1, left:right]
    start, end = x0 - left, x1 - left
    color = np.median(sample[::4, start:end:4], axis=(0, 1))
    clear = cv2.inRange(sample, color - 32, color + 32)
    if np.count_nonzero(clear[:, start:end]) < 0.85 * (x1 - x0) * (y1 - y0):
        return original

    before = _clear_width(clear[:, :start][:, ::-1], pad)
    after = _clear_width(clear[:, end:], pad)
    h = y1 - y0
    windows = [(0, h)]
    if not vertical:
        # An oval balloon is widest in the middle. Try several heights
        # and choose the best fit using the actual translated words.
        for fraction in (0.08, 0.16, 0.24):
            trim = round(fraction * h)
            windows.append((trim, h - trim))

    for other in regions:
        if other is region:
            continue
        a, b, c, d = map(int, other.xyxy)
        if b >= y1 or d <= y0 or c < left - extra or a > right + extra:
            continue
        # Reserve half the horizontal gap only on rows shared with a neighbor.
        # Two columns may overlap at one end but have ample space at the other.
        top, bottom = max(0, b - y0 - pad), min(h, d - y0 + pad)
        if a + c < x0 + x1:
            before[top:bottom] = np.minimum(before[top:bottom], max(0, (x0 - c) // 2 - pad))
        else:
            after[top:bottom] = np.minimum(after[top:bottom], max(0, (a - x1) // 2 - pad))
        if not vertical:
            if top >= h // 2 and top > 0:
                windows.append((0, top))
            if bottom <= h // 2:
                windows.append((bottom, h))

    choices = []
    for top, bottom in windows:
        grow_left = int(before[top:bottom].min())
        grow_right = int(after[top:bottom].min())
        # Allow at most one em of lateral movement for horizontal dialogue.
        shift = 0 if vertical else 2 * size
        x_left = x0 - min(grow_left, grow_right + shift)
        x_right = x1 + min(grow_right, grow_left + shift)
        # Skip rectangles that cannot improve either dimension.
        if not any(box[1][0] - box[0][0] >= x_right - x_left and
                   box[3][1] - box[0][1] >= bottom - top for box in choices):
            choices.append(rect(x_left, y0 + top, x_right, y0 + bottom))
    return np.int32(choices)


async def dispatch(
    img: np.ndarray,
    text_regions: List[TextBlock],
    font_path: str = '',
    font_size_fixed: int = None,
    font_size_offset: int = 0,
    font_size_minimum: int = 0,
    hyphenate: bool = True,
    render_mask: np.ndarray = None,
    line_spacing: float = None,
    disable_font_border: bool = False,
) -> np.ndarray:
    if font_size_minimum == -1:
        font_size_minimum = round(sum(img.shape[:2]) / 200)
    regions = [r for r in text_regions if r.translation and r.translation.strip()]
    # Measure on the same clean page for every balloon, before any ink is added.
    placements = []
    for region in regions:
        base = region.font_size if region.font_size > 0 else max(1, font_size_minimum)
        size = font_size_fixed if font_size_fixed is not None else base + font_size_offset
        size = max(1, font_size_minimum, round(size))
        points = _available_rects(img, region, regions, size)
        if points is not None:
            placements.append((region, points, size))
    for region, points, size in tqdm(placements, '[render]'):
        default_font = DEFAULT_FONTS.get(region.target_lang)
        path = os.path.join(BASE_PATH, 'fonts', default_font) if default_font else ''
        text_render.set_font(font_path or (path if os.path.isfile(path) else ''))
        render(img, region, points, hyphenate, line_spacing, disable_font_border, size, render_mask)
    return img


def render(img, region: TextBlock, dst_points, hyphenate, line_spacing, disable_font_border,
           font_size=None, render_mask=None):
    fg, bg = region.get_font_colors()
    if region.adjust_bg_color:
        fg, bg = fg_bg_compare(fg, bg)
    if disable_font_border:
        bg = None
    text = region.get_translation_for_rendering()
    vertical = region.vertical
    # Compare the actual wrap in each rectangle. A slightly shorter rectangle
    # can fit larger words without placing them over the balloon rim.
    best = None
    for candidate in np.asarray(dst_points, np.float32).reshape(-1, 4, 2):
        w = round(np.linalg.norm(candidate[1] - candidate[0]))
        h = round(np.linalg.norm(candidate[3] - candidate[0]))
        if w < 1 or h < 1 or not cv2.isContourConvex(candidate):
            continue
        size = min(max(1, font_size or region.font_size), max(w, h))
        plan = text_render.fit_layout(2 * size, text, 2 * w, 2 * h, vertical, bg, region.target_lang,
                                      hyphenate, line_spacing)
        (lines, _), shrink = plan
        # Prefer fewer lines when the difference in legibility is small.
        # Doubling the line count should buy at least 7% larger type.
        score = size / shrink / len(lines) ** 0.1
        if best is None or score > best[0]:
            best = score, candidate, w, h, size, plan
        if shrink <= 1:
            break
    if best is None:
        return img
    _, points, width, height, size, plan = best

    # Render at twice the output resolution. Only shrink to fit, so a short
    # translation and a single punctuation mark keep their natural proportions.
    box = text_render.fit_text(
        2 * size, text, 2 * width, 2 * height, vertical, region.alignment, fg, bg,
        region.target_lang, hyphenate, line_spacing, plan,
    )
    h, w = box.shape[:2]
    scale = min(0.5, width / w, height / h)
    w, h = max(1, round(w * scale)), max(1, round(h * scale))

    # Resample premultiplied color so transparent pixels cannot bleed into the edges.
    layer = box.astype(np.float32)
    layer[:, :, 3] /= 255
    layer[:, :, :3] *= layer[:, :, 3:]
    layer = cv2.resize(layer, (w, h), interpolation=cv2.INTER_AREA)
    alignment = region.alignment
    dx, dy = (width - w) // 2, (height - h) // 2
    if alignment != 'center':
        if region.horizontal:
            dx = width - w if alignment == 'right' else 0
        elif region._alignment != 'auto':
            dy = height - h if alignment == 'right' else 0

    if np.array_equal(points - points[0], [[0, 0], [width, 0], [width, height], [0, height]]):
        x, y = points[0].astype(int) + [dx, dy]
    else:
        # Restrict the warp to this region, even on very tall pages.
        x, y, rw, rh = cv2.boundingRect(points)
        src = np.float32([[0, 0], [width, 0], [width, height], [0, height]]) - np.float32([dx, dy])
        transform = cv2.getPerspectiveTransform(src, points - np.float32([x, y]))
        layer = cv2.warpPerspective(layer, transform, (rw, rh))
        h, w = rh, rw

    x0, y0 = max(0, x), max(0, y)
    x1, y1 = min(img.shape[1], x + w), min(img.shape[0], y + h)
    if x0 < x1 and y0 < y1:
        tile = layer[y0-y:y1-y, x0-x:x1-x]
        if render_mask is not None:
            cv2.fillConvexPoly(render_mask, points.astype(np.int32), 1)
            # Interpolation at the corners of a rotated region may add edge pixels.
            render_mask[y0:y1, x0:x1][tile[:, :, 3] > 0] = 1
        dest = img[y0:y1, x0:x1]
        dest[:] = np.clip(np.rint(tile[:, :, :3] + dest * (1 - tile[:, :, 3:])), 0, 255)
    return img


async def dispatch_eng_render(img_canvas: np.ndarray, original_img: np.ndarray, text_regions: List[TextBlock], font_path: str = '', line_spacing: int = 0, disable_font_border: bool = False) -> np.ndarray:
    if len(text_regions) == 0:
        return img_canvas

    if not font_path:
        font_path = os.path.join(BASE_PATH, 'fonts/comic shanns 2.ttf')
    text_render.set_font(font_path)

    return render_textblock_list_eng(img_canvas, text_regions, line_spacing=line_spacing, size_tol=1.2, original_img=original_img, downscale_constraint=0.8,disable_font_border=disable_font_border)

async def dispatch_eng_render_pillow(img_canvas: np.ndarray, original_img: np.ndarray, text_regions: List[TextBlock], font_path: str = '', line_spacing: int = 0, disable_font_border: bool = False) -> np.ndarray:
    if len(text_regions) == 0:
        return img_canvas

    if not font_path:
        font_path = os.path.join(BASE_PATH, 'fonts/NotoSansMonoCJK-VF.ttf.ttc')
    text_render.set_font(font_path)

    return render_textblock_list_eng_pillow(font_path, img_canvas, text_regions, original_img=original_img, downscale_constraint=0.95)
