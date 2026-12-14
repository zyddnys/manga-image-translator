"""FreeType lettering, with shaped right-to-left lines handled by khatt."""

import functools
import os
from pathlib import Path
from types import SimpleNamespace
from typing import List, Tuple

import cv2
import freetype
import numpy as np
from PIL import Image

from .layout import wrap_text
from ..utils import BASE_PATH, is_right_to_left_char


CJK_H2V = {
    '‥': '︰', '—': '︱', '―': '︱', '–': '︲', '-': '︲', '−': '︲', '_': '︳',
    '(': '︵', ')': '︶', '（': '︵', '）': '︶', '{': '︷', '}': '︸',
    '〔': '︹', '〕': '︺', '【': '︻', '】': '︼', '《': '︽', '》': '︾',
    '〈': '︿', '〉': '﹀', '「': '﹁', '」': '﹂', '『': '﹃', '』': '﹄',
    '[': '﹇', ']': '﹈', '［': '﹇', '］': '﹈', '“': '﹁', '”': '﹂',
    '‘': '﹃', '’': '﹄', '…': '︙', '⋯': '︙', '!': '！', '?': '？',
    '.': '︒', '。': '︒', ';': '︔', '；': '︔', ':': '︓', '：': '︓',
    ',': '︐', '，': '︐', '、': '︑', '・': '·',
}
CJK_V2H = {v: k for k, v in reversed(CJK_H2V.items()) if '︐' <= v <= '﹈'}
CJK_V2H.update({'︕': '！', '︖': '？', '︒': '。', '︐': '，'})


def CJK_Compatibility_Forms_translate(cdpt: str, direction: int):
    if direction == 1:
        return CJK_H2V.get(cdpt, cdpt), 90 if cdpt in 'ー〜～~' else 0
    return CJK_V2H.get(cdpt, cdpt), 0


def compact_special_symbols(text: str) -> str:
    return text.replace('...', '…')


FALLBACK_FONTS = [
    os.path.join(BASE_PATH, 'fonts/Arial-Unicode-Regular.ttf'),
    os.path.join(BASE_PATH, 'fonts/msyh.ttc'),
    os.path.join(BASE_PATH, 'fonts/msgothic.ttc'),
]
FONT_SELECTION: List[freetype.Face] = []
FONT_PATHS: List[str] = FALLBACK_FONTS


@functools.lru_cache(maxsize=12)
def get_cached_font(path: str) -> freetype.Face:
    # Open in memory to handle non-ASCII paths on Windows.
    with Path(path).open('rb') as file:
        return freetype.Face(file)


def set_font(font_path: str):
    global FONT_SELECTION, FONT_PATHS
    paths = list(dict.fromkeys(([font_path] if font_path else []) + FALLBACK_FONTS))
    if FONT_SELECTION and paths == FONT_PATHS:
        return
    FONT_SELECTION = [get_cached_font(p) for p in paths]
    FONT_PATHS = paths
    get_char_glyph.cache_clear()


@functools.lru_cache(maxsize=1024)
def get_char_glyph(cdpt: str, font_size: int, direction: int):
    """Snapshot the glyph before FreeType reuses its slot for another character."""
    if not FONT_SELECTION:
        set_font('')
    face = next((f for f in FONT_SELECTION if f.get_char_index(cdpt)), FONT_SELECTION[-1])
    face.set_pixel_sizes(0, int(font_size))
    face.load_char(cdpt, freetype.FT_LOAD_RENDER | freetype.FT_LOAD_NO_BITMAP)
    slot = face.glyph
    bitmap = slot.bitmap
    pixels = np.asarray(bitmap.buffer, np.uint8).reshape(bitmap.rows, bitmap.pitch)[:, :bitmap.width]
    return SimpleNamespace(
        pixels=pixels, bitmap_left=slot.bitmap_left, bitmap_top=slot.bitmap_top,
        advance=SimpleNamespace(x=slot.advance.x, y=slot.advance.y),
        metrics=SimpleNamespace(horiAdvance=slot.metrics.horiAdvance, vertAdvance=slot.metrics.vertAdvance),
    )


def get_char_offset_x(font_size: int, cdpt: str):
    char = CJK_V2H.get(cdpt, cdpt)
    return get_char_glyph(char, font_size, 0).advance.x >> 6


def get_string_width(font_size: int, text: str):
    return sum(get_char_offset_x(font_size, c) for c in text)


def _vertical_advance(font_size, char):
    # Use a uniform em grid across fallback fonts, even those without vertical metrics.
    return font_size // 2 if char == ' ' else font_size


def calc_vertical(font_size: int, text: str, max_height: int):
    def measure(line):
        return sum(_vertical_advance(font_size, char) for char in line)

    return wrap_text(text, max_height, measure, vertical=True)


def calc_horizontal(font_size: int, text: str, max_width: int, max_height: int,
                    language: str = 'en_US', hyphenate: bool = True):
    if any(is_right_to_left_char(c) for c in text):
        return calc_horizontal_rtl(font_size, text, max_width, max_height)
    return wrap_text(text, max_width, functools.partial(get_string_width, font_size),
                     language=language if hyphenate else None)


def _paste(canvas, pixels, x, y):
    """Merge coverage without erasing a previous glyph's overhang."""
    h, w = pixels.shape
    x0, y0 = max(0, x), max(0, y)
    x1, y1 = min(canvas.shape[1], x + w), min(canvas.shape[0], y + h)
    if x0 < x1 and y0 < y1:
        target = canvas[y0:y1, x0:x1]
        np.maximum(target, pixels[y0-y:y1-y, x0-x:x1-x], out=target)


def _outline(ink, radius):
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * radius + 1,) * 2)
    return cv2.dilate(ink, kernel)


def put_char_horizontal(font_size, cdpt, pen_l, canvas_text, canvas_border, border_size):
    """Also used one character at a time by the manga2eng renderer."""
    glyph = get_char_glyph(CJK_V2H.get(cdpt, cdpt), font_size, 0)
    x, y = pen_l[0] + glyph.bitmap_left, pen_l[1] - glyph.bitmap_top
    _paste(canvas_text, glyph.pixels, x, y)
    if border_size and glyph.pixels.size:
        pixels = np.pad(glyph.pixels, border_size)
        _paste(canvas_border, _outline(pixels, border_size), x - border_size, y - border_size)
    return glyph.advance.x >> 6


def _put_vertical(font_size, char, pen, canvas):
    cdpt, rotation = CJK_Compatibility_Forms_translate(char, 1)
    glyph = get_char_glyph(cdpt, font_size, 1)
    pixels = np.rot90(glyph.pixels, -1) if rotation else glyph.pixels
    h, w = pixels.shape
    x, y = pen[0] - w // 2, pen[1] + (font_size - h) // 2
    if cdpt in '︐︑︒':
        # Commas and stops occupy the upper right corner of the em square.
        x = pen[0] + font_size // 2 - w - font_size // 12
        y = pen[1] + font_size // 12
    _paste(canvas, pixels, x, y)
    return _vertical_advance(font_size, char)


def add_color(bw_char_map, color, stroke_char_map, stroke_color):
    """Compose antialiased ink over an optional stroke and return straight RGBA."""
    rgba = np.empty((*bw_char_map.shape, 4), np.uint8)
    if stroke_color is None:
        rgba[:, :, :3] = color
        rgba[:, :, 3] = bw_char_map
        return rgba
    ink = bw_char_map.astype(np.float32) / 255
    stroke = (1 - ink) * (stroke_char_map.astype(np.float32) / 255)
    alpha = ink + stroke
    ratio = np.divide(ink, alpha, out=np.zeros_like(ink), where=alpha > 0)
    for channel in range(3):
        rgba[:, :, channel] = np.rint(ratio * color[channel] + (1 - ratio) * stroke_color[channel])
    rgba[:, :, 3] = np.rint(alpha * 255)
    return rgba


def _color_crop(ink, fg, border, bg):
    x, y, w, h = cv2.boundingRect(ink if bg is None else cv2.max(ink, border))
    if w == 0 or h == 0:
        return np.zeros((1, 1, 4), dtype=np.uint8)
    crop = np.s_[y:y+h, x:x+w]
    return add_color(ink[crop], fg, border[crop] if bg is not None else None, bg)


def _line_step(size, vertical, spacing):
    if spacing is None:
        spacing = 0.2 if vertical else 0.01
    return max(1, round(size * (1 + spacing)))


def _stroke_size(size, bg):
    return max(1, round(size * 0.06)) if bg is not None else 0


def _offset(space, alignment):
    if alignment == 'center':
        return space // 2
    return space if alignment == 'right' else 0


def _draw_lines(layout, size, vertical, alignment, fg, bg, line_spacing, reverse=False):
    lines, lengths = layout
    stroke = _stroke_size(size, bg)
    margin = size + stroke
    step = _line_step(size, vertical, line_spacing)
    extent = max(lengths)
    shape = (step * (len(lines) - 1) + 2 * margin, extent + 2 * margin)
    ink = np.zeros(shape[::-1] if vertical else shape, dtype=np.uint8)
    for index, (line, length) in enumerate(zip(lines, lengths)):
        start = margin + _offset(extent - length, alignment)
        if vertical:
            pen = [ink.shape[1] - margin - index * step, start]
            for char in line:
                pen[1] += _put_vertical(size, char, pen, ink)
        else:
            pen = [start, margin + index * step]
            for char in reversed(line) if reverse else line:
                pen[0] += put_char_horizontal(size, char, pen, ink, None, 0)
    border = _outline(ink, stroke) if stroke else None
    return _color_crop(ink, fg, border, bg)


def put_text_vertical(font_size, text, h, alignment, fg, bg, line_spacing=None):
    layout = calc_vertical(font_size, compact_special_symbols(text), h)
    return _draw_lines(layout, font_size, True, alignment, fg, bg, line_spacing)


def put_text_horizontal(font_size, text, width, height, alignment, reversed_direction, fg, bg,
                        lang='en_US', hyphenate=True, line_spacing=None):
    if any(is_right_to_left_char(c) for c in text):
        return put_text_horizontal_rtl(font_size, text, width, height, alignment, fg, bg, line_spacing)
    layout = calc_horizontal(font_size, compact_special_symbols(text), width, height, lang, hyphenate)
    return _draw_lines(layout, font_size, False, alignment, fg, bg, line_spacing, reversed_direction)


def get_rtl_string_width(font_size: int, text: str) -> int:
    """Width of right-to-left text as khatt draws it: shaped, in the selected font and its fallbacks."""
    import khatt
    if not text.strip():
        return 0
    left, _, right, _ = khatt.text_bbox(text, font=FONT_PATHS[0], size_px=font_size, fallback_fonts=FONT_PATHS[1:])
    return right - left


def calc_horizontal_rtl(font_size: int, text: str, max_width: int, max_height: int) -> Tuple[List[str], List[int]]:
    """
    Splits up right-to-left text into lines, in reading order. Returns list of lines and their widths.
    Lines only break at spaces, as Arabic words are not hyphenated.
    """
    line_text_list = []
    for paragraph in text.split('\n'):
        line = ''
        for word in paragraph.split():
            candidate = f'{line} {word}' if line else word
            if line and get_rtl_string_width(font_size, candidate) > max_width:
                line_text_list.append(line)
                line = word
            else:
                line = candidate
        line_text_list.append(line)
    return line_text_list, [get_rtl_string_width(font_size, line) for line in line_text_list]


def put_text_horizontal_rtl(font_size: int, text: str, width: int, height: int, alignment: str,
                            fg, bg, line_spacing=None, layout=None):
    """
    Renders right-to-left text such as Arabic with khatt, which joins the letters, applies the
    font's ligatures and marks, and lays out each line from right to left.
    """
    import khatt
    bg_size = _stroke_size(font_size, bg)
    spacing_y = _line_step(font_size, False, line_spacing) - font_size
    line_text_list, line_width_list = layout or calc_horizontal_rtl(font_size, text, width, height)

    # make large canvas
    margin = font_size + bg_size
    block_width = max(line_width_list)
    canvas_w = block_width + margin * 2
    canvas_h = font_size * len(line_width_list) + spacing_y * (len(line_width_list) - 1) + margin * 2
    canvas_text = Image.new('RGBA', (canvas_w, canvas_h))
    canvas_border = Image.new('RGBA', (canvas_w, canvas_h))

    # Lines are anchored at their ascender, on the side they are aligned to
    if alignment == 'left':
        anchor, pen_x = 'la', margin
    elif alignment == 'center':
        anchor, pen_x = 'ma', margin + block_width // 2
    else:
        anchor, pen_x = 'ra', margin + block_width
    pen_y = margin
    for line_text in line_text_list:
        if line_text:
            for canvas, stroke_width in ((canvas_text, 0), (canvas_border, bg_size)):
                khatt.draw_text(canvas, (pen_x, pen_y), line_text, font=FONT_PATHS[0], size_px=font_size,
                                fill='white', anchor=anchor, stroke_width=stroke_width,
                                fallback_fonts=FONT_PATHS[1:])
        pen_y += font_size + spacing_y

    # colorize
    canvas_text = np.array(canvas_text.getchannel('A'))
    canvas_border = np.array(canvas_border.getchannel('A'))
    return _color_crop(canvas_text, fg, canvas_border, bg)


def fit_layout(size, text, width, height, vertical, bg, language, hyphenate, line_spacing):
    """Return the line breaks and the shrink factor needed to fit a candidate rectangle."""
    rtl = not vertical and any(is_right_to_left_char(c) for c in text)
    if not rtl:
        text = compact_special_symbols(text)
    along, across = (height, width) if vertical else (width, height)
    step = _line_step(size, vertical, line_spacing)
    outline = 2 * _stroke_size(size, bg)

    def wrap(scale, allow_hyphens=hyphenate):
        limit = max(1, int(along * scale) - outline)
        if vertical:
            return calc_vertical(size, text, limit)
        return calc_horizontal(size, text, limit, height, language, allow_hyphens)

    def required_scale(layout):
        lines, lengths = layout
        thickness = size + (len(lines) - 1) * step
        return max((max(lengths) + outline) / along, (thickness + outline) / across)

    # Increasing the virtual box is equivalent to reducing type size, without
    # reloading every glyph at each trial size. Only the chosen layout is drawn.
    layout = wrap(1)
    low, high = 1., required_scale(layout)
    if high > 1:
        layout = wrap(high)
        for _ in range(8):
            if high - low < 0.01:
                break
            mid = (low + high) / 2
            candidate = wrap(mid)
            if required_scale(candidate) <= mid:
                layout, high = candidate, mid
            else:
                low = mid
    # In a narrow balloon a slightly smaller whole word is easier to read than
    # two fragments. Keep the split when avoiding it would make the type tiny.
    high = max(1., required_scale(layout))
    if hyphenate and not vertical and not rtl and any(line.endswith('-') for line in layout[0]):
        whole = wrap(high * 1.12, allow_hyphens=False)
        if required_scale(whole) <= high * 1.12:
            layout = whole
            high = max(1., required_scale(whole))
    return layout, high


def fit_text(size, text, width, height, vertical, alignment, fg, bg, language, hyphenate, line_spacing,
             plan=None):
    """Rasterize only the selected layout, reusing its measurements if available."""
    layout, high = plan or fit_layout(size, text, width, height, vertical, bg, language, hyphenate, line_spacing)
    rtl = not vertical and any(is_right_to_left_char(c) for c in text)
    # On long webtoons the page-wide minimum can dwarf a single balloon.
    # Remeasure the chosen lines at a smaller size before allocating the masks.
    if high > 1.5:
        size = max(4, round(1.25 * size / high))
        lines = layout[0]
        if vertical:
            lengths = [sum(_vertical_advance(size, char) for char in line) for line in lines]
        else:
            measure = get_rtl_string_width if rtl else get_string_width
            lengths = [measure(size, line) for line in lines]
        layout = lines, lengths
    if rtl:
        return put_text_horizontal_rtl(size, text, width, height, alignment, fg, bg, line_spacing, layout)
    return _draw_lines(layout, size, vertical, alignment, fg, bg, line_spacing)
