"""Line breaking shared by horizontal rows and right-to-left CJK columns."""

from functools import lru_cache
from typing import Callable

import regex
from hyphen import Hyphenator
from hyphen.dictools import LANGUAGES
from langcodes import standardize_tag


# Keep punctuation with its base character, including in mixed-script dialogue.
_OPEN = set('「『（〔［【〈《“‘([{﹁﹃︵︷︹︻︽︿﹇')
_CLOSE = set('」』）〕］】〉》”’)]}、。，．！？：；,.!?;:%％…‥ー〜～ぁぃぅぇぉっゃゅょァィゥェォッャュョ'
             '﹂﹄︶︸︺︼︾﹀﹈︐︑︒︓︔︕︖︙')
_CJK = regex.compile(r'[\p{Han}\p{Hiragana}\p{Katakana}\p{Hangul}\u3000-\u303f\uff01-\uff60\ufe10-\ufe4f]')


@lru_cache(maxsize=32)
def select_hyphenator(language):
    tag = standardize_tag(language or 'und').replace('-', '_')
    if tag == 'fr':
        tag = 'fr_FR'
    if tag not in LANGUAGES:
        tag = next((lang for lang in reversed(LANGUAGES) if lang.startswith(tag + '_')), None)
    if tag:
        try:
            return Hyphenator(tag, timeout=2)
        except Exception:
            # PyHyphen downloads missing dictionaries. Rendering must also work offline.
            return None


def _units(paragraph, vertical):
    """Yield runs that should stay together, with any intervening space."""
    word = gap = ''
    for char in regex.findall(r'\X', paragraph):
        if char.isspace():
            if word:
                yield gap, word
                word = ''
            gap = '　' if char == '　' else ' '
            continue
        if word and word[-1] not in _OPEN and char[0] not in _CLOSE:
            if vertical or _CJK.match(word[-1]) or _CJK.match(char) or char[0] in _OPEN:
                yield gap, word
                gap = word = ''
        word += char
    if word:
        yield gap, word


def _breaks(paragraph, limit, measure, vertical, language):
    for gap, word in _units(paragraph, vertical):
        # Never split ordinary words just to fill out a short line.
        if language and measure(word) > limit:
            match = regex.fullmatch(r'(\p{L}{4,100})(\p{P}*)', word)
            dictionary = select_hyphenator(language) if match else None
            if dictionary:
                stem, punctuation = match.groups()
                syllables = dictionary.syllables(stem)
                if len(syllables) > 1 and ''.join(syllables) == stem:
                    for part in syllables[:-1]:
                        yield gap, part, '-'
                        gap = ''
                    word = syllables[-1] + punctuation
        yield gap, word, ''


def _balanced(parts, limit, measure):
    """Minimize line count, then squared unused space, including the last line."""
    widths = [measure(word) for _, word, _ in parts]
    gaps = [measure(space) for space, _, _ in parts]
    if sum(widths) + sum(gaps) <= limit:
        return [''.join(gap + word for gap, word, _ in parts)]

    # A break can add a hyphen, but it never contributes a leading space.
    costs = [(0, 0)]
    starts = []
    for i, (_, _, suffix) in enumerate(parts):
        width = measure(suffix)
        best = None
        for j in range(i, -1, -1):
            width += widths[j]
            if width > limit and j < i:
                break
            lines, waste = costs[j]
            cost = (lines + 1, waste + (limit - width) ** 2)
            if best is None or cost < best:
                best, start = cost, j
            width += gaps[j]
        costs.append(best)
        starts.append(start)

    rows = []
    end = len(parts)
    while end:
        start = starts[end - 1]
        row = ''.join(space + word for space, word, _ in parts[start:end]).lstrip()
        rows.append(row + parts[end - 1][2])
        end = start
    return rows[::-1]


def wrap_text(text: str, limit: int, measure: Callable[[str], int], *, vertical=False, language=None):
    """Wrap by measured advances. Hard breaks and blank paragraphs survive reflow."""
    measure = lru_cache(maxsize=None)(measure)
    lines = []
    for paragraph in text.replace('\r\n', '\n').replace('\r', '\n').split('\n'):
        parts = list(_breaks(paragraph.strip(), limit, measure, vertical, language))
        lines.extend(_balanced(parts, max(limit, 1), measure))
    return lines, [measure(line) for line in lines]
