"""Mangalate quality rules applied around the GPL engine (numpy/OpenCV only).

Two defects observed on real pages motivate this module:

1. The engine's mask refinement drops the WHOLE mask of a text block when its
   surroundings contain more than ten coloured pixels (``utils/bubble.py``
   ``check_color``) while the OCR stage keeps and translates that block.  The
   translation is then drawn over the untouched original.  Here a region is
   classified ONCE, before translation, and the same decision drives both the
   mask and the rendering: a region is either cleaned and translated, or left
   completely original and reported for review.

2. ``compact_special_symbols`` removes the space after every punctuation mark,
   a rule meant for CJK text.  In Portuguese it glues words ("Sim,eu"), and the
   line breaker then cuts the oversized word at an arbitrary letter.

3. The detector's pixel mask finds every lettered line, but its line boxes
   sometimes miss one (TBATE 236 p6: "MUST'VE MAL-" in bold italic) or cover
   two lines with one box (Grand Blue 87 p3: "PITS AND / DIE.").  A line
   without its own box is never read, cleaned or translated.  ``repair_lines``
   rebuilds those boxes from the pixel mask before OCR.  A line can also lose
   its box at OCR, which drops lines read with confidence below 0.2 (TBATE 236
   p6 again, bold italic): ``near_lines`` picks the dropped lines that sit in
   a paragraph of kept lines, so they are read again with a lower threshold.
"""
import re
import string

import cv2
import numpy as np

# Text stages live in their own modules; their names stay reachable as quality.<name>.
from quality_text import (  # noqa: F401  (re-exported: callers use quality.<name>)
    STACKED, stacked, _CJK, _LETTER, has_cjk, normalize_spacing, rejoin_numbers, _median_line, same_block, same_row, join_blocks,
    absorb_contained, _area, sentence_case, COGNATES, source_names, tidy_start, page_names, compact_symbols,
    whole_word_breaker, broken_words,
)
from quality_words import (  # noqa: F401  (re-exported: callers use quality.<name>)
    OCR_CONFUSIONS, OCR_FINAL_L, DIGIT_WORD_LETTERS, english_words, SLANG, _known, _contractions,
    _ocr_candidates, fix_ocr_words, misread_names, SUFFIXES, HONORIFICS, SFX_SHAPE, SAME_CRY, SOUND_WORDS,
    english_sound_effect, stray_cjk, unknown_words, ocr_words, words_to_keep,
)
from quality_translation import (  # noqa: F401  (re-exported: callers use quality.<name>)
    SPEECH_WORDS, run_together, spaced_words, reads_as_speech, FEMALE_EVIDENCE, FEMININE_SELF, NT, SOURCE_NEGATION,
    NEGATION_IDIOMS, TARGET_NEGATION, added_negation, lost_negation, _has, SPANISH_WORDS, SUPERLATIVE_GENDER,
    _PARTICIPLE, PARTICIPLE_NUMBER, DOUBLED_WORD, REDUPLICATIONS, SAME_INTERJECTIONS, LAUGH, UNCHANGED_NOTE,
    same_text, unchanged_english, portuguese_problems, translation_problems, dropped_most,
)

# Background classification -------------------------------------------------

# A pixel belongs to the bubble interior when every channel is within this
# distance of the fitted background (flat colour or linear gradient).
BACKGROUND_TOLERANCE = 22
# Share of sampled background pixels that must match the fitted interior.
MIN_INTERIOR_SHARE = 0.86
MIN_SAMPLES = 40


def _line_mask(shape, quads):
    mask = np.zeros(shape[:2], np.uint8)
    for quad in quads:
        cv2.fillPoly(mask, [np.asarray(quad, np.int32).reshape(-1, 1, 2)], 255)
    return mask


def _fit_background(coords, values):
    """Least-squares plane per channel, refit once on inliers."""
    design = np.column_stack([coords, np.ones(len(coords))])
    keep = np.ones(len(coords), bool)
    for _ in range(2):
        solution, *_ = np.linalg.lstsq(design[keep], values[keep], rcond=None)
        residual = np.abs(values - design @ solution).max(axis=1)
        keep = residual <= BACKGROUND_TOLERANCE
        if keep.sum() < MIN_SAMPLES:
            break
    return residual


def classify_region(image, text_mask, quads, line_height=None):
    """Decide whether a text block sits on a clean interior or on artwork.

    ``image`` is RGB uint8, ``text_mask`` is the detector's raw text mask (same
    height/width, any non-zero value is text) and ``quads`` the block's
    text-line quadrilaterals.  Returns a dict with ``kind`` ("interior", "art",
    "contorno" for outlined lettering over the art, "tracos" for lettering on paper
    crossed by strokes of the drawing), the measured ``interior_share``, the sampled
    pixel count and the number of ``strokes`` crossing the margin.

    Only the margin immediately around the text lines is sampled, excluding
    text pixels, so the outline of a bubble or the art beyond it barely
    influences a block that is centred in its bubble.  Uniform colours and
    smooth gradients count as interior; texture, drawings and faces do not.
    """
    quads = [np.asarray(q, np.float32).reshape(4, 2) for q in quads]
    if not quads:
        return {"kind": "art", "interior_share": 0.0, "samples": 0}
    h, w = image.shape[:2]
    if line_height is None:
        heights = [max(np.ptp(q[:, 1]), 1.0) for q in quads]
        line_height = float(np.median(heights))
        if stacked(quads):  # letters one per row: the line is as thick as the column is wide
            line_height = float(np.median([max(np.ptp(q[:, 0]), 1.0) for q in quads]))
    pad = int(max(4, round(line_height * 0.35)))
    lines = _line_mask(image.shape, quads)
    x0, y0 = np.floor(np.min([q.min(axis=0) for q in quads], axis=0)).astype(int) - pad
    x1, y1 = np.ceil(np.max([q.max(axis=0) for q in quads], axis=0)).astype(int) + pad
    x0, y0, x1, y1 = max(x0, 0), max(y0, 0), min(x1, w), min(y1, h)
    if x1 <= x0 or y1 <= y0:
        return {"kind": "art", "interior_share": 0.0, "samples": 0}

    text = (text_mask > 0).astype(np.uint8) if text_mask is not None else np.zeros((h, w), np.uint8)
    # Lettering often carries a white or coloured outline that the detector
    # mask does not include; grow it in proportion to the line height.
    grow = int(max(5, round(line_height * 0.3))) | 1
    text = cv2.dilate(text, np.ones((grow, grow), np.uint8))
    # Glyph pixels the detector missed are removed by colour, below; the
    # quadrilaterals themselves are excluded except for their outer border.
    inner = cv2.erode(lines, np.ones((3, 3), np.uint8))
    sample = np.zeros((h, w), bool)
    sample[y0:y1, x0:x1] = True
    # Only the margin of the lines themselves: a block shaped like a staircase
    # (236 p32) has page or art in the empty corners of its bounding box.
    near = cv2.dilate(lines, np.ones((2 * pad + 1, 2 * pad + 1), np.uint8))
    sample &= (text == 0) & (inner == 0) & (near > 0)
    ys, xs = np.nonzero(sample)
    if len(xs) < MIN_SAMPLES:
        return {"kind": "art", "interior_share": 0.0, "samples": int(len(xs))}
    values = image[ys, xs].astype(np.float64)
    coords = np.column_stack([xs, ys]).astype(np.float64)
    residual = _fit_background(coords, values)
    share = float(np.mean(residual <= BACKGROUND_TOLERANCE))
    kind = "interior" if share >= MIN_INTERIOR_SHARE else "art"
    strokes = 0
    if kind == "interior":
        try:
            strokes = crossing_strokes(ys[residual > BACKGROUND_TOLERANCE], xs[residual > BACKGROUND_TOLERANCE],
                                       text | inner, near, pad, line_height)
        except Exception as exc:  # the decision by the background share stands
            print(f"Stroke check skipped: {type(exc).__name__}", flush=True)
        if strokes >= STROKE_CROSSINGS:
            kind = "tracos"
    # A sound effect is usually one outlined word over the art: it stays art (and goes to review).
    if kind == "art" and len(quads) >= OUTLINE_LINES and outlined_lettering(image, lines, line_height):
        kind = "contorno"
    return {"kind": kind, "interior_share": round(share, 4), "samples": int(len(xs)), "strokes": strokes}


# Light letters that glow in a black bubble: the glow runs past the dilated detector mask into the
# margin sampled above, and the bubble read as art and stayed in English (Manhwa teste p29, p36,
# p37).  Pixels of the margin lighter than the ground and close to the letters are their glow, when
# the margin farther out is all ground; a drawing behind the letters is everywhere in the margin.
GLOW_GROUND = 40     # grey: the fitted ground is at most this light (a black bubble)...
GLOW_LETTERS = 0.08  # ...and the letters, DARK_LIGHTER lighter than it, on this share of the line boxes
GLOW_REACH = 0.4     # the glow runs this far from the detector mask, in line heights
GLOW_LIGHTER = 8     # a pixel of glow is at least this much lighter (grey) than the ground


def glowing_letters(image, text_mask, quads):
    """True when the block classify_region calls art is light letters glowing on a dark interior."""
    quads = [np.asarray(q, np.float32).reshape(4, 2) for q in quads]
    if not quads or text_mask is None:
        return False
    img = np.asarray(image)[:, :, :3]
    h, w = img.shape[:2]
    line_height = float(np.median([max(np.ptp(q[:, 1]), 1.0) for q in quads]))
    # The margin classify_region samples.
    pad = int(max(4, round(line_height * 0.35)))
    lines = _line_mask(img.shape, quads)
    raw = (np.asarray(text_mask) > 0).astype(np.uint8)
    grow = int(max(5, round(line_height * 0.3))) | 1
    text = cv2.dilate(raw, np.ones((grow, grow), np.uint8))
    inner = cv2.erode(lines, np.ones((3, 3), np.uint8))
    near = cv2.dilate(lines, np.ones((2 * pad + 1, 2 * pad + 1), np.uint8))
    sample = (text == 0) & (inner == 0) & (near > 0)
    ys, xs = np.nonzero(sample)
    if len(xs) < MIN_SAMPLES:
        return False
    values = img[ys, xs].astype(np.float64)
    residual = _fit_background(np.column_stack([xs, ys]).astype(np.float64), values)
    ground_px = residual <= BACKGROUND_TOLERANCE
    if not ground_px.any():
        return False
    weights = np.array([0.299, 0.587, 0.114])
    grey = values @ weights
    ground = float(np.median(grey[ground_px]))
    if ground > GLOW_GROUND:
        return False
    gray = cv2.cvtColor(np.ascontiguousarray(img), cv2.COLOR_RGB2GRAY).astype(int)
    if np.mean(gray[lines > 0] >= ground + DARK_LIGHTER) < GLOW_LETTERS:
        return False
    distance = cv2.distanceTransform((raw == 0).astype(np.uint8), cv2.DIST_L2, 3)[ys, xs]
    close = distance <= GLOW_REACH * line_height
    glow = ~ground_px & close & (grey >= ground + GLOW_LIGHTER)
    far = ~close
    if far.sum() < MIN_SAMPLES:
        return False
    return bool(np.mean(ground_px | glow) >= MIN_INTERIOR_SHARE and np.mean(ground_px[far]) >= MIN_INTERIOR_SHARE)


# Lettering written straight on a white part of the drawing (hair, a sky with speed lines) has a
# margin that is mostly paper, but strokes of the drawing run across it into the text: the
# cleaning erased them with the letters (One Piece 1161 p5, Grand Blue 102 p35).  A
# bubble outline runs along the margin, a tail or a panel border crosses it once or twice.
# Such a block ("tracos") is still translated, but only its letters are cleaned (letters_area).
STROKE_CROSSINGS = 4  # strokes running across the margin, from the text to its outer edge, that make it art
STROKE_THIN = 0.3     # a stroke is at most this thick, in line heights (at least 2 px)


def crossing_strokes(ys, xs, text, near, pad, line_height):
    """Count the thin pieces of art that cross the sampled margin from the text to its outer edge.

    ``ys``/``xs`` are the margin pixels that do not match the interior; ``text`` marks the
    letters (grown) and ``near`` the outer limit of the margin.  A piece crosses when it touches
    both, and is thin when its area fits a stroke as long as the margin is wide.
    """
    if not len(xs):
        return 0
    h, w = text.shape[:2]
    y0, y1 = max(0, ys.min() - 1), min(h, ys.max() + 2)
    x0, x1 = max(0, xs.min() - 1), min(w, xs.max() + 2)
    off = np.zeros((y1 - y0, x1 - x0), np.uint8)
    off[ys - y0, xs - x0] = 1
    kernel = np.ones((3, 3), np.uint8)
    inner = cv2.dilate((text[y0:y1, x0:x1] > 0).astype(np.uint8), kernel) > 0
    outer = cv2.dilate((near[y0:y1, x0:x1] == 0).astype(np.uint8), kernel) > 0
    count, labels, stats, _ = cv2.connectedComponentsWithStats(off, connectivity=8)
    widest = pad * (max(2.0, STROKE_THIN * line_height) + 1)
    crossing = 0
    for label in range(1, count):
        if stats[label, cv2.CC_STAT_AREA] > widest:
            continue
        part = labels == label
        if (part & inner).any() and (part & outer).any():
            crossing += 1
    return crossing


# A logo or a title drawn as a graphic (One Piece 1161 p2: the series logo on a blank page)
# also reads as lettering on paper crossed by strokes, its own outlines and ornaments.  Its
# letters are several times as tall as any speech written over the drawing: those measured at
# most 0.039 of the shorter side of the page (0.033 for 95% of them), the logo 0.14.  Such a
# block stays as drawn unless its text reads as a line of English (engine_compat).
LOGO_LINE = 0.12  # line height, in shares of the shorter side of the page, of lettering drawn as a logo


def drawn_title(shape, quads):
    """True when the lines of a block are as tall as a logo's, not a speech's."""
    quads = [np.asarray(q, np.float32).reshape(4, 2) for q in quads]
    if not quads:
        return False
    if stacked(quads):  # letters one per row: the letters are as tall as the column is wide
        line = float(np.median([max(np.ptp(q[:, 0]), 1.0) for q in quads]))
    else:
        line = _quads_height(quads)
    return line >= LOGO_LINE * min(shape[:2])


KEEP_DUPLICATE = 0.5  # share of overlap that makes a kept line and a translated block two boxes of the same text
KEEP_RING = 0.5       # around a kept line, in the shorter side of its box, the mask of a translated block leaves too...
KEEP_RING_MAX = 8     # ...at most this many px (a tall column of a sound effect is not a line height)
KEEP_REACH = 0.4      # and never within this many line heights of a translated line (overhanging letters)
KEEP_REACH_MAX = 12   # px: the reach of a huge title line (108 px) is not 43 px of overhang
KEEP_RIM = 3          # px around such a stroke that go with it (its anti-aliased rim)
KEEP_INK = 128        # strokes darker than this (0-255 grey) are split between crossing kept and translated boxes


def kept_lines(shape, preserved, kept, gray=None):
    """Pixels the mask of a translated block must leave: the lines of blocks kept as drawn, with a ring.

    ``preserved`` and ``kept`` are regions with ``lines`` (quadrilaterals).  The mask of a
    translated title whose box ran onto the small print of a form under it erased words of
    that print, kept as drawn (Grand Blue 102 p4); a ring of KEEP_RING line heights around the
    print is left too (at most KEEP_RING_MAX px), or the cleaning model draws letters there from
    the print beside it.  The ring stays KEEP_REACH line heights away from translated lines, whose
    letters often overhang their boxes (a tall sound effect beside a bubble, Grand Blue 106 p38).  A kept
    line and a translated block that mostly overlap, either way (a duplicate box of the same
    speech, or a box read as a sound effect around a whole speech), are the same text: the
    translated block is cleaned as usual.  The ring never reaches into translated lines.
    """
    h, w = shape[:2]
    blocks = []
    for region in kept or []:
        lines = getattr(region, "lines", None)
        own = np.zeros((h, w), np.uint8)
        for line in lines if lines is not None else []:
            cv2.fillPoly(own, [np.asarray(line, np.int32).reshape(-1, 1, 2)], 1)
        if own.any():
            blocks.append(own > 0)
    translated = np.zeros((h, w), bool)
    boxed = np.zeros((h, w), bool)  # the translated lines themselves, without the reach around them
    boxed_size = np.zeros((h, w), np.float32)  # and the height of their letters
    for region in kept or []:
        lines = getattr(region, "lines", None)
        for line in lines if lines is not None else []:
            quad = np.asarray(line, np.float32).reshape(4, 2)
            own = np.zeros((h, w), np.uint8)
            cv2.fillPoly(own, [quad.astype(np.int32).reshape(-1, 1, 2)], 1)
            boxed |= own > 0
            boxed_size[own > 0] = _letter_size(quad)
            reach = 2 * int(min(KEEP_REACH_MAX, round(KEEP_REACH * _quads_height([quad])))) + 1
            translated |= cv2.dilate(own, np.ones((reach, reach), np.uint8)) > 0
    keep = np.zeros((h, w), bool)
    lines_kept = np.zeros((h, w), bool)
    ring = np.zeros((h, w), bool)
    ring_size = np.zeros((h, w), np.float32)
    for region in preserved or []:
        lines = getattr(region, "lines", None)
        for line in lines if lines is not None else []:
            quad = np.asarray(line, np.float32).reshape(4, 2)
            own = np.zeros((h, w), np.uint8)
            cv2.fillPoly(own, [quad.astype(np.int32).reshape(-1, 1, 2)], 1)
            inside = own > 0
            if not inside.any():
                continue
            if any((inside & block).sum() >= KEEP_DUPLICATE * min(inside.sum(), block.sum()) for block in blocks):
                continue
            keep |= inside
            lines_kept |= inside
            # The box often ends before the last letter: the ring follows the size of the letters.
            short = min(_quads_height([quad]), float(np.ptp(quad[:, 0])))
            size = 2 * int(min(KEEP_RING_MAX, round(KEEP_RING * short))) + 1
            around = cv2.dilate(own, np.ones((size, size), np.uint8)) > 0
            ring |= around
            ring_size[around] = _letter_size(quad)
    keep |= ring & ~translated
    if gray is not None and (keep & boxed).any():
        # Where the boxes cross, each stroke touching a translated line goes with the block whose
        # letters are its size: the foot of "SMILE" (15 px) with its line, not with the column of
        # a sound effect beside it, so no English is left; the "y" of small print (18 px) with the
        # print, not with the 108 px title box over it.
        dark = (np.asarray(gray) < KEEP_INK).astype(np.uint8)
        count, labels, stats, _ = cv2.connectedComponentsWithStats(dark, connectivity=8)
        touched = np.unique(labels[boxed & (dark > 0)])
        for k in touched[touched > 0]:
            x, y, cw, ch = stats[k, :4]
            part = labels[y:y + ch, x:x + cw] == k
            if not keep[y:y + ch, x:x + cw][part].any() and not ring[y:y + ch, x:x + cw][part].any():
                continue
            mine, theirs = boxed_size[y:y + ch, x:x + cw][part], ring_size[y:y + ch, x:x + cw][part]
            height = float(max(ch, 1))
            closer = not (theirs > 0).any() or (
                abs(np.log(height / np.median(mine[mine > 0]))) <= abs(np.log(height / np.median(theirs[theirs > 0]))))
            # The stroke with its anti-aliased rim: a lighter rim left out of the mask is a ghost.
            x0, y0, x1, y1 = max(0, x - KEEP_RIM), max(0, y - KEEP_RIM), min(w, x + cw + KEEP_RIM), min(h, y + ch + KEEP_RIM)
            whole = labels[y0:y1, x0:x1] == k
            grown = cv2.dilate(whole.astype(np.uint8), np.ones((2 * KEEP_RIM + 1, 2 * KEEP_RIM + 1), np.uint8)) > 0
            if closer:
                keep[y0:y1, x0:x1][grown] = False
                continue
            # A stroke of the kept text past its box gets the ring too, or the model draws from it.
            size = int(min(KEEP_RING_MAX, round(KEEP_RING * float(np.median(theirs[theirs > 0])))))
            x0, y0, x1, y1 = max(0, x - size), max(0, y - size), min(w, x + cw + size), min(h, y + ch + size)
            whole = labels[y0:y1, x0:x1] == k
            around = cv2.dilate(whole.astype(np.uint8), np.ones((2 * size + 1, 2 * size + 1), np.uint8)) > 0
            keep[y0:y1, x0:x1] |= around & ~(boxed[y0:y1, x0:x1] & ~whole & (labels[y0:y1, x0:x1] > 0))
    return keep


def _letter_size(quad):
    """Height of the letters a line box holds: the shorter side (a column of stacked letters is as wide as one)."""
    return max(1.0, min(_quads_height([quad]), float(np.linalg.norm(quad[1] - quad[0]))))


def _quads_height(quads):
    """Median line height measured along the sides of the quads: a tilted box is taller than its letters."""
    return float(np.median([max(1.0, (np.linalg.norm(q[3] - q[0]) + np.linalg.norm(q[2] - q[1])) / 2) for q in quads]))


LETTER_GROW = 2     # px around the letters cleaned with them (anti-aliased edges)
LETTER_REACH = 0.3  # letters are taken this far around the line boxes, in line heights (overhangs)
LETTER_SOFT = 0.15  # and their rim this far around them, in line heights...
LETTER_DARK = 100   # ...except pixels this much darker than the paper (0-255 grey): strokes of the drawing
LETTER_OVERHANG = 0.25  # the letters of a block run this far past its box (line heights)


def other_boxes(image, regions, region):
    """The boxes of the blocks other than ``region``, with their letters that run past them.

    A block cleaned letter by letter leaves the cleaning of a bubble next to it alone.  Grand Blue
    102 p33: the edge of a "T" 4 px out of its box was left out, and the cleaner drew it back as a
    grey ghost.  Up to LETTER_OVERHANG line heights past the box, a dark piece of a letter's size
    (LETTER_WHOLE) that runs into the box goes with it; the outline of the bubble, just past the
    box, is longer and stays (manga p15).
    """
    gray = cv2.cvtColor(np.ascontiguousarray(np.asarray(image)[:, :, :3]), cv2.COLOR_RGB2GRAY)
    h, w = gray.shape
    boxes = np.zeros((h, w), bool)
    for other in regions or []:
        if other is region:
            continue
        x0, y0, x1, y1 = (int(v) for v in other.xyxy)
        x0, y0, x1, y1 = max(0, x0), max(0, y0), min(w, x1), min(h, y1)
        if x1 <= x0 or y1 <= y0:
            continue
        boxes[y0:y1, x0:x1] = True
        lines = getattr(other, "lines", None)
        quads = [np.asarray(q, np.float32).reshape(4, 2) for q in (lines if lines is not None else [])]
        if not quads:
            continue
        # The letters of a vertical column are as big as the column is wide.
        lh = min(_quads_height(quads), float(np.median([np.linalg.norm(q[1] - q[0]) for q in quads])))
        over = int(round(LETTER_OVERHANG * lh))
        reach = over + int(LETTER_WHOLE * lh) + 1  # a long stroke is measured whole
        X0, Y0, X1, Y1 = max(0, x0 - reach), max(0, y0 - reach), min(w, x1 + reach), min(h, y1 + reach)
        dark = gray[Y0:Y1, X0:X1] < OUTLINE_DARK
        count, labels, stats, _ = cv2.connectedComponentsWithStats(dark.astype(np.uint8), connectivity=8)
        inside = np.zeros(dark.shape, bool)
        inside[y0 - Y0:y1 - Y0, x0 - X0:x1 - X0] = True
        letter = (np.bincount(labels[inside & dark], minlength=count) > 0)             & (stats[:, cv2.CC_STAT_WIDTH] <= LETTER_WHOLE * lh) & (stats[:, cv2.CC_STAT_HEIGHT] <= LETTER_WHOLE * lh)
        letter[0] = False
        if not letter.any():
            continue
        grow = 2 * LETTER_GROW + 1  # with its anti-aliased rim
        pieces = cv2.dilate(letter[labels].astype(np.uint8), np.ones((grow, grow), np.uint8)) > 0
        band = np.zeros(dark.shape, bool)
        band[max(0, y0 - over - Y0):y1 + over - Y0, max(0, x0 - over - X0):x1 + over - X0] = True
        boxes[Y0:Y1, X0:X1] |= pieces & band
    return boxes


HALO_REACH = 0.3    # an outline around the letters is looked for this far from them, in line heights
HALO_DELTA = 12     # and is this much (0-255 grey) further from the paper, on the side opposite to the letters


LETTER_WHOLE = 1.5  # a piece of ink up to this size (line heights) touching the mask is a letter, taken whole
LETTER_CHAIN = 0.4  # a letter this close beside a taken one, on the same row, is taken too (in line heights)
LETTER_WORD = 1.0   # or this close (a word gap) when it lies on the line boxes
LETTER_STROKE = 0.6  # if its strokes are at least this share as thick as the letters' (hatching is thinner)
LETTER_ON_LINE = 0.9  # a wider piece (letters joined by hand) is taken if this share of it is on the line boxes


def whole_letters(image, letters, lines, paper, line_height):
    """``letters`` completed: every letter-sized piece of ink the detector mask touches, whole (or
    letters joined into one piece on the line), and the letters right beside them on the same row.

    The detector mask is clipped to the line boxes: a tilted line (Grand Blue 106 p16, "IN
    WINTER?") lost the tops of its letters and its question mark, and they were left as an
    English ghost.  Long strokes of the drawing are larger than a letter, and hatching is
    thinner than the letters' strokes, so neither is taken.
    """
    lh = max(4.0, float(line_height))
    pixels = np.asarray(image)[:, :, :3].astype(int)
    window = cv2.dilate(lines.astype(np.uint8), np.ones((2 * int(lh) + 1, 2 * int(lh) + 1), np.uint8)) > 0
    ink = window & (np.abs(pixels - np.asarray(paper, int)).max(axis=2) > GLYPH_TOLERANCE)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(ink.astype(np.uint8), connectivity=8)
    if count <= 1:
        return letters
    size = (stats[:, cv2.CC_STAT_WIDTH] <= LETTER_WHOLE * lh) & (stats[:, cv2.CC_STAT_HEIGHT] <= LETTER_WHOLE * lh)
    size[0] = False
    touched = np.zeros(count, bool)
    touched[np.unique(labels[letters & ink])] = True
    taken = touched & size
    if not taken.any():
        return letters
    depth = cv2.distanceTransform(ink.astype(np.uint8), cv2.DIST_L2, 3)
    thick = np.zeros(count)
    np.maximum.at(thick, labels.ravel(), depth.ravel())
    stroke = float(np.median(thick[taken]))
    # Hand-lettered letters touching each other are one piece wider than a letter, but as tall
    # as one and on the line; a piece of the drawing runs out of the line box.
    on_line = np.bincount(labels[lines & ink], minlength=count) >= LETTER_ON_LINE * stats[:, cv2.CC_STAT_AREA]
    joined = (touched & ~size & on_line & (stats[:, cv2.CC_STAT_HEIGHT] <= LETTER_WHOLE * lh)
              & (thick >= LETTER_STROKE * stroke))
    taken |= joined
    gap, word = LETTER_CHAIN * lh, LETTER_WORD * lh
    grew = True
    while grew:
        grew = False
        for k in np.flatnonzero(size & ~taken & (thick >= LETTER_STROKE * stroke)):
            kx, ky, kw, kh = stats[k, :4]
            for t in np.flatnonzero(taken):
                if joined[t] and not on_line[k]:
                    continue  # hatching right after the word (One Piece 1161 p5), half out of the line box
                tx, ty, tw, th = stats[t, :4]
                rows = min(ky + kh, ty + th) - max(ky, ty)
                apart = max(kx - (tx + tw), tx - (kx + kw))
                # A one-letter word on the line the mask missed ("A" opening a caption, Manga teste 2
                # p3) is a word gap away; a stroke of the drawing runs out of the line box.
                if rows >= 0.5 * min(kh, th) and apart <= (word if on_line[k] else gap):
                    taken[k] = grew = True
                    break
    return letters | taken[labels]


def letters_area(image, text_mask, quads, line_height=None):
    """Pixels of the letters (and their outline), the only part of the page cleaned for a "tracos" block.

    ``text_mask`` is the detector's raw text mask: it marks the letters and leaves out the
    hatching and strokes of the drawing around them (One Piece 1161 p5).  Only the mask near
    the line boxes counts, grown by LETTER_GROW px for the anti-aliased edges.  Dark letters
    with a light outline over a tinted page (cap146 p178) also take the outline: next to the
    letters, lighter than the paper by HALO_DELTA (darker, for light letters).
    """
    quads = [np.asarray(q, np.float32).reshape(4, 2) for q in quads]
    if text_mask is None or not quads:
        return np.zeros(np.asarray(image).shape[:2], bool)
    if line_height is None:
        line_height = _quads_height(quads)
    reach = 2 * int(max(1, round(LETTER_REACH * line_height))) + 1
    lines, paper = paper_under(image, quads, line_height)
    near = cv2.dilate(lines.astype(np.uint8), np.ones((reach, reach), np.uint8)) > 0
    letters = (np.asarray(text_mask) > INK) & near
    if letters.any():
        letters = whole_letters(image, letters, lines, paper, line_height)
        gray = cv2.cvtColor(np.ascontiguousarray(np.asarray(image)[:, :, :3]), cv2.COLOR_RGB2GRAY).astype(int)
        ground = int(cv2.cvtColor(paper.reshape(1, 1, 3).astype(np.uint8), cv2.COLOR_RGB2GRAY)[0, 0])
        ink = np.percentile(gray[letters], 10), np.percentile(gray[letters], 90)
        # The outline is on the other side of the paper from the letters: lighter for dark
        # letters.  Thin letters whose mask is mostly paper give no clear side: no outline.
        side = 1 if ground - ink[0] > 2 * HALO_DELTA else -1 if ink[1] - ground > 2 * HALO_DELTA else 0
        if side:
            halo = 2 * int(max(1, round(HALO_REACH * line_height))) + 1
            around = cv2.dilate(letters.astype(np.uint8), np.ones((halo, halo), np.uint8)) > 0
            letters |= around & (side * (gray - ground) > HALO_DELTA)
    grow = 2 * LETTER_GROW + 1
    area = cv2.dilate(letters.astype(np.uint8), np.ones((grow, grow), np.uint8)) > 0
    if letters.any():
        # The anti-aliased rim is wider than LETTER_GROW on large letters, and the cleaner drew
        # it back as a ghost next to a wall (Grand Blue 106 p16): a little further out, the
        # pixels that are not dark strokes of the drawing are cleaned too.
        soft = 2 * int(max(1, round(LETTER_SOFT * line_height))) + 1
        area |= (cv2.dilate(letters.astype(np.uint8), np.ones((soft, soft), np.uint8)) > 0) & (gray >= ground - LETTER_DARK)
    return area


HALO_GROUND = 128  # the page beside the lines is darker than this (0-255 grey): the letters' ground is their halo


def halo_letters(image, quads, line_height=None):
    """Pixels of the dark letters enclosed by a light halo on the lines, and of that halo, cleaned
    with a speech written over the drawing (with letters_area, which follows the detector mask).

    Manga teste p11: "...I'LL" and "FEELING." had no detector mask.  letters_area measures the
    paper beside the lines, here the black drawing, and took them only by chance (pure black next
    to the masked letters, read as an outline); a box a few pixels wider left their halo on the
    page.  The ground of these letters is their halo: a dark piece inside it, on the lines and
    of a letter's size, is a letter.
    """
    quads = [np.asarray(q, np.float32).reshape(4, 2) for q in quads]
    shape = np.asarray(image).shape[:2]
    if not quads:
        return np.zeros(shape, bool)
    lh = max(4.0, float(line_height or _quads_height(quads)))
    lines, paper = paper_under(image, quads, lh)
    if int(cv2.cvtColor(paper.reshape(1, 1, 3).astype(np.uint8), cv2.COLOR_RGB2GRAY)[0, 0]) >= HALO_GROUND:
        return np.zeros(shape, bool)  # on a light page letters_area finds them (and the paper is no halo)
    gray = cv2.cvtColor(np.ascontiguousarray(np.asarray(image)[:, :, :3]), cv2.COLOR_RGB2GRAY)
    reach = 2 * int(max(1, round(LETTER_REACH * lh))) + 1
    near = cv2.dilate(lines.astype(np.uint8), np.ones((reach, reach), np.uint8)) > 0
    dark = gray < OUTLINE_DARK  # the soft rim of the halo is still halo
    count, labels, stats, _ = cv2.connectedComponentsWithStats(dark.astype(np.uint8), connectivity=8)
    area = stats[:, cv2.CC_STAT_AREA]
    inside = np.bincount(labels[near & dark], minlength=count) == area  # the halo all around it
    on_line = np.bincount(labels[lines & dark], minlength=count) >= 0.5 * area
    sized = (stats[:, cv2.CC_STAT_WIDTH] <= LETTER_WHOLE * lh) & (stats[:, cv2.CC_STAT_HEIGHT] <= LETTER_WHOLE * lh)
    letter = inside & on_line & sized
    letter[0] = False
    letters = letter[labels]
    halo = 2 * int(max(1, round(HALO_REACH * lh))) + 1
    letters |= ~dark & (cv2.dilate(letters.astype(np.uint8), np.ones((halo, halo), np.uint8)) > 0)
    grow = 2 * LETTER_GROW + 1
    return cv2.dilate(letters.astype(np.uint8), np.ones((grow, grow), np.uint8)) > 0

PAPER_LIGHT = 200   # a light page is brighter than this (0-255 grey)...
PAPER_CLEAN = 2     # ...with no darker pixel this close (px): the white between screentone dots is not paper
PAPER_SHARE = 0.45  # share of the margin around the lines that is clean paper, for a speech over the drawing
PAPER_CONTRAST = 2 * HALO_DELTA  # and the letters are this much darker than the page
PAPER_MASKED = 0.85  # share of the ink on the lines inside the detector mask: only the letters it marks are cleaned
PAPER_LINE_MASKED = 0.75  # and in each line on its own
PAPER_INK = 60       # ink on the lines is this much darker than the page (0-255 grey)
PAPER_DOT = 0.2      # specks smaller than this squared (line heights) are screentone, not letters
PAPER_TILT = 3.0     # degrees: tilted lettering (a sheet of paper drawn askew) is written back level, over half-cleaned lines


def speech_on_paper(image, text_mask, quads, line_height=None, paper_share=PAPER_SHARE, masked_share=PAPER_MASKED,
                    stacked_ok=False):
    """True for dark letters on clean paper, crossed by the drawing.

    Such a speech (One Piece 1161 p5, "WELL, CONSIDERING...": hair and hatching between the
    lines) is classified as art by its margin, but cleaning only its letters (letters_area)
    keeps the drawing.  Letters with a white outline over screentone (Grand Blue 102 p7) look
    light around the lines, but the white between the dots is not paper: cleaning them left a
    smudge on the tone.  Those, a dark or mid-tone background and light letters stay as drawn.
    So do letters the detector mask misses (a tilted line, Grand Blue 106 p16: an English ghost
    was left under the translation) and two speeches side by side in one block (Grand Blue 102
    p33: their lines interleave and one of them sits on the hair), and tilted lettering (Grand
    Blue 102 p4, a form drawn askew: the boxes missed part of it and English was left), and
    letters stacked one per row in a tall bubble (Grand Blue 102 p20).

    ``stacked_ok`` lets letters stacked one per row pass: they are lettered stacked too (a word
    stacked over the drawing in a halo, read by engine_compat.read_sideways).

    paper_share 0 is the reader's "translate everything" choice: the margin may be all
    drawing (dark letters with a white halo over the art), the other checks still apply.
    There, masked_share 0 leaves the letters the detector missed to halo_missed: the ink it
    left out was mostly the drawing touching the halo, not letters.
    """
    quads = [np.asarray(q, np.float32).reshape(4, 2) for q in quads]
    if text_mask is None or not quads:
        return False
    if line_height is None:
        line_height = _quads_height(quads)
    lines, paper = paper_under(image, quads, line_height)
    if paper_share == 0:
        # The letters' ground is their halo: a halo a few pixels wide over a black ground left
        # the margin black once the line boxes fitted the letters (2 px taller), and the dark
        # letters looked lighter than their "paper".
        _, halo = halo_paint(image, text_mask, quads, line_height)
        if halo is not None and np.mean(halo) >= PAPER_LIGHT:
            paper = np.asarray(halo).round().astype(paper.dtype)
    pad = int(max(4, round(line_height * 0.35)))
    margin = (cv2.dilate(lines.astype(np.uint8), np.ones((2 * pad + 1, 2 * pad + 1), np.uint8)) > 0) & ~lines
    letters = (np.asarray(text_mask) > INK) & lines
    if not margin.any() or not letters.any():
        return False
    gray = cv2.cvtColor(np.ascontiguousarray(np.asarray(image)[:, :, :3]), cv2.COLOR_RGB2GRAY).astype(int)
    ground = int(cv2.cvtColor(paper.reshape(1, 1, 3).astype(np.uint8), cv2.COLOR_RGB2GRAY)[0, 0])
    size = 2 * PAPER_CLEAN + 1
    clean = cv2.erode(gray.astype(np.uint8), np.ones((size, size), np.uint8)) > PAPER_LIGHT
    if clean[margin].mean() < paper_share or ground - np.median(gray[letters]) <= PAPER_CONTRAST:
        return False
    ink = lines & (gray < ground - PAPER_INK)
    # Screentone dots of a wall the line box runs onto (Grand Blue 106 p16) are not missed letters.
    count, labels, stats, _ = cv2.connectedComponentsWithStats(ink.astype(np.uint8), connectivity=8)
    dots = stats[:, cv2.CC_STAT_AREA] < (PAPER_DOT * line_height) ** 2
    dots[0] = False
    ink &= ~dots[labels]
    marked = whole_letters(image, np.asarray(text_mask) > INK, lines, paper, line_height)
    marked = cv2.dilate(marked.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
    if ink.any() and marked[ink].mean() < masked_share:
        return False
    if masked_share > 0:
        # Each line, too: a last line the mask holds only by a strip along its top ("HAPPEN!"
        # over the hair, 61% marked) passed with the block at 86%, and half of it stayed in
        # English under the translation.  The other lines of these speeches: 87% and up.
        for quad in quads:
            own = ink & (_line_mask(ink.shape, [quad]) > 0)
            if own.any() and marked[own].mean() < PAPER_LINE_MASKED:
                return False
    tilt = np.median([abs(np.degrees(np.arctan2(q[1, 1] - q[0, 1], q[1, 0] - q[0, 0]))) for q in quads])
    if tilt > PAPER_TILT:
        return False
    if not stacked_ok and any(np.ptp(q[:, 1]) > np.ptp(q[:, 0]) for q in quads):
        return False  # letters stacked one per row (Grand Blue 102 p20 "GUYS!"): the lettering would be tiny
    boxes = [(q[:, 0].min(), q[:, 1].min(), q[:, 0].max(), q[:, 1].max()) for q in quads]
    for i, a in enumerate(boxes):
        for b in boxes[i + 1:]:
            rows = min(a[3], b[3]) - max(a[1], b[1])
            if rows > 0.5 * min(a[3] - a[1], b[3] - b[1]) and min(a[2], b[2]) <= max(a[0], b[0]):
                return False  # two lines side by side: two speeches in one block
    return True


HALO_EDGE_PX = 3     # px around the halo cleaned with it (its soft rim)
HALO_SNUG = 15       # a word the detector missed is enclosed by pixels this close (0-255 grey) to the halo
HALO_ENCLOSED = 0.7  # share of the border of a piece of ink that is halo, for it to be a letter (not a stroke)
HALO_EVEN = 40       # a pixel this close (0-255 grey) to the halo's colour is halo; light grey drawing is not
HALO_LETTER = 0.5    # line heights: a halo closes in a letter at least this tall; the hole of an "O" is smaller
HALO_HUG = 0.75      # share of its own height a lone letter in a halo takes; the hole of an "A" or "O" takes less


def halo_paint(image, text_mask, quads, line_height=None):
    """(pixels, colour) to paint over a speech written over the drawing with a light halo.

    The halo is already the colour of the paper: painting the letters with it cleans them, and
    the drawing around stays as it is.  Cleaned by the model, the whole block came back smeared
    (bars, bricks, hair).  A letter is ink the detector marked, or a piece of ink touching its
    marks and enclosed by the halo (the detector mask cut the top of a line); pieces of the
    drawing the halo cuts to the size of a letter reach the drawing and stay.  Light pixels right
    around the letters (the halo) are painted too, so it comes out even.
    """
    quads = [np.asarray(q, np.float32).reshape(4, 2) for q in quads]
    shape = np.asarray(image).shape[:2]
    if text_mask is None or not quads:
        return np.zeros(shape, bool), None
    if line_height is None:
        line_height = _quads_height(quads)
    allowed = letters_area(image, text_mask, quads, line_height)
    marks = (np.asarray(text_mask) > INK) & allowed
    grow = np.ones((2 * LETTER_GROW + 1, 2 * LETTER_GROW + 1), np.uint8)
    marked = cv2.dilate(marks.astype(np.uint8), grow) > 0
    pixels = np.asarray(image)[:, :, :3]
    gray = cv2.cvtColor(np.ascontiguousarray(pixels), cv2.COLOR_RGB2GRAY).astype(int)
    # The halo's colour: the lightest quarter of the ring right next to the letters' dark strokes
    # (around the lines is the drawing, and on a dark page the ring also catches it).  Around the
    # marks it fell past a thin halo the mask covered (BC374 p13, 2 px: grey 211 for white).
    strokes = marks & (gray < OUTLINE_DARK)
    ring = (cv2.dilate(strokes.astype(np.uint8), grow) > 0) & ~strokes
    # Not the light inside letters drawn white with a dark outline: a piece of light the strokes
    # close in all around that holds no whole letter, as a halo does.  A halo holds two letters
    # or more, or one nearly as tall as itself; the inside of an "A", "O" or "D" holds one hole,
    # well under its height.  Taken for a halo, a line of such letters on a dark drawing got a
    # white one and passed as speech over it.
    count, labels, stats, _ = cv2.connectedComponentsWithStats((~strokes).astype(np.uint8), connectivity=4)
    closed = ((stats[:, cv2.CC_STAT_LEFT] > 0) & (stats[:, cv2.CC_STAT_TOP] > 0)
              & (stats[:, cv2.CC_STAT_LEFT] + stats[:, cv2.CC_STAT_WIDTH] < shape[1])
              & (stats[:, cv2.CC_STAT_TOP] + stats[:, cv2.CC_STAT_HEIGHT] < shape[0]))
    closed[0] = False  # the strokes
    contours, tree = cv2.findContours(closed[labels].astype(np.uint8), cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)
    inside = np.zeros(shape, np.uint8)
    tree = tree[0] if tree is not None else []
    for i, (_, _, child, parent) in enumerate(tree):
        if parent >= 0:
            continue
        tall = cv2.boundingRect(contours[i])[3]
        letters = []
        while child >= 0:
            height = cv2.boundingRect(contours[child])[3]
            if height >= HALO_LETTER * line_height:
                letters.append(height)
            child = tree[child][0]
        if not (len(letters) >= 2 or (letters and letters[0] >= HALO_HUG * tall)):
            cv2.drawContours(inside, contours, i, 1, -1)
    ring &= inside == 0
    if not ring.any():
        ring = (cv2.dilate(marked.astype(np.uint8), grow) > 0) & ~marked
    if not ring.any():
        return np.zeros(shape, bool), None
    light_side = ring & (gray >= np.percentile(gray[ring], 75))
    halo = np.median(pixels[light_side], axis=0)
    ground = int(cv2.cvtColor(halo.reshape(1, 1, 3).astype(np.uint8), cv2.COLOR_RGB2GRAY)[0, 0])
    light = np.abs(gray - ground) <= HALO_EVEN
    # A word the detector missed whole ("PONG PERIL..." under a marked "PING-") is outside the
    # allowed area but on the lines, letter-sized and in the halo.
    reach = 2 * int(max(1, round(LETTER_REACH * line_height))) + 1
    lines = cv2.dilate(_line_mask(shape, quads), np.ones((reach, reach), np.uint8)) > 0
    ink = (allowed | lines) & ~light
    count, labels, stats, _ = cv2.connectedComponentsWithStats(ink.astype(np.uint8), connectivity=8)
    if count > 1:
        touched = np.zeros(count, bool)
        touched[np.unique(labels[ink & marks])] = True
        border = (cv2.dilate(ink.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0) & ~ink
        near = cv2.dilate(labels.astype(np.float32), np.ones((3, 3), np.uint8)).astype(int)  # owner of each border pixel
        halo_border = np.bincount(near[border], weights=light[border].astype(float), minlength=count)
        all_border = np.bincount(near[border], minlength=count)
        on_lines = np.bincount(labels[lines], minlength=count) >= 0.5 * stats[:, cv2.CC_STAT_AREA]
        # Only in a real halo: light, and the very colour of it all around (hatching over a light
        # tone, or over the grey a missing halo leaves, is not a word).
        snug = (np.abs(gray - ground) <= HALO_SNUG)[border]
        snug_border = np.bincount(near[border], weights=snug.astype(float), minlength=count)
        lettered = (on_lines & (stats[:, cv2.CC_STAT_AREA] >= (PAPER_DOT * line_height) ** 2)
                    & (snug_border >= HALO_ENCLOSED * np.maximum(all_border, 1)) & (ground >= PAPER_LIGHT))
        enclosed = halo_border >= HALO_ENCLOSED * np.maximum(all_border, 1)
        enclosed[0] = False
        # A piece touching the marks is taken inside the allowed area, as before; a missed word
        # whole, with its halo.
        marked |= cv2.dilate(((touched & enclosed)[labels] & allowed).astype(np.uint8), grow) > 0
        found = cv2.dilate((lettered & enclosed & ~touched)[labels].astype(np.uint8), grow) > 0
        if found.any():
            marked |= found
            halo_reach = 2 * int(max(1, round(HALO_REACH * line_height))) + 1
            allowed = allowed | (cv2.dilate(found.astype(np.uint8), np.ones((halo_reach, halo_reach), np.uint8)) > 0)
    # Light pixels count as halo only right around the letters: a light screentone or the grey of
    # hair inside the line boxes came out as a white rectangle.
    reach = 2 * int(max(1, round(HALO_REACH * line_height))) + 1
    around = cv2.dilate(marked.astype(np.uint8), np.ones((reach, reach), np.uint8)) > 0
    return allowed & (marked | (light & around)), halo


HALO_SOLID = 3  # px: the halo is light at least this wide; the white between screentone dots is thinner
HALO_RING = 2   # px from a small dark piece where its halo is read, past its anti-aliased rim


def halo_drawing(image, paint, halo, quads, line_height=None):
    """Pixels of ``paint`` (halo_paint) that are the drawing between the letters, left as they are.

    The detector can mark a block over the drawing as one patch, and halo_paint takes it whole:
    cleaned with the letters, the drawing between the lines came back as a smear (speed lines,
    screentone), or the black beside a light part spread over it (BC374 p13, Grand Blue 106 p31).
    A letter is a dark piece inside the block, of a letter's size or closed in by the halo; a dark
    piece that runs out of the block is the drawing (a black ground, a speed line), and a small one
    with no halo around it a screentone dot.  A dot on a line as thick as the letters' strokes is
    punctuation whatever its halo: around a colon and a full stop it was thinner than where it is
    read, and the dots stayed over the translation (BC374 p6, p13).  The halo is the solid light
    right around the letters.
    """
    quads = [np.asarray(q, np.float32).reshape(4, 2) for q in quads]
    paint = np.asarray(paint, bool)
    if halo is None or not quads or not paint.any():
        return np.zeros(paint.shape, bool)
    if line_height is None:
        line_height = _quads_height(quads)
    gray = cv2.cvtColor(np.ascontiguousarray(np.asarray(image)[:, :, :3]), cv2.COLOR_RGB2GRAY).astype(int)
    ground = int(cv2.cvtColor(np.asarray(halo).round().astype(np.uint8).reshape(1, 1, 3), cv2.COLOR_RGB2GRAY)[0, 0])
    light = np.abs(gray - ground) <= HALO_EVEN
    near = 2 * int(max(1, round(LETTER_REACH * line_height))) + 1
    block = paint | (cv2.dilate(_line_mask(paint.shape, quads), np.ones((near, near), np.uint8)) > 0)
    reach = 2 * int(max(1, round(HALO_REACH * line_height))) + 1
    outside = cv2.dilate(block.astype(np.uint8), np.ones((reach, reach), np.uint8)) == 0
    dark = gray < OUTLINE_DARK
    count, labels, stats, _ = cv2.connectedComponentsWithStats(dark.astype(np.uint8), connectivity=4)
    inside = np.bincount(labels[block & dark], minlength=count) > 0
    inside[np.unique(labels[dark & outside])] = False
    inside[0] = False
    # The light in the frame HALO_RING px around each piece's box (other pieces in it are not light).
    total = cv2.integral(light.astype(np.uint8))
    height, width = light.shape
    def frame(grow):
        x0 = np.clip(stats[:, 0] - grow, 0, width)
        y0 = np.clip(stats[:, 1] - grow, 0, height)
        x1 = np.clip(stats[:, 0] + stats[:, 2] + grow, 0, width)
        y1 = np.clip(stats[:, 1] + stats[:, 3] + grow, 0, height)
        return total[y1, x1] - total[y0, x1] - total[y1, x0] + total[y0, x0], (x1 - x0) * (y1 - y0)
    (lit_out, all_out), (lit_in, all_in) = frame(HALO_RING), frame(HALO_RING - 1)
    haloed = lit_out - lit_in >= HALO_ENCLOSED * np.maximum(all_out - all_in, 1)
    sized = stats[:, cv2.CC_STAT_AREA] >= (PAPER_DOT * line_height) ** 2
    # A dot lying on a line, as thick as the letters' strokes, is punctuation (a screentone dot is thinner).
    grow = 2 * LETTER_GROW + 1
    lines = cv2.dilate(_line_mask(paint.shape, quads), np.ones((grow, grow), np.uint8)) > 0
    on_line = np.bincount(labels[dark & lines], minlength=count) == stats[:, cv2.CC_STAT_AREA]
    ink = dark & ~outside
    thick = np.zeros(count)
    np.maximum.at(thick, labels[ink], cv2.distanceTransform(dark.astype(np.uint8), cv2.DIST_L2, 3)[ink])
    dot = np.zeros(count, bool)
    if (inside & sized).any():
        dot = on_line & (thick >= LETTER_STROKE * float(np.median(thick[inside & sized])))
    letters = ((inside & (sized | haloed | dot))[labels] & dark & block).astype(np.uint8)
    if not letters.any():
        return np.zeros(paint.shape, bool)
    solid = cv2.morphologyEx(light.astype(np.uint8), cv2.MORPH_OPEN, np.ones((HALO_SOLID, HALO_SOLID), np.uint8)) > 0
    kept = cv2.dilate(letters, np.ones((grow, grow), np.uint8)) > 0
    kept |= solid & (cv2.dilate(letters, np.ones((reach, reach), np.uint8)) > 0)
    return paint & ~kept


HALO_COVER = 0.85  # share of the ink on the lines that halo_paint cleans, for a speech over the drawing


def halo_cover(image, text_mask, quads, line_height=None):
    """Share of the ink on the lines that halo_paint cleans (with HALO_EDGE_PX around it).

    For the reader's "translate everything": the detector mask can miss whole words, but the
    halo shows the letters.  The ink it still leaves out is a piece of the drawing on the lines
    (hair, the shorts) or letters that would stay in English under the translation.
    """
    quads = [np.asarray(q, np.float32).reshape(4, 2) for q in quads]
    if line_height is None:
        line_height = _quads_height(quads)
    paint, halo = halo_paint(image, text_mask, quads, line_height)
    if halo is None or np.mean(halo) < PAPER_LIGHT:
        return 0.0  # no light halo: the letters sink into the drawing
    lines, _ = paper_under(image, quads, line_height)
    gray = cv2.cvtColor(np.ascontiguousarray(np.asarray(image)[:, :, :3]), cv2.COLOR_RGB2GRAY).astype(int)
    # The ink is what is darker than the halo (the margin around the lines can be the drawing).
    ground = int(cv2.cvtColor(np.asarray(halo).round().astype(np.uint8).reshape(1, 1, 3), cv2.COLOR_RGB2GRAY)[0, 0])
    ink = lines & (gray < ground - PAPER_INK)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(ink.astype(np.uint8), connectivity=8)
    dots = stats[:, cv2.CC_STAT_AREA] < (PAPER_DOT * line_height) ** 2
    dots[0] = False
    ink &= ~dots[labels]
    if not ink.any():
        return 1.0
    edge = 2 * HALO_EDGE_PX + 1
    cleaned = cv2.dilate(paint.astype(np.uint8), np.ones((edge, edge), np.uint8)) > 0
    return float(cleaned[ink].mean())


HALO_CLOSE = 0.7   # gaps between the new letters and lines filled by their halo, in font sizes
HALO_RIM = 0.15    # and its rim around them, in font sizes


def halo_ink(image, paint):
    """Colour of the letters in ``paint`` (halo_paint less halo_drawing): the inside of their dark
    strokes, past the anti-aliased rim; None when it holds none.

    The engine guesses the colours of a line from its crop, and for dark letters with a light
    halo it came out grey (Grand Blue 106 p31: 115 for black letters) or with a grey rim around
    them (BC374 p6): the translation was written so, hard to read over the drawing.
    """
    gray = cv2.cvtColor(np.ascontiguousarray(np.asarray(image)[:, :, :3]), cv2.COLOR_RGB2GRAY)
    ink = paint & (gray < OUTLINE_DARK)
    core = cv2.erode(ink.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
    pick = core if core.any() else ink
    if not pick.any():
        return None
    return tuple(int(v) for v in np.median(np.asarray(image)[pick][:, :3], axis=0))


def halo_cloud(letters, size):
    """The light halo drawn under a translation written over the drawing.

    ``letters`` is where the new text is drawn and ``size`` its font size.  The halo hugs the
    new text, like the original's around its letters: over the drawing, the letters alone were
    hard to read, and the old block painted white was much bigger than the translation.
    """
    letters = np.asarray(letters).astype(np.uint8)
    if not letters.any():
        return letters.astype(bool)
    close = 2 * int(max(1, round(HALO_CLOSE * size / 2))) + 1
    rim = 2 * int(max(1, round(HALO_RIM * size))) + 1
    cloud = cv2.morphologyEx(letters, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (close, close)))
    cloud = cv2.dilate(cloud, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (rim, rim))) > 0
    # Holes between lines of small letters showed the drawing as dark specks inside the halo.
    count, labels, stats, _ = cv2.connectedComponentsWithStats((~cloud).astype(np.uint8), connectivity=4)
    h, w = cloud.shape
    inside = ((stats[:, cv2.CC_STAT_LEFT] > 0) & (stats[:, cv2.CC_STAT_TOP] > 0)
              & (stats[:, cv2.CC_STAT_LEFT] + stats[:, cv2.CC_STAT_WIDTH] < w)
              & (stats[:, cv2.CC_STAT_TOP] + stats[:, cv2.CC_STAT_HEIGHT] < h))
    inside[0] = False  # the halo itself
    return cloud | inside[labels]


SPEECH_REACH = 1.5   # line heights above and below a block where the same speech could go on
SPEECH_LOOSE = 0.05  # share of that band (block width x one line) of detector ink outside every block
SPEECH_EDGE = 0.5    # line heights a patch of the mask may run past the block and still be its own letters...
SPEECH_OWN = 0.5     # ...when at least this share of the patch lies on the block's lines


def speech_goes_on(text_mask, quads, all_quads, line_height=None):
    """True when detector ink right above or below the block lies outside every block's lines.

    The OCR lost a line of the speech ("IF I WIN," over the rest of it, "SCISSORS" under
    "ROCK, PAPER-"): translated, the rest came out with the sense inverted or cut, and the lost
    line was left in English next to it.  A patch of the mask that is mostly the block's own
    letters and runs only a little past it is their edge and halo, no line (BC374 p13: 0.35
    line heights under the last line).  A lost line can sit as close: its letters are patches
    of their own.
    """
    quads = [np.asarray(q, np.float32).reshape(4, 2) for q in quads]
    if text_mask is None or not quads:
        return False
    if line_height is None:
        line_height = _quads_height(quads)
    mask = np.asarray(text_mask) > INK
    points = np.concatenate(quads)
    x0, y0 = np.floor(points.min(axis=0)).astype(int)
    x1, y1 = np.ceil(points.max(axis=0)).astype(int)
    x0, x1 = max(0, x0), min(mask.shape[1], x1)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
    inside = np.bincount(labels[mask & (_line_mask(mask.shape, quads) > 0)], minlength=count)
    edge = SPEECH_EDGE * line_height
    top, height = stats[:, cv2.CC_STAT_TOP], stats[:, cv2.CC_STAT_HEIGHT]
    own = (inside >= SPEECH_OWN * stats[:, cv2.CC_STAT_AREA]) & (top >= y0 - edge) & (top + height <= y1 + edge)
    own[0] = False
    ink = mask & ~own[labels]
    ink &= _line_mask(ink.shape, [np.asarray(q, np.float32).reshape(4, 2) for q in all_quads]) == 0
    reach = int(round(SPEECH_REACH * line_height))
    area = max(1.0, (x1 - x0) * line_height)
    for top, bottom in ((y0 - reach, y0), (y1, y1 + reach)):
        band = ink[max(0, top):max(0, min(ink.shape[0], bottom)), x0:x1]
        if band.sum() / area > SPEECH_LOOSE:
            return True
    return False


LINE_READ = 0.5  # letters read per line height of width, below which a line was not really read...
LINE_WIDE = 3.0  # ...on a line at least this many heights wide ("LIKE" read "L" in a narrow column is a weak sign)


UNREAD_HEIGHT = 0.3  # a line the OCR could not read is of the block when its height is within this share of the block's


def unread_in_block(lines, unread, inside=None):
    """True when a line of the block's paragraph is among ``unread``, boxes the OCR dropped
    and could not read even again (engine_compat.rescue_ocr).

    Manga teste 2 p14: of a note of four paragraphs in a handwritten font, the OCR read only
    the last line or two of each; translated alone, they said something else ("Pessoal, tem mais
    cinco pessoas pra apresentar") beside the English.  The block stays as drawn instead.  Only a
    line as tall as the block's lines, at least LINE_WIDE heights wide, right above or below them,
    and, when ``inside(box)`` is given, in the same bubble (not a note beside it, p5).
    """
    boxes = [_box(q) for q in lines]
    height = _line_height(boxes)
    if not height:
        return False
    for x0, y0, x1, y1 in unread or []:
        tall = y1 - y0
        if (abs(tall - height) <= UNREAD_HEIGHT * height and x1 - x0 >= LINE_WIDE * tall
                and _near((x0, y0, x1, y1), boxes, height) and (inside is None or inside((x0, y0, x1, y1)))):
            return True
    return False


def lines_unread(quads, texts):
    """True when a line of the block came back from the OCR empty or as a scrap ("DP" for
    "OPPONENT'S IS WIDE OPEN."): its letters are cleaned, but the translation lacks them.

    Over 1,498 lines of two test chapters only four read under LINE_READ, all scraps.
    """
    texts = list(texts or [])
    if len(texts) != len(quads):
        return False
    for quad, text in zip(quads, texts):
        q = np.asarray(quad, np.float32).reshape(4, 2)
        width, height = np.ptp(q[:, 0]), max(1.0, float(np.ptp(q[:, 1])))
        if width >= LINE_WIDE * height and sum(ch.isalnum() for ch in str(text or "")) < LINE_READ * width / height:
            return True
    return False


def paper_under(image, quads, line_height=None):
    """(line boxes, paper colour around them) of a "tracos" block.

    The strokes of the drawing that crossed the old letters stay on the cleaned page and cut
    the space the new lettering looks for; the block painted with the paper colour gives it
    back (only on a copy used to plan the lettering).
    """
    quads = [np.asarray(q, np.float32).reshape(4, 2) for q in quads]
    if line_height is None:
        line_height = _quads_height(quads)
    pad = int(max(4, round(line_height * 0.35)))
    lines = _line_mask(image.shape, quads) > 0
    margin = (cv2.dilate(lines.astype(np.uint8), np.ones((2 * pad + 1, 2 * pad + 1), np.uint8)) > 0) & ~lines
    pixels = np.asarray(image)[:, :, :3]
    colour = np.median(pixels[margin], axis=0) if margin.any() else np.array([255, 255, 255])
    return lines, colour.round().astype(pixels.dtype)


OUTLINE_LIGHT = 190    # letter fill of outlined lettering is lighter than this
OUTLINE_DARK = 130     # and its outline darker than this (black, or black over a screentone)
OUTLINE_RING = 0.85    # share of the ring around a letter that is outline
OUTLINE_WIDTH = 0.06   # outline thickness checked, in line heights (at least 2 px)
OUTLINE_REACH = 0.6    # the letters and their outline are looked for this far around the lines, in line heights
OUTLINE_SHARE = 0.6    # share of the light pixels on the lines that are outlined letters
OUTLINE_AROUND = 0.5   # at most this share of the page around them is light
OUTLINE_LINES = 2      # outlined lettering is translated only as a sentence of this many lines or more
OUTLINE_LETTER = 0.4   # a dark letter in a halo that runs into a light tone is at least this tall, in line heights...
OUTLINE_TALL = 1.3     # ...at most this tall and twice this wide (the dark ground around the halo is bigger)
OUTLINE_HOLE = 1.0     # a hole in the cleaned area at most this many line heights across is the inside of a letter


HALO_OUTLINE_LETTERS = 170  # grey: the letters the detector marks are lighter than this (light capitals)...
HALO_OUTLINE_RIM = 0.04     # ...this share of the lines is dark: their thin outline and shadow...
HALO_OUTLINE_BAND = 0.5     # ...and the band this many line heights around the lines...
HALO_OUTLINE_AROUND = 0.6   # ...is at least this light: the halo


def outlined_in_halo(image, text_mask, quads):
    """(letter colour, outline colour) for light capitals with a thin dark outline inside a light
    halo over the drawing, else None: a caption drawn as a sticker over the art, often tilted
    (Manga teste 2 p2, "THE SECOND CHAPTER OF THE NEW SERIES BEGINS").  Its letters are light, so
    the checks for dark letters on paper (speech_on_paper) never pass, and outlined_lettering looks
    for letters their outline closes off from the page: here the halo runs into them where the
    outline is thin.  The detector's own mask tells the letters: light ones, not the dark ones of a
    speech over a light part of the drawing."""
    quads = [np.asarray(q, np.float32).reshape(4, 2) for q in quads]
    if text_mask is None or not quads:
        return None
    lines = _line_mask(np.asarray(image).shape, quads) > 0
    gray = cv2.cvtColor(np.ascontiguousarray(np.asarray(image)[:, :, :3]), cv2.COLOR_RGB2GRAY)
    letters = lines & (np.asarray(text_mask) > INK)
    if not letters.any() or np.median(gray[letters]) < HALO_OUTLINE_LETTERS:
        return None
    dark = lines & (gray < OUTLINE_DARK)
    if float(dark.sum()) < HALO_OUTLINE_RIM * lines.sum():
        return None
    lh = _quads_height(quads)
    reach = 2 * max(2, int(round(HALO_OUTLINE_BAND * lh))) + 1
    band = (cv2.dilate(lines.astype(np.uint8), np.ones((reach, reach), np.uint8)) > 0) & ~lines
    if not band.any() or float((gray[band] > OUTLINE_LIGHT).mean()) < HALO_OUTLINE_AROUND:
        return None
    rgb = np.asarray(image)[:, :, :3]
    fill = letters & (gray > OUTLINE_LIGHT)
    return (tuple(int(c) for c in np.median(rgb[fill], axis=0)) if fill.any() else (255, 255, 255),
            tuple(int(c) for c in np.median(rgb[dark], axis=0)))


def outlined_colours(image, quads):
    """(letter colour, outline colour) of outlined lettering, measured on the page."""
    quads = [np.asarray(q, np.float32).reshape(4, 2) for q in quads]
    lines = _line_mask(image.shape, quads) > 0
    gray = cv2.cvtColor(np.asarray(image)[:, :, :3], cv2.COLOR_RGB2GRAY)
    near = cv2.dilate(lines.astype(np.uint8), np.ones((9, 9), np.uint8)) > 0
    fill, edge = lines & (gray > OUTLINE_LIGHT), near & (gray < OUTLINE_DARK)
    if not fill.any() or not edge.any():
        return (255, 255, 255), (0, 0, 0)
    return (tuple(int(v) for v in np.median(image[fill][:, :3], axis=0)),
            tuple(int(v) for v in np.median(image[edge][:, :3], axis=0)))


def outlined_area(image, quads, line_height=None):
    """Pixels of outlined lettering and its outline, the only part of the page cleaned for it."""
    quads = [np.asarray(q, np.float32).reshape(4, 2) for q in quads]
    if line_height is None:
        line_height = float(np.median([max(np.ptp(q[:, 1]), 1.0) for q in quads]))
    found = outlined_lettering(image, _line_mask(image.shape, quads), line_height, area_only=True)
    return found if found is not None else np.zeros(image.shape[:2], bool)


def outlined_on_lines(image, quads, line_height=None):
    """The part of ``outlined_area`` within an outline's reach of the lines, cleaned even where the
    detector marked the letters only in part (Grand Blue 106 p27: the top half of "...THEY").  The
    rest of the area, past the lines, is a balloon's edge or the drawing as often as a letter."""
    quads = [np.asarray(q, np.float32).reshape(4, 2) for q in quads]
    if not quads:
        return np.zeros(image.shape[:2], bool)
    thickness = float(np.median([max(min(np.ptp(q[:, 0]), np.ptp(q[:, 1])), 1.0) for q in quads]))  # a column too
    reach = 2 * max(2, int(round(OUTLINE_WIDTH * max(4.0, thickness))))
    lines = cv2.dilate(_line_mask(image.shape, quads), np.ones((2 * reach + 1, 2 * reach + 1), np.uint8)) > 0
    return outlined_area(image, quads, line_height) & lines


def outlined_lettering(image, lines, line_height, area_only=False):
    """True for light letters wrapped in their own dark outline (a shout lettered over the art).

    Grand Blue 102 p31: white letters with a thick black outline over a dark, toned
    background.  Every letter, with its outline, is its own interior: cleaning the
    letter and the outline only leaves the art around them as drawn.  Dark letters
    drawn straight on the art have no such outline and stay art.
    """
    gray = cv2.cvtColor(np.asarray(image)[:, :, :3], cv2.COLOR_RGB2GRAY) if image.ndim == 3 else np.asarray(image)
    on_lines = lines > 0
    if not on_lines.any():
        return None if area_only else False
    lh = max(4.0, float(line_height))
    width = max(2, int(round(OUTLINE_WIDTH * lh)))
    reach = max(width + 2, int(round(OUTLINE_REACH * lh)))
    area = cv2.dilate(lines, np.ones((2 * reach + 1, 2 * reach + 1), np.uint8)) > 0
    edge = area & ~(cv2.erode(area.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0)
    light = gray > OUTLINE_LIGHT
    count, labels, stats, _ = cv2.connectedComponentsWithStats((light & area).astype(np.uint8), connectivity=8)
    # The page between dark letters, or a light background, runs out to the edge of the area.
    open_labels = set(np.unique(labels[edge & light]).tolist())
    kernel = np.ones((2 * width + 1, 2 * width + 1), np.uint8)
    letters = np.zeros_like(light)
    for k in range(1, count):
        if k in open_labels or stats[k, 4] < (0.1 * lh) ** 2:
            continue
        x, y, w, h = (int(v) for v in stats[k, :4])
        x0, y0 = max(0, x - width - 1), max(0, y - width - 1)
        piece = labels[y0:y + h + width + 1, x0:x + w + width + 1] == k
        ring = (cv2.dilate(piece.astype(np.uint8), kernel) > 0) & ~light[y0:y + h + width + 1, x0:x + w + width + 1]
        if ring.any() and np.mean(gray[y0:y + h + width + 1, x0:x + w + width + 1][ring] < OUTLINE_DARK) >= OUTLINE_RING:
            letters[y0:y + h + width + 1, x0:x + w + width + 1] |= piece
    opened = np.isin(labels, sorted(open_labels)) & (labels > 0)
    in_open = _letters_in_open_halo(gray, area, light, opened, on_lines, lh, width)
    if area_only:  # the letters and their outline, grown like the outline itself
        grown = cv2.dilate((letters | in_open).astype(np.uint8), np.ones((4 * width + 1, 4 * width + 1), np.uint8)) > 0
        # The inside of a letter the area goes all around is the letter's too (Grand Blue 106 p27:
        # the white of an "O" met its dark middle in a soft grey edge and stayed as a blot).
        count, labels, stats, _ = cv2.connectedComponentsWithStats((~grown).astype(np.uint8), connectivity=4)
        h, w = grown.shape
        x, y, bw, bh = stats[:, 0], stats[:, 1], stats[:, 2], stats[:, 3]
        holes = (x > 0) & (y > 0) & (x + bw < w) & (y + bh < h) & (np.maximum(bw, bh) <= OUTLINE_HOLE * lh)
        holes[0] = False
        return grown | holes[labels]
    # The halo of dark letters that runs into a light tone is outlined lettering too (Grand Blue
    # 106 p27: a line box reaching the tone beside the speech left the closed pieces at 57%).
    lit = (light & on_lines).sum()
    if not lit or ((letters | in_open) & light & on_lines).sum() < OUTLINE_SHARE * lit:
        return False
    # Light letters over a light page are the holes of dark letters in a white bubble, not outlined lettering.
    around = area & ~(cv2.dilate(letters.astype(np.uint8), np.ones((4 * width + 1, 4 * width + 1), np.uint8)) > 0)
    return bool(around.any()) and float(light[around].mean()) < OUTLINE_AROUND


def _letters_in_open_halo(gray, area, light, opened, on_lines, lh, width):
    """Dark letters on the lines, with the halo right around them, whose light halo runs out
    into a light screentone (``opened``: the light pieces that reach the edge of the area).

    Grand Blue 106 p27: dark letters in a white halo ringed in black, over the hair.  Where the
    halo touched the hair's light screentone it was not a closed piece, and "THEY", "LIKE",
    "OTHER'S" and "CROTCH." stayed in English under the translation.
    """
    found = np.zeros_like(light)
    dark = area & (gray < OUTLINE_DARK)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(dark.astype(np.uint8), connectivity=8)
    kernel = np.ones((2 * width + 1, 2 * width + 1), np.uint8)

    def haloed(k):
        """The piece and the halo right around it, when the open halo encloses it; else None."""
        x, y, w, h = (int(v) for v in stats[k, :4])
        x0, y0 = max(0, x - width - 1), max(0, y - width - 1)
        window = (slice(y0, y + h + width + 1), slice(x0, x + w + width + 1))
        piece = labels[window] == k
        if on_lines[window][piece].mean() < 0.5:
            return None
        rim = (cv2.dilate(piece.astype(np.uint8), kernel) > 0) & ~piece
        if np.mean(light[window][rim]) < OUTLINE_RING or not opened[window][rim].any():
            return None
        return window, piece | (rim & light[window])

    marks = []
    for k in range(1, count):
        h, w = int(stats[k, cv2.CC_STAT_HEIGHT]), int(stats[k, cv2.CC_STAT_WIDTH])
        if h < OUTLINE_LETTER * lh:
            if stats[k, cv2.CC_STAT_AREA] >= (0.1 * lh) ** 2:
                marks.append(k)  # an apostrophe, a period: taken beside the letters, below
            continue
        if h > OUTLINE_TALL * lh or w > 2 * OUTLINE_TALL * lh:
            continue
        taken = haloed(k)
        if taken is not None:
            found[taken[0]] |= taken[1]
    # Marks on the rows of the letters taken, between them or right after them ("OTHER'S",
    # "CROTCH."); the dots of the screentone are smaller.
    reach = int(round(lh / 2))
    beside = cv2.dilate(found.astype(np.uint8), np.ones((1, 2 * reach + 1), np.uint8)) > 0
    for k in marks:
        taken = haloed(k)
        if taken is not None and beside[taken[0]][labels[taken[0]] == k].any():
            found[taken[0]] |= taken[1]
    return found


# Letter pixels enclosed by a flat background -----------------------------------

GLYPH_TOLERANCE = 40     # antialiased letter edges still differ this much from the interior
GLYPH_REACH = 1.5        # search window around the text, in line heights
GLYPH_NEAR = 0.8         # letters kept only this close to the text box, in line heights
CLEAN_MARK = 0.4         # a punctuation dot is smaller than this, in line heights (a lower-case letter is not)
DOT_ASPECT = 2           # and at most this much longer than wide (a hairline is longer)
DOT_SIZE = 5             # a dot thinner than a stroke is at most this big (px): small print is not punctuation
DOT_INK = 128            # and has ink darker than this (0-255): light screentone specks are not
ELLIPSIS_ALIKE = 2.0     # the dots of "..." differ in size by less than this factor
DOT_FILL = 0.5           # and fills this share of its box: a short diagonal stroke of hatching does not
DOT_CLEAR = 2            # and has no other dark ink this close (px), unlike a fragment of hatching
DOT_ROW = 0.6            # and another dot on its row this close, in line heights (the dots of "...")
DOT_CROWD = 4            # but at most this many dots that close: more is a field of screentone specks


def bubble_glyphs(image, box, line_height, near=GLYPH_NEAR, dots=False):
    """Pixels of letters around ``box``: holes in the flat interior that surrounds the text.

    The detector mask misses parts of bold italic lettering (TBATE new episode
    p12: the T of "THIS", the end of "HARD", the whole line "OF US.").  Inside a
    bubble, every letter is a hole in the flat interior, whatever the detector
    saw.  Returns a boolean mask of the image size, empty when the text does not
    sit on a flat background.  With ``dots``, small dots of punctuation are kept too
    (for the cleaning only: the line repair would stretch a line box to them).
    """
    h, w = image.shape[:2]
    out = np.zeros((h, w), bool)
    x0, y0, x1, y1 = (int(v) for v in box)
    lh = max(4.0, float(line_height))
    g = int(lh * GLYPH_REACH) + 4
    wx0, wy0, wx1, wy1 = max(0, x0 - g), max(0, y0 - g), min(w, x1 + g), min(h, y1 + g)
    window = image[wy0:wy1, wx0:wx1, :3].astype(int)
    if window.size == 0:
        return out
    # Interior colour: the most frequent colour around the text (bins of 24 levels).
    quant = window.reshape(-1, 3) // 24
    keys = quant[:, 0] * 10000 + quant[:, 1] * 100 + quant[:, 2]
    values, counts = np.unique(keys, return_counts=True)
    colour = np.median(window.reshape(-1, 3)[keys == values[counts.argmax()]], axis=0)
    flat = (np.abs(window - colour).max(axis=2) <= GLYPH_TOLERANCE).astype(np.uint8)
    # The interior: the largest flat component touching the text box.
    count, labels = cv2.connectedComponents(flat, connectivity=4)
    bx0, by0, bx1, by1 = x0 - wx0, y0 - wy0, x1 - wx0, y1 - wy0
    seeds = labels[by0:by1, bx0:bx1]
    seeds = seeds[seeds > 0]
    if seeds.size == 0:
        return out
    interior = labels == np.bincount(seeds).argmax()
    if interior[by0:by1, bx0:bx1].mean() < 0.35:
        return out
    # Holes: not interior and not reachable from the window border through non-interior pixels.
    outside = (~interior).astype(np.uint8)
    reach = np.zeros((outside.shape[0] + 2, outside.shape[1] + 2), np.uint8)
    reached = outside.copy()
    for y in range(outside.shape[0]):
        for x in (0, outside.shape[1] - 1):
            if reached[y, x] == 1:
                cv2.floodFill(reached, reach, (x, y), 2)
    for x in range(outside.shape[1]):
        for y in (0, outside.shape[0] - 1):
            if reached[y, x] == 1:
                cv2.floodFill(reached, reach, (x, y), 2)
    holes = reached == 1
    # Thin curves (the inner line of a double outline, TBATE new p5/p6) are holes
    # too, but not letters: long and almost empty inside their bounding box.
    # Letters have strokes; a hairline is at most a couple of pixels thick.
    count, labels, stats, _ = cv2.connectedComponentsWithStats(holes.astype(np.uint8), connectivity=8)
    depth = cv2.distanceTransform(holes.astype(np.uint8), cv2.DIST_L2, 3)
    thin = max(1.6, 0.05 * lh)
    shape_ok = np.zeros(count, bool)  # small, compact, filled and dark: shaped like a dot
    if dots:
        for label in range(1, count):
            bw, bh, area = stats[label, 2], stats[label, 3], stats[label, 4]
            shape_ok[label] = (max(bw, bh) < min(CLEAN_MARK * lh, DOT_SIZE + 1) and max(bw, bh) <= DOT_ASPECT * min(bw, bh)
                               and area >= DOT_FILL * bw * bh)
        # Ink that does not count against a dot: the letters (thick holes) and the other dots.
        thick = np.zeros(count, bool)
        thick[np.unique(labels[depth >= thin])] = True
        stray = (window.min(axis=2) < DOT_INK) & ~(thick | shape_ok)[labels]
        inked = np.zeros(count, bool)
        inked[np.unique(labels[window.min(axis=2) < DOT_INK])] = True
        marks = [k for k in range(1, count) if shape_ok[k] and inked[k]]
        centres = {k: (stats[k, 0] + stats[k, 2] / 2, stats[k, 1] + stats[k, 3] / 2) for k in marks}
        reach = DOT_ROW * lh

    def in_a_row(label):
        # The dots of "..." sit side by side on one row; a lone speck, a dot of a dashed line of
        # the drawing (in a column) or a field of screentone specks around the text is not one.
        cx, cy = centres[label]
        near = [k for k in marks if k != label and abs(centres[k][0] - cx) <= reach and abs(centres[k][1] - cy) <= reach]
        row = [k for k in near if abs(centres[k][1] - cy) <= DOT_SIZE / 2]
        column = [k for k in near if abs(centres[k][0] - cx) <= DOT_SIZE / 2 and k not in row]
        return bool(row) and not column and len(near) <= DOT_CROWD

    def alone(label):
        # A dot sits alone on the flat interior, beside letters or other dots; a fragment of
        # hatching or the end of a speed line has more ink of the drawing right next to it.
        x, y, bw, bh = (int(v) for v in stats[label, :4])
        ya, yb, xa, xb = max(0, y - DOT_CLEAR), y + bh + DOT_CLEAR + 1, max(0, x - DOT_CLEAR), x + bw + DOT_CLEAR + 1
        return not stray[ya:yb, xa:xb].any()

    for label in range(1, count):
        bw, bh, area = stats[label, 2], stats[label, 3], stats[label, 4]
        part = labels == label
        # A dot of punctuation is as thin, but compact: the dots of "..." stayed on the page (One Piece 1161 p4).
        dot = shape_ok[label] and window[part].min() < DOT_INK and alone(label) and in_a_row(label)
        if (depth[part].max() < thin and not dot) or (max(bw, bh) > 1.5 * lh and area < 0.12 * bw * bh):
            holes[part] = False
    near = int(lh * near)
    keep = np.zeros_like(holes)
    keep[max(0, by0 - near):by1 + near, max(0, bx0 - near):bx1 + near] = True
    out[wy0:wy1, wx0:wx1] = holes & keep
    return out


def glyphs_to_clean(image, box, line_height):
    """Letters around a text box to add to the cleaning mask, grown like the detector's own mask.

    Grown by about a quarter of the line height: with a thin margin the cleaner left a
    grey ghost of the anti-aliased letter edges (TBATE new episode p12, "OF US.").  The
    growth stays near the text box, never reaching the bubble outline, but a letter of the
    box (its centre inside) that the margin cuts is taken whole, and so are the dots of
    punctuation that follow the line or sit on the row under it: the dots of "..." past the box stayed as a grey
    smudge (Grand Blue 102 p42/p20).  A word past the box, or another line, is never
    taken: it was not read, and erasing it would lose the speech.
    """
    h, w = image.shape[:2]
    lh = max(4.0, float(line_height))
    glyphs = bubble_glyphs(image, box, lh, near=NEAR_LINES, dots=True)
    if not glyphs.any():
        return glyphs
    size = max(5, int(round(lh * 0.25)) | 1)
    x0, y0, x1, y1 = (int(v) for v in box)
    limit = np.zeros((h, w), bool)
    limit[max(0, y0 - size):min(h, y1 + size), max(0, x0 - size):min(w, x1 + size)] = True
    count, labels, stats, _ = cv2.connectedComponentsWithStats(glyphs.astype(np.uint8), connectivity=8)
    def belongs(label, near_taken, grow=False):
        gx, gy, gw, gh = (int(v) for v in stats[label, :4])
        mark = gh < CLEAN_MARK * lh and gw < CLEAN_MARK * lh
        if near_taken and y0 <= gy + gh / 2 <= y1 and (mark or (not grow and x0 <= gx + gw / 2 <= x1)):
            return True  # a letter of the box the margin cuts, or a dot of punctuation within a letter gap
        # A dot of punctuation on the row just under or over the text ("SORRY / ...", "... / FIELD / ...").
        return mark and (0 <= gy - y1 <= lh or 0 <= y0 - gy - gh <= lh) and x0 <= gx and gx + gw <= x1
    box_limit = limit.copy()
    queue = [k for k in set(np.unique(labels[limit & glyphs]).tolist()) - {0} if belongs(k, True)]
    rows = [k for k in range(1, count) if k not in queue and belongs(k, False)]
    for side in ([k for k in rows if stats[k, 1] >= y1], [k for k in rows if stats[k, 1] < y1]):
        if not side:
            continue
        # Only a row of dots alone: a letter on the same row makes it a line of text that was not read.
        # For a true "..." (three or more alike dots in a row) a letter farther than a line height
        # is another block (the next column of a caption, One Piece 1161 p4), not a word of its row.
        r0, r1 = min(stats[k, 1] for k in side), max(stats[k, 1] + stats[k, 3] for k in side)
        c0, c1 = min(stats[k, 0] for k in side), max(stats[k, 0] + stats[k, 2] for k in side)
        sizes = [max(stats[k, 2], stats[k, 3]) for k in side]
        middles = [stats[k, 1] + stats[k, 3] / 2 for k in side]
        ellipsis = len(side) >= 3 and max(sizes) <= ELLIPSIS_ALIKE * min(sizes) and np.ptp(middles) <= max(sizes)
        reach = lh if ellipsis else float("inf")
        if not any(stats[k, 1] < r1 and stats[k, 1] + stats[k, 3] > r0 and k not in side and k not in queue
                   and stats[k, 0] < c1 + reach and stats[k, 0] + stats[k, 2] > c0 - reach
                   for k in range(1, count)):
            queue += side
    taken = set(queue)
    while queue:
        k = queue.pop()
        gx, gy, gw, gh = (int(v) for v in stats[k, :4])
        limit[max(0, gy - size):min(h, gy + gh + size), max(0, gx - size):min(w, gx + gw + size)] = True
        for label in set(np.unique(labels[limit & glyphs]).tolist()) - taken - {0}:
            if belongs(label, True, grow=True):
                taken.add(label)
                queue.append(label)
    kernel = np.ones((size, size), np.uint8)
    whole = cv2.dilate(np.isin(labels, list(taken)).astype(np.uint8), kernel) > 0
    # Letters of the lines above and below: only what reaches into the box margin, as before.
    return (whole & limit) | ((cv2.dilate(glyphs.astype(np.uint8), kernel) > 0) & box_limit)


def drawn_marks(image, boxes):
    """Pixels of the drawings inside ``boxes``, line boxes the OCR read as one letter repeated.

    A symbol drawn under the speech (an anger vein, a broken heart: One Piece 1161 p16) gets
    a line box from the detector mask, and the OCR reads it as "JJJJ".  It is not text: the
    mask of the line above still covered its top, and the cleaner smeared the rest over the
    bubble.  Returns the ink inside the bubble whose centre falls in one of the boxes, grown
    by a pixel, to be left out of the cleaning mask whole.
    """
    h, w = image.shape[:2]
    keep = np.zeros((h, w), bool)
    for x0, y0, x1, y1 in boxes:
        glyphs = bubble_glyphs(image, (x0, y0, x1, y1), max(4.0, float(y1 - y0)))
        count, labels, stats, centres = cv2.connectedComponentsWithStats(glyphs.astype(np.uint8), connectivity=8)
        for label in range(1, count):
            cx, cy = centres[label]
            if x0 <= cx <= x1 and y0 <= cy <= y1:
                keep |= labels == label
    if keep.any():
        keep = cv2.dilate(keep.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
    return keep


SYMBOL_GAP = 0.8    # blank between a drawn symbol and the first letter of its line, in letter heights
SYMBOL_TALL = 0.8   # the symbol is at least this many letter heights tall (dots and commas are not)
SYMBOL_FILL = 0.5   # each of its strokes fills less than this share of its box: curves, not a letter's bar
SYMBOL_DOT = 0.3    # and none is a dot this small (letter heights): "...?" is punctuation
SYMBOL_INK = 110    # ink darker than this (0-255 grey)
SYMBOL_TALLEST = 0.75  # the letter height is read from pieces at least this share of the second tallest
SYMBOL_LETTER = 0.3  # the line's letters are within this share of the usual letter height
SYMBOL_BAND = 0.25  # a letter starts and ends within this many letter heights of the line's row; a symbol's strokes do not
SYMBOL_JOIN = 0.3   # a stroke this close to the symbol (letter heights) and outside every line box joins it


def letter_height(image, lines):
    """Height of the original letters on ``lines`` (px), or None when no line holds three pieces of ink.

    A line box is a few pixels taller than its capitals, and by how much varies (Manga teste
    p13: capitals of 15 px in boxes of 21; p10: 14 in 22).  Per line, the median height of the pieces at least
    SYMBOL_TALLEST of the second tallest (dots and commas do not set it), as line_symbols reads it.
    The lettering aims at it for a speech with a halo over the drawing, and the diagnostics report it.
    """
    gray = cv2.cvtColor(np.asarray(image), cv2.COLOR_RGB2GRAY) if np.asarray(image).ndim == 3 else np.asarray(image)
    count, labels, stats, centres = cv2.connectedComponentsWithStats((gray < SYMBOL_INK).astype(np.uint8), connectivity=8)
    heights = []
    for quad in [] if lines is None else lines:
        x0, y0, x1, y1 = _box(quad)
        inside = [k for k in range(1, count) if stats[k, cv2.CC_STAT_AREA] >= 4
                  and x0 <= centres[k][0] <= x1 and y0 <= centres[k][1] <= y1
                  and stats[k, cv2.CC_STAT_WIDTH] < x1 - x0 + 1]
        if len(inside) < 3:
            continue
        tall = sorted(stats[k, cv2.CC_STAT_HEIGHT] for k in inside)[-2]
        heights.append(float(np.median([stats[k, cv2.CC_STAT_HEIGHT] for k in inside
                                        if stats[k, cv2.CC_STAT_HEIGHT] >= SYMBOL_TALLEST * tall])))
    return float(np.median(heights)) if heights else None


# Light letters on a dark ground (a shout in a blot of ink, a black caption): measured before the
# cleaning takes them, for the lettering (Manhwa teste p3, p10, p20, p62, p69).
DARK_GROUND = 90     # median grey (0-255) around the lines at most: a dark ground
DARK_LIGHTER = 100   # the letters are this much lighter (grey) than the ground...
DARK_LETTERS = 0.08  # ...on at least this share of the line boxes
DARK_RING = 0.8      # this share of the ring around the lines is dark (no bubble paper half in it)


def light_on_dark(image, lines):
    """{"letters", "fg", "ground"} of light letters on a dark ground around ``lines``, or None.

    ``letters`` is the height of their capitals (px; letter_height reads dark ink and measured the
    gaps of the halftone, 7 px for 30), ``fg`` their colour and ``ground`` the colour around them.
    """
    quads = [np.asarray(q, np.float32).reshape(4, 2) for q in ([] if lines is None else lines)]
    img = np.asarray(image)
    if not quads or img.ndim != 3:
        return None
    img = np.ascontiguousarray(img[:, :, :3])
    h, w = img.shape[:2]
    line_height = float(np.median([np.ptp(q[:, 1]) for q in quads]))
    if line_height < 4:
        return None
    inked = np.zeros((h, w), np.uint8)
    for q in quads:
        cv2.fillPoly(inked, [np.round(q).astype(np.int32)], 1)
    pad = max(3, int(round(line_height / 2)))
    ring = (cv2.dilate(inked, np.ones((2 * pad + 1, 2 * pad + 1), np.uint8)) > 0) & (inked == 0)
    if ring.sum() < 4 * pad:
        return None
    gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY).astype(int)
    ground = float(np.median(gray[ring]))
    if ground > DARK_GROUND or np.mean(gray[ring] < ground + DARK_LIGHTER / 2) < DARK_RING:
        return None
    light = (inked > 0) & (gray >= ground + DARK_LIGHTER)
    if light.sum() < DARK_LETTERS * (inked > 0).sum():
        return None
    letters = letter_height(np.where(light, 0, 255).astype(np.uint8), quads)
    if not letters:
        return None
    core = light & (gray >= np.median(gray[light]))  # the inside of the strokes, not their soft edge
    return {"letters": letters, "fg": tuple(int(c) for c in np.median(img[core], axis=0)),
            "ground": tuple(int(c) for c in np.median(img[ring], axis=0))}


# A system window of a game webtoon (status, skill, quest): light letters on a vivid colour,
# translucent (the drawing shows through it, its light changes across it), in a frame of light
# straight lines.  Its margin fits no flat plane, so it read as art and stayed in English, or,
# on white paper, as a bubble with no outline, lettered by the engine past the frame (Manhwa
# teste p36-p64).
WINDOW_SATURATION = 120   # median saturation (0-255) around the letters: a vivid colour
WINDOW_HUE = 12           # hue distance (OpenCV 0-180) still counted as the window's own colour...
WINDOW_HUE_SHARE = 0.8    # ...on this share of the margin of the lines, the drawing showing through
WINDOW_LIGHTER = 60       # the letters (and the frame) are this much lighter (grey) than the window...
WINDOW_LETTERS = 0.05     # ...the letters on at least this share of the line boxes
WINDOW_FRAME_LIGHT = 190  # a pixel of the frame is at least this light (grey)...
WINDOW_FRAME_LIGHTER = 40 # ...and this much lighter than the window (a light, translucent window over
                          # paper has its frame about 50 above it: Manhwa teste p73, p95)
WINDOW_FRAME_SHARE = 0.6  # share of a row (a column) along the text that is frame: a long straight line
WINDOW_FRAME_REACH = 6.0  # the frame is searched this many line heights from the text
WINDOW_FRAME_THIN = 0.35  # the light line of the frame is at most this thick (line heights; 1-9 px drawn)...
WINDOW_FRAME_PAST = 3     # ...and the rows (px) right past it...
WINDOW_FRAME_BEYOND = 30  # ...still have this median saturation (0-255): the window's edge, not paper
# Sides of the frame that may be missing: a window over the dark panel under it has a dim frame on
# that side (Manhwa teste p95, p97: the bottom line ran over the panel and the window stayed in
# English).  The lost side is put as far from the text as the opposite one; windows centre their text.
WINDOW_LOST_SIDES = 1


def system_window(image, lines):
    """The system window around ``lines``: {"rect", "fg", "body", "letters"}, or None.

    ``rect`` is the inside of the frame (x0, y0, x1, y1, inclusive), ``fg`` the colour of the
    letters, ``body`` the colour of the window around them and ``letters`` the height of their
    capitals (px).  A window needs all of it: a vivid colour of one hue around the lines,
    letters lighter than it and a thin light straight line on each of the four sides of the text,
    with colour past it.
    """
    quads = [np.asarray(q, np.float32).reshape(4, 2) for q in ([] if lines is None else lines)]
    img = np.asarray(image)
    if not quads or img.ndim != 3:
        return None
    img = np.ascontiguousarray(img[:, :, :3])
    h, w = img.shape[:2]
    line_height = float(np.median([np.ptp(q[:, 1]) for q in quads]))
    if line_height < 4:
        return None
    x0 = int(np.clip(np.floor(min(q[:, 0].min() for q in quads)), 0, w - 1))
    y0 = int(np.clip(np.floor(min(q[:, 1].min() for q in quads)), 0, h - 1))
    x1 = int(np.clip(np.ceil(max(q[:, 0].max() for q in quads)), 0, w - 1))
    y1 = int(np.clip(np.ceil(max(q[:, 1].max() for q in quads)), 0, h - 1))
    inked = np.zeros((h, w), np.uint8)
    for q in quads:
        cv2.fillPoly(inked, [np.round(q).astype(np.int32)], 1)
    pad = max(3, int(round(line_height / 2)))
    ring = (cv2.dilate(inked, np.ones((2 * pad + 1, 2 * pad + 1), np.uint8)) > 0) & (inked == 0)
    if ring.sum() < 4 * pad:
        return None
    hsv = cv2.cvtColor(img, cv2.COLOR_RGB2HSV)
    saturation = hsv[..., 1][ring].astype(int)
    if np.median(saturation) < WINDOW_SATURATION:
        return None
    hue = hsv[..., 0][ring].astype(float)
    vivid = saturation >= WINDOW_SATURATION
    angle = hue[vivid] * np.pi / 90  # the hue circle (0-180): a red window is near both ends
    own = (np.degrees(np.arctan2(np.sin(angle).mean(), np.cos(angle).mean())) / 2) % 180
    distance = np.abs(hue - own)
    distance = np.minimum(distance, 180 - distance)
    if np.mean((distance <= WINDOW_HUE) & (saturation >= WINDOW_SATURATION / 2)) < WINDOW_HUE_SHARE:
        return None
    gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY).astype(int)
    ground = float(np.median(gray[ring]))
    light = (inked > 0) & (gray >= ground + WINDOW_LIGHTER)
    if light.sum() < WINDOW_LETTERS * (inked > 0).sum():
        return None
    # The frame: on each side the first row (column) along the text that is light almost all the way,
    # a thin line with colour past it.  A vivid caption box or bubble on paper has the paper there,
    # light all the way out.
    frame = gray >= max(WINDOW_FRAME_LIGHT, ground + WINDOW_FRAME_LIGHTER)
    vivid_map = hsv[..., 1].astype(int)
    reach = int(round(WINDOW_FRAME_REACH * line_height))
    thin = max(2, int(round(WINDOW_FRAME_THIN * line_height)))
    far = reach + thin + WINDOW_FRAME_PAST

    def first(lit, colour):
        """Rows of ``lit`` and ``colour`` run outward from the text."""
        profile = lit.mean(axis=1)
        hits = np.nonzero(profile[:reach] >= WINDOW_FRAME_SHARE)[0]
        if not len(hits):
            return None
        end = int(hits[0])
        while end < len(profile) and profile[end] >= WINDOW_FRAME_SHARE:
            end += 1
        past = colour[end:end + WINDOW_FRAME_PAST]
        if end - hits[0] > thin or len(past) < WINDOW_FRAME_PAST or np.median(past) < WINDOW_FRAME_BEYOND:
            return None
        return int(hits[0]) + 1
    above, below = slice(max(0, y0 - far), y0), slice(y1 + 1, y1 + 1 + far)
    before, after = slice(max(0, x0 - far), x0), slice(x1 + 1, x1 + 1 + far)
    across, along = slice(x0, x1 + 1), slice(y0, y1 + 1)
    top = first(frame[above, across][::-1], vivid_map[above, across][::-1])
    bottom = first(frame[below, across], vivid_map[below, across])
    left = first(frame[along, before][:, ::-1].T, vivid_map[along, before][:, ::-1].T)
    right = first(frame[along, after].T, vivid_map[along, after].T)
    sides = [top, bottom, left, right]
    lost = [k for k, side in enumerate(sides) if side is None]
    if len(lost) > WINDOW_LOST_SIDES:
        return None
    for k in lost:
        sides[k] = sides[k ^ 1]  # top <-> bottom, left <-> right
    top, bottom, left, right = sides
    core = light & (gray >= np.median(gray[light]))  # the inside of the strokes, not their soft edge
    letters = letter_height(np.where(light, 0, 255).astype(np.uint8), quads)
    return {"rect": (x0 - left + 1, y0 - top + 1, x1 + right - 1, y1 + bottom - 1),
            "fg": tuple(int(c) for c in np.median(img[core], axis=0)),
            "body": tuple(int(c) for c in np.median(img[ring], axis=0)),
            "letters": letters if letters else line_height}


# A system window drawn tilted in the panel: its frame runs across the rows and columns it is looked
# for in, and it stayed in English (Manhwa teste p73).  The lines carry the tilt; the window is looked
# for with the text turned straight, and lettered there (engine_compat turns the letters back).
WINDOW_TILT_MIN = 3.0    # degrees: lines tilted less than this are straight (system_window finds the window)
WINDOW_TILT_MAX = 30.0   # degrees: more than this is no window lettered across
WINDOW_TILT_SEARCH = 2.0 # degrees: the frame is looked for this far around the tilt of the lines (they
                         # are read about a degree off it; over 400 px that is 7 px)...
WINDOW_TILT_STEP = 0.5   # ...in steps of this many degrees


def line_tilt(lines):
    """Median tilt of the text lines (degrees, image y down: negative rises to the right), or None."""
    angles = []
    for q in ([] if lines is None else lines):
        q = np.asarray(q, np.float32).reshape(4, 2)
        (x0, y0), (x1, y1) = q[0], q[1]
        if x1 - x0 > 0:
            angles.append(np.degrees(np.arctan2(y1 - y0, x1 - x0)))
    return float(np.median(angles)) if angles else None


def tilted_window(image, lines):
    """system_window of tilted ``lines``, found with the text turned straight, or None.

    Besides the keys of system_window (in the straight frame), ``angle`` is the tilt, ``matrix``
    turns the page straight (2x3, cv2.warpAffine), ``inverse`` turns it back and ``poly`` is the
    inside of the frame on the page (4 corners).
    """
    quads = [np.asarray(q, np.float32).reshape(4, 2) for q in ([] if lines is None else lines)]
    img = np.asarray(image)
    if not quads or img.ndim != 3:
        return None
    angle = line_tilt(quads)
    if angle is None or not WINDOW_TILT_MIN <= abs(angle) <= WINDOW_TILT_MAX:
        return None
    img = np.ascontiguousarray(img[:, :, :3])
    h, w = img.shape[:2]
    centre = np.concatenate(quads).mean(axis=0)
    steps = int(round(WINDOW_TILT_SEARCH / WINDOW_TILT_STEP))
    for k in [0] + [sign * j for j in range(1, steps + 1) for sign in (-1, 1)]:
        tried = angle + k * WINDOW_TILT_STEP
        matrix = cv2.getRotationMatrix2D((float(centre[0]), float(centre[1])), tried, 1.0)
        straight = cv2.warpAffine(img, matrix, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        turned = [cv2.transform(q.reshape(-1, 1, 2), matrix).reshape(4, 2) for q in quads]
        window = system_window(straight, turned)
        if window is not None:
            angle = tried
            break
    else:
        return None
    inverse = cv2.invertAffineTransform(matrix)
    rx0, ry0, rx1, ry1 = window["rect"]
    corners = np.float32([[rx0, ry0], [rx1, ry0], [rx1, ry1], [rx0, ry1]]).reshape(-1, 1, 2)
    window.update(angle=angle, matrix=matrix, inverse=inverse,
                  poly=cv2.transform(corners, inverse).reshape(4, 2).tolist())
    return window


# A system message lettered on a whole panel of one tint (a glitch effect, a glowing screen):
# light letters, no light frame of a window, the panel closed by its dark border on the paper.
# Its margin fits no flat plane, so it stayed in English (Manhwa teste p25, p26).  A panel with a
# drawing in it has many hues; a sky with no border, or a grey panel, is no card.
CARD_SATURATION = 100    # median saturation (0-255) around the letters: a tint, dimmer than a window's
CARD_BORDER_DARK = 45    # grey: the dark line of the panel border...
CARD_BORDER_THICK = 12   # ...at most this thick (px)...
CARD_PAPER = 200         # ...with the paper of the page (grey) right past it...
CARD_PAPER_GAP = 4       # ...within this many px
CARD_SIDES = 3           # sides closed by the border; the last one may run off the image (the next slice)
CARD_HUE_SHARE = 0.85    # share of the panel, letters aside, in the tint around the letters


def _panel_border(profile):
    """Offset of the first dark line followed by paper along ``profile`` (grey, outward), or None."""
    n = len(profile)
    for d in range(n):
        if profile[d] > CARD_BORDER_DARK:
            continue
        end = d
        while end < n and profile[end] <= CARD_BORDER_DARK and end - d < CARD_BORDER_THICK:
            end += 1
        if np.any(profile[end:end + CARD_PAPER_GAP] >= CARD_PAPER):
            return d
    return None


def system_card(image, lines):
    """The panel of one tint around ``lines``: {"rect", "fg", "body", "letters"} as system_window, or None.

    ``rect`` is the inside of the panel border.  A card needs light letters on a vivid tint, the
    dark border of the panel on three sides at least (the last one may be the end of the image)
    and the whole panel, but its letters, in that tint.
    """
    quads = [np.asarray(q, np.float32).reshape(4, 2) for q in ([] if lines is None else lines)]
    img = np.asarray(image)
    if not quads or img.ndim != 3:
        return None
    img = np.ascontiguousarray(img[:, :, :3])
    h, w = img.shape[:2]
    line_height = float(np.median([np.ptp(q[:, 1]) for q in quads]))
    if line_height < 4:
        return None
    x0 = int(np.clip(np.floor(min(q[:, 0].min() for q in quads)), 0, w - 1))
    y0 = int(np.clip(np.floor(min(q[:, 1].min() for q in quads)), 0, h - 1))
    x1 = int(np.clip(np.ceil(max(q[:, 0].max() for q in quads)), 0, w - 1))
    y1 = int(np.clip(np.ceil(max(q[:, 1].max() for q in quads)), 0, h - 1))
    inked = np.zeros((h, w), np.uint8)
    for q in quads:
        cv2.fillPoly(inked, [np.round(q).astype(np.int32)], 1)
    pad = max(3, int(round(line_height / 2)))
    ring = (cv2.dilate(inked, np.ones((2 * pad + 1, 2 * pad + 1), np.uint8)) > 0) & (inked == 0)
    if ring.sum() < 4 * pad:
        return None
    hsv = cv2.cvtColor(img, cv2.COLOR_RGB2HSV)
    saturation, hue = hsv[..., 1].astype(int), hsv[..., 0].astype(float)
    if np.median(saturation[ring]) < CARD_SATURATION:
        return None
    angle = hue[ring][saturation[ring] >= CARD_SATURATION] * np.pi / 90  # the hue circle (0-180)
    own = (np.degrees(np.arctan2(np.sin(angle).mean(), np.cos(angle).mean())) / 2) % 180
    gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY).astype(int)
    ground = float(np.median(gray[ring]))
    light = (inked > 0) & (gray >= ground + WINDOW_LIGHTER)
    if light.sum() < WINDOW_LETTERS * (inked > 0).sum():
        return None
    g = gray.astype(float)
    sides = [_panel_border(np.median(g[:y0, x0:x1 + 1], axis=1)[::-1]),
             _panel_border(np.median(g[y1 + 1:, x0:x1 + 1], axis=1)),
             _panel_border(np.median(g[y0:y1 + 1, :x0], axis=0)[::-1]),
             _panel_border(np.median(g[y0:y1 + 1, x1 + 1:], axis=0))]
    if sum(side is not None for side in sides) < CARD_SIDES:
        return None
    top, bottom, left, right = (side if side is not None else edge
                                for side, edge in zip(sides, (y0, h - 1 - y1, x0, w - 1 - x1)))
    rx0, ry0, rx1, ry1 = x0 - left, y0 - top, x1 + right, y1 + bottom
    glyphs = cv2.dilate(((gray >= ground + WINDOW_LIGHTER) | (inked > 0)).astype(np.uint8),
                        np.ones((5, 5), np.uint8)) > 0
    panel = ~glyphs[ry0:ry1 + 1, rx0:rx1 + 1]
    distance = np.abs(hue[ry0:ry1 + 1, rx0:rx1 + 1][panel] - own)
    distance = np.minimum(distance, 180 - distance)
    tinted = (distance <= WINDOW_HUE) & (saturation[ry0:ry1 + 1, rx0:rx1 + 1][panel] >= CARD_SATURATION / 2)
    if not tinted.size or np.mean(tinted) < CARD_HUE_SHARE:
        return None
    core = light & (gray >= np.median(gray[light]))  # the inside of the strokes, not their soft edge
    letters = letter_height(np.where(light, 0, 255).astype(np.uint8), quads)
    return {"rect": (rx0, ry0, rx1, ry1),
            "fg": tuple(int(c) for c in np.median(img[core], axis=0)),
            "body": tuple(int(c) for c in np.median(img[ring], axis=0)),
            "letters": letters if letters else line_height}


# The letters of a window glow: their light runs past the cleaning mask and stayed as a smear
# (Manhwa teste p25: the tip of an italic "J", which also narrowed the room of the translation).
WINDOW_GLOW = 30          # grey: a pixel this much lighter than the window is light of its letters...
WINDOW_GLOW_REACH = 0.5   # ...when it touches them, up to this far from the lines (capital heights)
# Light letters in a black bubble glow too, dimmer (Manhwa teste p30, p36: a brown smear of the old
# lines under the translation).  The paper past the bubble and its light outline are no glow.
BUBBLE_GLOW = 5           # grey: a pixel this much lighter than the black ground is glow (it fades
                          # out 10-12 px from the letters; a faint rest is spread back by the inpainting)
BUBBLE_GLOW_GROW = 2      # px added around the glow found, for its faintest edge
GLOW_PAPER = 235          # grey: paper, or the light outline of the bubble, kept with a margin of...
GLOW_PAPER_MARGIN = 3     # ...this many px (its soft edge)


def _glow(image, mask, lines, ground, lighter, letters, inside=None, paper=False, grow=1):
    """Light ``lighter`` above ``ground`` (grey) near ``lines`` that touches the masked letters (bool)."""
    img = np.ascontiguousarray(np.asarray(image)[:, :, :3])
    h, w = img.shape[:2]
    extra = np.zeros((h, w), bool)
    quads = [np.asarray(q, np.float32).reshape(4, 2) for q in ([] if lines is None else lines)]
    if not quads:
        return extra
    gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY).astype(int)
    reach = max(2, int(round(WINDOW_GLOW_REACH * float(letters or 0))))
    near = cv2.dilate(_line_mask(img.shape, quads), np.ones((2 * reach + 1, 2 * reach + 1), np.uint8)) > 0
    masked = (np.asarray(mask) > 0) & near
    if not masked.any():
        return extra
    if inside is None:
        inside = np.ones((h, w), bool)
    if paper:  # light away from the letters (their own light, a step past the mask, is no paper)
        margin = 2 * GLOW_PAPER_MARGIN + 1
        kernel = np.ones((margin, margin), np.uint8)
        page = (gray >= GLOW_PAPER) & ~(cv2.dilate(masked.astype(np.uint8), kernel) > 0)
        inside = inside & ~(cv2.dilate(page.astype(np.uint8), kernel) > 0)
    light = (gray >= ground + lighter) & near & inside & ~masked
    count, labels = cv2.connectedComponents(light.astype(np.uint8), connectivity=8)
    if count <= 1:
        return extra
    touching = cv2.dilate(masked.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
    keep = np.unique(labels[touching & light])
    extra = np.isin(labels, keep[keep > 0])
    return cv2.dilate(extra.astype(np.uint8), np.ones((2 * grow + 1, 2 * grow + 1), np.uint8)).astype(bool) & inside & ~masked


def window_glow(image, mask, window, lines):
    """The glow of the letters of ``window`` the cleaning ``mask`` misses (bool, image-sized).

    Only light inside the frame, near the text ``lines`` (quads), that touches the masked letters:
    the buttons in a corner (even with the mask on them), a sound effect over the window and the
    frame itself stay.
    """
    h, w = np.asarray(image).shape[:2]
    inside = np.zeros((h, w), bool)
    if window.get("poly") is not None:  # a tilted window (tilted_window): the inside of its turned frame
        poly = np.round(np.asarray(window["poly"], np.float32)).astype(np.int32).reshape(-1, 1, 2)
        filled = np.zeros((h, w), np.uint8)
        cv2.fillPoly(filled, [poly], 1)
        inside = filled > 0
    else:
        rx0, ry0, rx1, ry1 = (int(v) for v in window["rect"])
        rx0, ry0, rx1, ry1 = max(0, rx0), max(0, ry0), min(w - 1, rx1), min(h - 1, ry1)
        if rx1 <= rx0 or ry1 <= ry0:
            return inside
        inside[ry0:ry1 + 1, rx0:rx1 + 1] = True
    body = float(np.dot(np.asarray(window["body"], float), (0.299, 0.587, 0.114)))
    return _glow(image, mask, lines, body, WINDOW_GLOW, window.get("letters"), inside)


def bubble_glow(image, mask, lines, ground, letters):
    """The glow of light letters on the dark ``ground`` (RGB) of a bubble the cleaning ``mask`` misses.

    ``letters`` is the height of their capitals (px).  The paper and the outline of the bubble stay.
    """
    grey = float(np.dot(np.asarray(ground, float), (0.299, 0.587, 0.114)))
    return _glow(image, mask, lines, grey, BUBBLE_GLOW, letters, paper=True, grow=BUBBLE_GLOW_GROW)


def page_window_brackets(translations, sources, windows):
    """The [ ] of the system windows of a page, also on a window the OCR read without them.

    Windows of one game come all in brackets; the OCR loses them now and then (Manhwa teste p95:
    one window of two came out without).  Only when another window of the page was read with both.
    """
    def bracketed(text):
        text = str(text or "").strip()
        return text.startswith("[") and text.endswith("]")
    if not any(w and bracketed(s) for w, s in zip(windows, sources)):
        return list(translations)
    out = []
    for text, source, window in zip(translations, sources, windows):
        if (window and isinstance(text, str) and text.strip() and not re.search(r"[\[\]]", text)
                and not re.search(r"[\[\]]", str(source or "")) and not has_cjk(text)):
            text = f"[{text.strip()}]"
        out.append(text)
    return out


def square_brackets(translation, source, window=False):
    """``translation`` with the [ ] of ``source``.

    The engine writes [ ] as 【 】, and a source wholly in brackets (a system window) came back
    from the AI without them (Manhwa teste p50).  In a ``window`` with no CJK in the source, 【 】
    are always its [ ]: the OCR may miss the brackets of the window, and the lettering of a window
    skips text with 【 】 (the engine drew it in Arial past the frame, Manhwa teste p98).
    """
    if not isinstance(translation, str):
        return translation
    if window and not has_cjk(source or ""):
        translation = translation.replace("【", "[").replace("】", "]")
    if not re.search(r"[\[\]]", source or ""):
        return translation
    translation = translation.replace("【", "[").replace("】", "]")
    source = source.strip()
    if source.startswith("[") and source.endswith("]") and translation.strip() and not re.search(r"[\[\]]", translation):
        translation = f"[{translation.strip()}]"
    return translation


def line_symbols(image, lines):
    """Pixels of a symbol drawn at the end of a line of speech, to be left out of the cleaning.

    One Piece 1161 p8 and 1153 p6: an anger vein beside "HIM?!" and "GO" got into the
    detector's line box and was cleaned with the letters.  A group of two or more curved
    strokes at one end of a line, apart from its letters by a blank of ``SYMBOL_GAP``
    letter heights and at least ``SYMBOL_TALL`` of them tall, is a drawing.  Returns the
    pixels of those strokes, grown by two pixels.
    """
    gray = cv2.cvtColor(np.asarray(image), cv2.COLOR_RGB2GRAY) if np.asarray(image).ndim == 3 else np.asarray(image)
    h, w = gray.shape[:2]
    keep = np.zeros((h, w), bool)
    count, labels, stats, centres = cv2.connectedComponentsWithStats((gray < SYMBOL_INK).astype(np.uint8), connectivity=8)
    boxes = [_box(quad) for quad in ([] if lines is None else lines)]

    def owner(k):
        # Manga teste 2 p7: one line box reached over the "LL" of the next bubble's "I'LL", a line
        # of its own a little higher; off the row of the wide line, they were kept as a drawing.
        # A piece inside two line boxes belongs to the one whose middle is nearest.
        cx, cy = centres[k]
        holding = [b for b in boxes if b[0] <= cx <= b[2] and b[1] <= cy <= b[3]]
        return min(holding, key=lambda b: abs((b[1] + b[3]) / 2 - cy)) if holding else None

    for quad in [] if lines is None else lines:
        x0, y0, x1, y1 = _box(quad)
        inside = [k for k in range(1, count) if stats[k, cv2.CC_STAT_AREA] >= 4
                  and x0 <= centres[k][0] <= x1 and y0 <= centres[k][1] <= y1
                  and owner(k) == (x0, y0, x1, y1)
                  and stats[k, cv2.CC_STAT_WIDTH] < x1 - x0 + 1]  # not the bubble outline running past the line
        if len(inside) < 3:
            continue
        tall = sorted(stats[k, cv2.CC_STAT_HEIGHT] for k in inside)[-2]  # one tall stroke of a drawing does not set it
        height = float(np.median([stats[k, cv2.CC_STAT_HEIGHT] for k in inside
                                  if stats[k, cv2.CC_STAT_HEIGHT] >= SYMBOL_TALLEST * tall]))  # dots do not set it
        inside.sort(key=lambda k: stats[k, cv2.CC_STAT_LEFT])
        found = []
        for end in (inside, inside[::-1]):
            group, rest = [end[0]], end[1:]
            while rest and _x_gap(stats, group, rest[0]) < SYMBOL_GAP * height:
                group.append(rest.pop(0))
            if not rest or len(group) < 2 or len(group) > len(rest):
                continue
            if _x_gap(stats, group, rest[0]) < SYMBOL_GAP * height:
                continue
            top = min(stats[k, cv2.CC_STAT_TOP] for k in group)
            bottom = max(stats[k, cv2.CC_STAT_TOP] + stats[k, cv2.CC_STAT_HEIGHT] for k in group)
            strokes = [(stats[k, cv2.CC_STAT_WIDTH], stats[k, cv2.CC_STAT_HEIGHT], stats[k, cv2.CC_STAT_AREA]) for k in group]
            letters = [k for k in rest if abs(stats[k, cv2.CC_STAT_HEIGHT] - height) <= SYMBOL_LETTER * height]
            if len(letters) < 2:  # the rest is dots or strokes: no row of letters to tell a drawing from
                continue
            band_top = np.median([stats[k, cv2.CC_STAT_TOP] for k in letters])
            band_bottom = np.median([stats[k, cv2.CC_STAT_TOP] + stats[k, cv2.CC_STAT_HEIGHT] for k in letters])

            def in_row(k):
                return (abs(stats[k, cv2.CC_STAT_TOP] - band_top) <= SYMBOL_BAND * height
                        and abs(stats[k, cv2.CC_STAT_TOP] + stats[k, cv2.CC_STAT_HEIGHT] - band_bottom) <= SYMBOL_BAND * height)

            if sum(map(in_row, letters)) < max(2, len(letters) / 2):  # strokes of a drawing are no row to measure by
                continue
            lettered = [k for k in group if in_row(k)]
            if (bottom - top >= SYMBOL_TALL * height and len(lettered) <= 1
                    and all(a / float(sw * sh) < SYMBOL_FILL for sw, sh, a in strokes)
                    and not any(sw <= SYMBOL_DOT * height and sh <= SYMBOL_DOT * height for sw, sh, a in strokes)):
                found.append(group)
        if len(found) == 1:  # both ends alike (a short word beside a drawing): not sure which is which
            group = list(found[0])
            # A stroke of the symbol that pokes out of the line box (its centre outside every line
            # box, so it is no letter that was read) and touches the group is part of it.
            gx0 = min(stats[k, cv2.CC_STAT_LEFT] for k in group) - SYMBOL_JOIN * height
            gx1 = max(stats[k, cv2.CC_STAT_LEFT] + stats[k, cv2.CC_STAT_WIDTH] for k in group) + SYMBOL_JOIN * height
            gy0 = min(stats[k, cv2.CC_STAT_TOP] for k in group) - SYMBOL_JOIN * height
            gy1 = max(stats[k, cv2.CC_STAT_TOP] + stats[k, cv2.CC_STAT_HEIGHT] for k in group) + SYMBOL_JOIN * height
            for k in range(1, count):
                sx, sy, sw, sh = (int(v) for v in stats[k, :4])
                if (k not in group and sx < gx1 and sx + sw > gx0 and sy < gy1 and sy + sh > gy0
                        and max(sw, sh) <= height
                        and not any(bx0 <= centres[k][0] <= bx1 and by0 <= centres[k][1] <= by1 for bx0, by0, bx1, by1 in boxes)):
                    group.append(k)
            for k in group:
                keep |= labels == k
    if keep.any():  # with the anti-aliased rim: grown by a pixel, the cleaner smeared it grey around the strokes
        keep = cv2.dilate(keep.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
    return keep


DRAWING_SIZE = 3.0   # an ink piece this many line heights tall or wide is part of the drawing, not a letter
DRAWING_REACH = 1.5  # looked for this far around the lines, in line heights
STACK_LETTER = 0.4   # a piece of ink at least this many line heights tall, and at most DRAWING_SIZE, may be a letter...
STACK_STEP = 1.2     # ...and letters one under the other, their centres at most this far apart (line heights)...
STACK_LETTERS = 3    # ...that many or more, all out of the line boxes, are a word written on the drawing


def drawing_around(image, lines, line_height=None, text=None):
    """Pixels of large drawn strokes near ``lines`` that lie outside the line boxes.

    One Piece 1161 p11: a label under a face on a map; the detector mask took the bottom
    of the face, and the bubble was cleaned over it.  Ink joined into a piece much larger
    than a letter is the drawing (or the bubble outline); outside the line boxes it is
    left out of the cleaning, while letters touching it are still cleaned inside them.
    ``text`` holds the lines of the other speeches on the page: bold letters that touch read
    as one wide piece (Manga teste 2 p7 "WHY?" under "WHA- / BUT"), and inside a line box
    they are letters, never drawing.
    """
    gray = cv2.cvtColor(np.asarray(image), cv2.COLOR_RGB2GRAY) if np.asarray(image).ndim == 3 else np.asarray(image)
    h, w = gray.shape[:2]
    keep = np.zeros((h, w), bool)
    if lines is None or not len(lines):
        return keep
    boxes = [_box(q) for q in lines]
    lh = float(line_height or np.median([b[3] - b[1] for b in boxes]))
    reach = int(round(DRAWING_REACH * lh))
    x0 = max(0, min(b[0] for b in boxes) - reach); y0 = max(0, min(b[1] for b in boxes) - reach)
    x1 = min(w, max(b[2] for b in boxes) + reach + 1); y1 = min(h, max(b[3] for b in boxes) + reach + 1)
    if np.median(gray[y0:y1, x0:x1]) < PAPER_LIGHT:  # light letters on a dark bubble: the dark is what is cleaned
        return keep
    ink = gray < SYMBOL_INK
    count, labels, stats, _ = cv2.connectedComponentsWithStats(ink.astype(np.uint8), connectivity=8)
    window = labels[y0:y1, x0:x1]
    big = [k for k in np.unique(window) if k and max(stats[k, cv2.CC_STAT_WIDTH], stats[k, cv2.CC_STAT_HEIGHT]) >= DRAWING_SIZE * lh]
    lined = np.zeros(window.shape, bool)
    for bx0, by0, bx1, by1 in boxes + [_box(q) for q in (text if text is not None else [])]:
        lined[max(0, by0 - y0):max(0, by1 - y0 + 1), max(0, bx0 - x0):max(0, bx1 - x0 + 1)] = True
    big += _stacked_outside(window, lined, stats, lh)
    if not big:
        return keep
    part = np.isin(window, big) & ~lined
    keep[y0:y1, x0:x1] = part
    if keep.any():
        keep = cv2.dilate(keep.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
    return keep


def _stacked_outside(window, lined, stats, lh):
    """Letters written one under the other out of the line boxes: a laugh climbing the outline.

    Manga teste 2 p2: "AHAHA" runs down the outline beside a speech; its second letter, right past
    the end of a line, went with the cleaning of the bubble.  Letter-sized pieces wholly out of the
    line boxes, STACK_LETTERS or more chained one under the other, are a word of the drawing.  A
    "!!" after the line stands beside it, not under it, and stays with the speech.
    """
    ids = [k for k in np.unique(window[~lined]) if k]
    inside = set(np.unique(window[lined]).tolist())
    letters = [k for k in ids if k not in inside
               and STACK_LETTER * lh <= stats[k, cv2.CC_STAT_HEIGHT] < DRAWING_SIZE * lh
               and stats[k, cv2.CC_STAT_WIDTH] < DRAWING_SIZE * lh]
    if len(letters) < STACK_LETTERS:
        return []
    centre = {k: (stats[k, 0] + stats[k, 2] / 2.0, stats[k, 1] + stats[k, 3] / 2.0) for k in letters}
    def under(a, b):  # one under the other: further apart in rows than half a letter
        (ax, ay), (bx, by) = centre[a], centre[b]
        return abs(ay - by) >= 0.5 * min(stats[a, 3], stats[b, 3]) and np.hypot(ax - bx, ay - by) <= STACK_STEP * lh
    group = {k: k for k in letters}
    def root(k):
        while group[k] != k:
            k = group[k]
        return k
    for i, a in enumerate(letters):
        for b in letters[i + 1:]:
            if under(a, b):
                group[root(a)] = root(b)
    sizes = {}
    for k in letters:
        sizes.setdefault(root(k), []).append(k)
    return [k for members in sizes.values() if len(members) >= STACK_LETTERS for k in members]


def _x_gap(stats, group, k):
    """Blank columns between the strokes of ``group`` and stroke ``k`` (either side)."""
    gx0 = min(stats[g, cv2.CC_STAT_LEFT] for g in group)
    gx1 = max(stats[g, cv2.CC_STAT_LEFT] + stats[g, cv2.CC_STAT_WIDTH] for g in group)
    kx0, kx1 = stats[k, cv2.CC_STAT_LEFT], stats[k, cv2.CC_STAT_LEFT] + stats[k, cv2.CC_STAT_WIDTH]
    return max(kx0 - gx1, gx0 - kx1)


THROUGH_DARK = 135    # line art is darker than this (0-255; thin anti-aliased lines reach ~130)
THROUGH_REACH = 1.5   # a line is followed this far outside the mask, in line heights
THROUGH_RUN = 1.0     # and must continue at least this far on each side of the text, in line heights
THROUGH_THIN = 0.3    # at most this thick, in line heights (a panel border)
THROUGH_AIM = 0.15    # each side, carried straight across the text, meets the other within this, in line heights


def through_lines(image, mask, box, line_height):
    """Straight art lines, like a panel border, that the cleaning mask cuts where they cross the text.

    Text written on the page often runs over the border of a panel; the detector marks the
    bits of line between the letters, and the cleaning erased the border and joined the two
    panels (Grand Blue 102 p3).  A thin dark line that leaves the mask on two opposite sides,
    both sides on one straight line, is art.  Returns ``[((xa, ya), (xb, yb), thickness, grey)]``
    in page coordinates, to draw back with ``redraw_lines`` after the lettering.  A stroke
    that ends among the letters may be part of them, and a curved line (a bubble outline)
    is not rebuilt under the letters.
    """
    lh = max(4.0, float(line_height))
    h, w = mask.shape[:2]
    reach = int(round(THROUGH_REACH * lh)) + 2
    x0, y0, x1, y1 = (int(v) for v in box)
    wx0, wy0, wx1, wy1 = max(0, x0 - reach), max(0, y0 - reach), min(w, x1 + reach), min(h, y1 + reach)
    if wx1 <= wx0 or wy1 <= wy0:
        return []
    m = np.asarray(mask)[wy0:wy1, wx0:wx1] > 0
    if not m.any():
        return []
    gray = cv2.cvtColor(np.ascontiguousarray(np.asarray(image)[wy0:wy1, wx0:wx1, :3]), cv2.COLOR_RGB2GRAY)
    near = cv2.dilate(m.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
    dist = cv2.distanceTransform((~m).astype(np.uint8), cv2.DIST_L2, 3)
    outside = (gray < THROUGH_DARK) & ~m & (dist <= reach)
    count, labels = cv2.connectedComponents(outside.astype(np.uint8), connectivity=8)
    ends = []
    for k in range(1, count):
        ys, xs = np.nonzero(labels == k)
        touch = near[ys, xs]
        if not touch.any() or len(xs) < 3:
            continue
        pts = np.stack([xs, ys], 1).astype(np.float64)
        axis = np.linalg.svd(pts - pts.mean(0), full_matrices=False)[2][0]
        along = (pts - pts.mean(0)) @ axis
        length = float(along.max() - along.min() + 1)
        thick = len(pts) / length
        if length >= THROUGH_RUN * lh and thick <= THROUGH_THIN * lh:
            ends.append((pts, axis, pts[touch].mean(0), thick, float(np.median(gray[ys, xs]))))
    def miss(end, point):
        # Distance from ``point`` to the end's own line, carried straight on.
        offset = point - end[0].mean(0)
        return abs(offset[0] * end[1][1] - offset[1] * end[1][0])
    pairs = []
    for i in range(len(ends)):
        for j in range(i + 1, len(ends)):
            a, b = ends[i][2], ends[j][2]
            chord = b - a
            if np.linalg.norm(chord) < lh:
                continue
            steps = np.linspace(0, 1, max(2, int(np.linalg.norm(chord))))
            xs, ys = np.round(a[None] + steps[:, None] * chord[None]).astype(int).T
            if m[ys, xs].mean() < 0.5:
                continue  # both ends on the same side of the text
            err = max(miss(ends[i], b), miss(ends[j], a))
            if err <= THROUGH_AIM * lh:
                pairs.append((err, i, j))
    lines, used = [], set()
    for _, i, j in sorted(pairs):  # the straightest first
        if i in used or j in used:
            continue
        used |= {i, j}
        pts = np.concatenate([ends[i][0], ends[j][0]])
        centre = pts.mean(0)
        axis = np.linalg.svd(pts - centre, full_matrices=False)[2][0]
        # From one contact to the other, on the line fitted to both sides, overlapping them a little.
        ta, tb = sorted(float((ends[k][2] - centre) @ axis) for k in (i, j))
        pa, pb = centre + (ta - 2) * axis, centre + (tb + 2) * axis
        lines.append(((pa[0] + wx0, pa[1] + wy0), (pb[0] + wx0, pb[1] + wy0),
                      (ends[i][3] + ends[j][3]) / 2, (ends[i][4] + ends[j][4]) / 2))
    return lines


REDRAW_GAP = 2        # px of paper left between a line drawn back and the new letters, as around the original ones


def redraw_lines(rendered, clean, mask, lines):
    """Draw ``through_lines`` back on the finished page, inside the cleaned area and a little apart from the new letters."""
    if not lines:
        return rendered
    draw = np.zeros(rendered.shape[:2], bool)
    shade = np.zeros(rendered.shape[:2], np.uint8)
    for (xa, ya), (xb, yb), thick, grey in lines:
        axis = np.zeros(rendered.shape[:2], np.uint8)
        cv2.line(axis, (int(round(xa)), int(round(ya))), (int(round(xb)), int(round(yb))), 255, 1)
        # As wide as measured: cv2's own thickness draws wider than asked.
        band = cv2.distanceTransform((axis == 0).astype(np.uint8), cv2.DIST_L2, 3) <= (max(1, round(thick)) - 1) / 2
        shade[band] = int(round(grey))
        draw |= band
    lettered = np.any(rendered[:, :, :3] != clean[:, :, :3], axis=2).astype(np.uint8)
    gap = 2 * REDRAW_GAP + 1
    draw &= (np.asarray(mask) > 0) & (cv2.dilate(lettered, np.ones((gap, gap), np.uint8)) == 0)
    out = rendered.copy()
    out[draw, :3] = shade[draw][:, None]
    return out


# Line boxes from the detector mask -----------------------------------------

INK = 127
ROW_GAP = 2           # blank rows tolerated inside one line of lettering
SPLIT_FACTOR = 1.6    # a box this many times the usual line height may hold two lines
SPLIT_CHECK = 1.3     # boxes from this height up are checked for a second line the box only grazes
SPLIT_REACH = 0.6     # rows read past the box edge, in line heights
SPLIT_INSIDE = 0.25   # a row run must reach this far into the box to be one of its lines
MIN_PART = 0.45       # a split part shorter than this share of a line is noise
STACK_WIDE = 2.0      # in a box as tall as wide, rows this many times wider than tall are lines, not stacked letters
ORPHAN_COVERED = 0.2  # mask pixels already under a box above this share are not orphans
ORPHAN_EDGE = 1 / 3   # read on the middle of the line: its top and bottom may lie under a loose box
NEAR_LINES = 1.6      # an orphan line must sit this many line heights from a known one
ORPHAN_MIN = 0.5      # an orphan line is at least this many line heights tall
ORPHAN_LETTERS = 2    # a larger or chained orphan line holds this many letters of its height (a drawn head, one kana: one)
ORPHAN_STACK = 1.3    # an orphan this many line heights tall...
ORPHAN_UPRIGHT = 2.0  # ...and this many times taller than wide is letters stacked upright, not a line
ORPHAN_NARROW = 0.5   # a word narrower than a line is at least this many of its heights wide ("IT")
ORPHAN_ALIKE = 0.3    # a chained orphan line is this close in height (share) to the added line it joins
SMALL_LINE = 0.3      # smaller orphans, from this many line heights, may still be a paragraph of small lettering
SMALL_LINE_PX = 8     # never below this height in pixels
SMALL_LINE_WIDTH = 1.5  # and their ink is this many times wider than tall: a lone letter is not a line
FIT_SIDE = 0.3        # ink running past the box end this far (line heights) widens the box
FIT_OVERLAP = 0.5     # boxes sharing this many line heights of rows are cut again line by line
FIT_TALL = 2.0       # boxes are cut again only when one of them is this many line heights tall
FIT_VALLEY = 0.12     # a row with less ink than this share of a line's usual row is a gap between lines
FIT_GRAZE = 0.5       # ink past the box end in fewer of the line's rows than this share, running on past them, is not the line's
FIT_GAP = 0.3         # a box grows over letters at most this far (line heights) from its own
FIT_LARGE = 4.0       # a run of ink with no gap between rows up to this many line heights is one line of larger letters
FIT_FILL = 0.7        # ...when its letters stand at least this share of the height of its ink (median by ink)
FIT_MARK = 0.02       # a piece of ink under this share of that height squared (pixels) is a dot or a comma, not a letter
FIT_FILL_ANY = 0.5    # ...and the median piece, by count, at least this share (small letters beside a solid symbol fail)
FIT_TAIL = 0.4        # widening a line of larger letters, paper this share of its height below it


def _box(points):
    pts = np.asarray(points, np.float32).reshape(-1, 2)
    x0, y0 = pts.min(axis=0)
    x1, y1 = pts.max(axis=0)
    return int(round(x0)), int(round(y0)), int(round(x1)), int(round(y1))


OWN_SMALLER = 0.6  # a box whose rows of letters are under this share of the page's line height


WORD_UPRIGHT = 2.0  # an added line up to this many times taller than wide is a short word, not a column


def _wider(box, width):
    """``box`` widened on both sides to a little wider than tall, within the page's ``width``."""
    x0, y0, x1, y1 = box
    extra = (y1 - y0) - (x1 - x0)
    if extra < 0:
        return box
    return (max(0, x0 - extra // 2 - 1), y0, min(width, x1 + extra - extra // 2 + 1), y1)


def _own_height(ink, height):
    """The line height to split a box by: the page's, or the height of the box's own rows of
    letters when they are all much smaller (Manga teste 2 p9: a bubble of 26 px lines on a page
    whose shout set the line height at 66; its rows were each too short to count as a line, and
    one box over its four lines was never split)."""
    found = [b - a for a, b in _runs(ink.any(axis=1)) if b - a >= 4]
    # Rows of dots or of the feet of a line cut by the box are no line of their own.
    runs = [r for r in found if r >= MIN_PART * max(found)] if found else []
    if len(runs) == 1 and len(found) >= 2 and runs[0] < OWN_SMALLER * height:
        return float(runs[0])  # one line of its own and a sliver of the next
    if len(runs) < 2:
        return height
    own = float(np.median(runs))
    # Rows of one size only.
    if (own < OWN_SMALLER * height and max(runs) < OWN_SMALLER * height * SPLIT_FACTOR
            and min(runs) >= OWN_SMALLER * own and max(runs) <= own / OWN_SMALLER):
        return own
    return height


def _lettering_runs(flags, height):
    """Runs of rows of lettering, as _runs; a run as tall as two lines is cut at its blank rows.

    Manga teste 2 p7: "HEY, / NEXT / TERM!" with tight leading, only two blank rows between
    "HEY," and "NEXT" (ROW_GAP tolerates them inside one line): the two read as one line twice
    as tall as "TERM!", and the OCR lost "NEXT".  A run taller than SPLIT_FACTOR times the
    shortest line of the box, or the page's line, is cut where no row has ink, when every
    piece is a line of its own (MIN_PART).
    """
    runs = _runs(flags)
    lines = [b - a for a, b in runs if b - a >= MIN_PART * height]
    if not lines:
        return runs
    shortest = min(min(lines), height)
    out = []
    for a, b in runs:
        pieces = _runs(flags[a:b], gap=0) if b - a > SPLIT_FACTOR * shortest else []
        if len(pieces) >= 2 and all(d - c >= MIN_PART * height for c, d in pieces):
            out.extend((a + c, a + d) for c, d in pieces)
        else:
            out.append((a, b))
    return out


def _runs(flags, gap=ROW_GAP):
    runs, start, blank = [], None, 0
    for i, on in enumerate(flags):
        if on:
            if start is None:
                start = i
            blank = 0
        elif start is not None:
            blank += 1
            if blank > gap:
                runs.append((start, i - blank + 1))
                start, blank = None, 0
    if start is not None:
        runs.append((start, len(flags) - blank))
    return runs


def _line_height(boxes):
    heights = [y1 - y0 for x0, y0, x1, y1 in boxes if (x1 - x0) >= 1.5 * (y1 - y0) > 0]
    return float(np.median(heights)) if heights else None


MISSED_SHARE = 0.3  # a line of the second detector is new when the first one's mask holds less than this share of its letters


def missed_lines(second, first_mask, gray):
    """Indexes of the boxes of ``second`` whose letters the first detector's mask left out.

    Manga teste 2 p7: CTD's mask had no pixel on "HELL?" under "WHAT / THE", on the "NEXT"
    of "HEY, / NEXT / TERM!" or on the bubble "HALF / PRICE".  A line it masked, even boxed
    or grouped otherwise, stays with it (its mask splits lines better than the second one's).
    """
    mask = np.asarray(first_mask) > 127
    gray = np.asarray(gray)
    found = []
    for i, (x0, y0, x1, y1) in enumerate(second):
        x0, y0 = max(0, int(x0)), max(0, int(y0))
        letters = gray[y0:int(y1), x0:int(x1)] < INK_LEVEL
        if not letters.any():
            continue
        if mask[y0:int(y1), x0:int(x1)][letters].mean() < MISSED_SHARE:
            found.append(i)
    return found


def _covered(box, others):
    """Share of the box rows already covered by another box overlapping it horizontally."""
    x0, y0, x1, y1 = box
    rows = np.zeros(max(1, y1 - y0), bool)
    for ox0, oy0, ox1, oy1 in others:
        if min(x1, ox1) - max(x0, ox0) > 0.3 * (x1 - x0):
            rows[max(0, oy0 - y0):max(0, min(y1, oy1) - y0)] = True
    return float(rows.mean())


def _letters(gray, box):
    """How many dark pieces in ``box`` of the page stand at least half its height: its letters."""
    x0, y0, x1, y1 = box
    dark = (gray[max(0, y0):y1, max(0, x0):x1] < INK_LEVEL).astype(np.uint8)
    count, _, stats, _ = cv2.connectedComponentsWithStats(dark, connectivity=8)
    return int(sum(stats[k][3] >= FIT_FILL_ANY * (y1 - y0) for k in range(1, count)))


def _near(box, others, height):
    return any(min(box[2], b[2]) - max(box[0], b[0]) > 0.3 * min(box[2] - box[0], b[2] - b[0])
               and max(b[1] - box[3], box[1] - b[3]) <= NEAR_LINES * height for b in others)


SAME_BOX = 0.8  # two line boxes overlapping this much (intersection over union) hold the same line...
SAME_LINE_INSIDE = 0.72  # ...as do two level boxes sharing this share of the smaller one...
SAME_LINE_LARGER = 0.5   # ...and this share of the larger, or this share of the smaller alone (a word
SAME_LINE_WORD = 0.9     # boxed again inside its line's box)...
SAME_LINE_TALLER = 1.5   # ...the taller at most this many times as tall (a line boxed again with its glow)


def _same_box(a, b, shapes=None):
    """Two line boxes hold the same line: they overlap by SAME_BOX, or the smaller lies mostly
    inside the larger (SAME_LINE_INSIDE, SAME_LINE_LARGER) or all but inside it (SAME_LINE_WORD, a
    word inside its line), at most SAME_LINE_TALLER times as tall.

    Corpus round: in windows with glowing letters, the second box of each line was wider and a
    third taller for the glow, overlapped the first less than SAME_BOX, and every line was read
    twice (copies: 0.82 or more of the smaller, 0.63 or more of the larger; two different lines
    close by: at most 0.60 of the smaller, or 0.38 of the larger).  The upright boxes of the lines
    of a tilted paragraph lie over each other as much as a glow does: when one of the lines is
    tilted, ``shapes`` holds the two lines' outlines (its tilted quad, the other's box) and the
    shares are those of the outlines, which two lines of a paragraph hardly share.
    """
    ix = min(a[2], b[2]) - max(a[0], b[0])
    iy = min(a[3], b[3]) - max(a[1], b[1])
    if ix <= 0 or iy <= 0:
        return False
    inter = ix * iy
    areas = sorted(((a[2] - a[0]) * (a[3] - a[1]), (b[2] - b[0]) * (b[3] - b[1])))
    if inter >= SAME_BOX * (areas[0] + areas[1] - inter):
        return True
    heights = sorted((a[3] - a[1], b[3] - b[1]))
    if heights[1] > SAME_LINE_TALLER * heights[0]:
        return False
    if shapes is not None:
        polygons = [np.asarray(shape, np.float32).reshape(-1, 2) for shape in shapes]
        inter = float(cv2.intersectConvexConvex(polygons[0], polygons[1])[0])
        areas = sorted(abs(float(cv2.contourArea(p))) for p in polygons)
        if areas[0] <= 0:
            return False
    return inter >= SAME_LINE_WORD * areas[0] or (inter >= SAME_LINE_INSIDE * areas[0]
                                                  and inter >= SAME_LINE_LARGER * areas[1])


ROW_SHARE = 0.7  # boxes sharing this share of the shorter one's rows are on one row...
ROW_ALIKE = 0.3  # ...of letters as tall as each other, give or take this share...
ROW_TOUCH = 0.3  # ...one starting at most this many line heights past the other's end: one line
ROW_WALL = 0.25  # a stroke between them running this many line heights past their rows is an outline


def _join_row_pieces(items, gray, changes):
    """Boxes the detector cut inside a line, end to end on one row, joined into one.

    Manga teste 2 p3: a long caption came as "LIVELY AND ENJOYABLE FOU" and "R-PANEL STORY...",
    two speeches read and translated apart.  Boxes of one row that touch or overlap, of letters
    of one size and with no stroke between them (two bubbles side by side), are one line.
    """
    items = list(items)
    joined = True
    while joined:
        joined = False
        for i in range(len(items)):
            a = items[i][0]
            for j in range(len(items)):
                b = items[j][0]
                if i == j or b[0] < a[0]:
                    continue
                ha, hb = a[3] - a[1], b[3] - b[1]
                low = min(ha, hb)
                rows = min(a[3], b[3]) - max(a[1], b[1])
                if (low <= 0 or rows < ROW_SHARE * low or abs(ha - hb) > ROW_ALIKE * max(ha, hb)
                        or b[0] - a[2] > ROW_TOUCH * low or b[0] <= a[0] + low or b[2] <= a[2]):
                    continue
                # An outline between two bubbles runs on above and below the letters; a letter
                # stroke at the cut does not.
                pad = int(round(ROW_WALL * low))
                if gray is not None and _wall_between(gray, (a[0], a[1] - pad, a[2], a[3] + pad),
                                                      (b[0], b[1] - pad, b[2], b[3] + pad)):
                    continue
                union = (a[0], min(a[1], b[1]), b[2], max(a[3], b[3]))
                changes.append(("join", a, [union]))
                items[i] = (union, items[i][1])
                del items[j]
                joined = True
                break
            if joined:
                break
    return items


TRIM_EDGE = 0.5  # a dropped box is trimmed only over at most this share of the kept line it runs onto


def trim_lost(box, kept):
    """A dropped line box without the rows a kept line box above or below already holds.

    One Piece 1161 p8: the box of "HIM?!" also covered the bottom of "TO FIGHT" above it and a
    drawn vein beside it; too tall for a line, it was never read again and stayed out of the
    speech.  Only rows at the top or bottom edge are cut, never the middle.
    """
    x0, y0, x1, y1 = box
    for kx0, ky0, kx1, ky1 in kept:
        if min(x1, kx1) - max(x0, kx0) <= OVERLAP_SIDE * min(x1 - x0, kx1 - kx0):
            continue
        # Only a box that runs onto the edge of the kept line (its last rows), not half of it:
        # two lines of a logo or a shout overlapping by half are one block, not a lost line.
        if ky0 <= y0 < ky1 < y1 and ky1 - y0 <= TRIM_EDGE * (ky1 - ky0):
            y0 = ky1
        elif y0 < ky0 < y1 <= ky1 and y1 - ky0 <= TRIM_EDGE * (ky1 - ky0):
            y1 = ky0
    return x0, y0, x1, y1


PUNCT_REACH = 1.0  # a line of only punctuation joins a speech line this many line heights above it (or beside it)
PUNCT_SIDE = 0.5   # share of their heights two boxes share to be on the same row
OVERLAP_SIDE = 0.3  # share of the narrower box two boxes share sideways to be in the same column


def punctuation_owners(boxes, texts):
    """{index of a line of only punctuation: index of the speech line it ends}.

    One Piece 1161 p5: "URGH" over "...!!" in one bubble.  The punctuation line, taller than the
    word, was not joined to it and was then dropped as text with no letters: the dots and "!!"
    stayed in English under "Urgh".  It joins the nearest line above it (or below, for a
    leading "...") that overlaps it sideways and is close.
    """
    owners = {}
    for i, (box, text) in enumerate(zip(boxes, texts)):
        if not text or any(ch.isalnum() for ch in str(text)) or not re.search(r"[.!?…‼⁇⁈⁉]", str(text)):
            continue
        x0, y0, x1, y1 = box
        best = None
        for j, (other, words) in enumerate(zip(boxes, texts)):
            if j == i or not any(ch.isalnum() for ch in str(words or "")):
                continue
            ox0, oy0, ox1, oy1 = other
            if min(y1, oy1) - max(y0, oy0) >= PUNCT_SIDE * min(y1 - y0, oy1 - oy0):
                if x0 < ox0:
                    continue  # punctuation on the same row ends the word on its left, not the one after it
                gap = x0 - ox1  # on the same row, right after the word ("WHAT ?!")
            elif min(x1, ox1) - max(x0, ox0) <= OVERLAP_SIDE * min(x1 - x0, ox1 - ox0):
                continue
            else:
                gap = y0 - oy1 if oy1 <= y0 + 0.5 * (y1 - y0) else oy0 - y1
            if gap > PUNCT_REACH * (oy1 - oy0):
                continue
            if best is None or gap < best[0]:
                best = (gap, j)
        if best is not None:
            owners[i] = best[1]
    return owners


def near_lines(lost, kept):
    """Indexes of dropped horizontal lines lying next to a kept line of similar height."""
    height = _line_height(kept) or _line_height(lost)
    if not height or not kept:
        return []
    return [i for i, (x0, y0, x1, y1) in enumerate(lost)
            if 0.5 * height <= y1 - y0 <= SPLIT_FACTOR * height and x1 - x0 > y1 - y0
            and _near((x0, y0, x1, y1), kept, height)]


def _join_same_lines(result, tilted, changes):
    """``result`` ((box, source) pairs) with the boxes of one line joined into their union.

    Each box is weighed against the boxes already joined, not their growing union, or the union
    of two lines of a tilted paragraph takes in the third.  ``tilted`` maps a tilted source to its
    quad (repair_lines).
    """
    unique, joined = [], []

    def outline(box, source):
        x0, y0, x1, y1 = box
        return tilted[source] if source in tilted else [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]

    for box, source in result:
        for k, (other, kept_source) in enumerate(unique):
            # Two pieces of one tilted box share its quad: they are weighed as boxes, or the halves
            # of a slanted word cut apart would always be one line.
            if any(_same_box(box, member, None if source == member_source
                             or source not in tilted and member_source not in tilted else
                             (outline(box, source), outline(member, member_source)))
                   for member, member_source in joined[k]):
                # Both boxes together: the fitted one may have lost the end of the line (a
                # title read as "Mayuts", Grand Blue 102 p4).
                unique[k] = ((min(box[0], other[0]), min(box[1], other[1]), max(box[2], other[2]),
                              max(box[3], other[3])), kept_source)
                joined[k].append((box, source))
                changes.append(("same", box, [other]))
                break
        else:
            unique.append((box, source))
            joined.append([(box, source)])
    return unique


def repair_lines(mask, boxes, gray=None, rebuild=False, tilted=None):
    """Return (boxes, changes) with multi-line boxes split and missed lines added.

    ``boxes`` are axis-aligned (x0, y0, x1, y1) horizontal text lines and
    ``mask`` is the detector pixel mask of the same page.  Each entry of the
    result is (box, source) where source is the index of the original box, or
    None for a line found only in the mask.  ``gray``, the page in grey levels,
    lets a line box grow over letters the mask missed.  ``rebuild`` adds the lines
    rebuilt to read a speech over the drawing (edge lines, boxes cut at a valley),
    which only "translate everything" translates.  ``tilted`` maps the index of a box over a
    tilted line to the line's tilted quad (4 corners): see _same_box.
    """
    if mask is None or not boxes:
        return [(b, i) for i, b in enumerate(boxes)], []
    ink = np.asarray(mask)
    if ink.ndim == 3:
        ink = ink.max(axis=2)
    ink = ink > INK
    height = _line_height(boxes)
    if not height:
        return [(b, i) for i, b in enumerate(boxes)], []
    h, w = ink.shape
    result, changes = [], []
    page_height = height
    for index, (x0, y0, x1, y1) in enumerate(boxes):
        x0, x1, y0, y1 = max(0, x0), min(w, x1), max(0, y0), min(h, y1)
        height = _own_height(ink[y0:y1, x0:x1], page_height)
        others = [b for j, b in enumerate(boxes) if j != index]
        if y1 - y0 < SPLIT_CHECK * height:
            result.append(((x0, y0, x1, y1), index))
            continue
        tall = x1 - x0 <= y1 - y0
        parts, boxed = [], 0
        # A line the box cuts in half still counts (Grand Blue p25: one box over
        # "DON'T" and the top of "TELL ME"), so the rows are read a little past the box.
        reach = int(round(SPLIT_REACH * height))
        wy0, wy1 = max(0, y0 - reach), min(h, y1 + reach)
        for r0, r1 in _lettering_runs(ink[wy0:wy1, x0:x1].any(axis=1), height):
            if r1 - r0 < MIN_PART * height or min(wy0 + r1, y1) - max(wy0 + r0, y0) < SPLIT_INSIDE * height:
                continue
            cols = np.flatnonzero(ink[wy0 + r0:wy0 + r1, x0:x1].any(axis=0))
            part = (x0 + int(cols[0]), wy0 + r0, x0 + int(cols[-1]) + 1, wy0 + r1)
            # A line two boxes overlap is the one that holds more of it (Manga teste 2 p9: the box of
            # the lines under "NEXT" started halfway down it).
            held = _covered(part, others)
            if held < 0.5 or _covered(part, [(x0, y0, x1, y1)]) > held:
                parts.append(part)
            else:
                boxed += 1
        if (len(parts) == 1 and boxed and not tall and y1 - y0 >= SPLIT_FACTOR * height
                and parts[0][3] - parts[0][1] <= SPLIT_FACTOR * height):
            # One line of its own and the top or bottom of a line another box holds (Manga teste 2
            # p9: "NEXT" boxed with the top of "IS THE" under it, a box twice its letters' height):
            # read as larger letters, it was left out of its speech and kept as art.  The box is
            # cut to its own line.
            result.append((parts[0], index))
            changes.append(("trim", (x0, y0, x1, y1), [parts[0]]))
            continue
        rows = float(np.median([p[3] - p[1] for p in parts])) if parts else 0.0
        if tall and (len(parts) < 2 or max(p[2] - p[0] for p in parts) < STACK_WIDE * rows
                     or rows > SPLIT_FACTOR * height):
            # Vertical lettering (Japanese SFX, letters stacked one per row, a giant "DOOM") is never
            # split into rows.  A short block of wide lines of the page's size in a box as tall as it
            # is wide is (One Piece 1153 p6 "YES, / MAJESTY / !!", Grand Blue 106 p22 "CON- / DOMS /
            # ?!": the OCR dropped it).
            result.append(((x0, y0, x1, y1), index))
            continue
        if len(parts) < 2 and y1 - y0 < SPLIT_FACTOR * height:
            result.append(((x0, y0, x1, y1), index))
            continue
        if len(parts) < 2 and y1 - y0 <= STAIR_FACTOR * height:
            # One box over two touching lines of a staircase caption (236 p32);
            # ink of the lines above and below, already boxed, is left out.
            own = ink[y0:y1, x0:x1].copy()
            # Their letters overflow the boxes a little, mostly sideways.
            side, edge = int(round(0.5 * height)), 2
            for ox0, oy0, ox1, oy1 in others:
                own[max(0, oy0 - edge - y0):max(0, oy1 + edge - y0),
                    max(0, ox0 - side - x0):max(0, ox1 + side - x0)] = False
            parts = stair_lines(own, x0, y0, height)
        if len(parts) >= 2:
            # A row of one letter ("I" over "KNEW IT.", Grand Blue 106 p40) is taller than wide and
            # was read as vertical text, then lost: it stays a horizontal line, a little wider.
            parts = [(max(x0, a - (d - b - (c - a)) // 2 - 1), b, min(x1, c + (d - b - (c - a)) // 2 + 1), d)
                     if c - a < d - b <= SPLIT_FACTOR * height else (a, b, c, d) for a, b, c, d in parts]
            result.extend((part, index) for part in parts)
            changes.append(("split", (x0, y0, x1, y1), parts))
        else:
            result.append(((x0, y0, x1, y1), index))
    height = page_height
    result = fit_lines(ink, result, height, changes, gray, valley=rebuild)
    # Two detector boxes over the same line (a small one inside a large one) fit to the same
    # letters: one is enough, or the line is read twice ("PIRATES PIRATES", One Piece 1161 p4).
    unique = _join_same_lines(result, tilted or {}, changes)
    result = _join_row_pieces(unique, gray, changes)
    # Lines of the mask that no box covers.
    known = np.zeros_like(ink)
    for (x0, y0, x1, y1), _ in result:
        known[max(0, y0):y1, max(0, x0):x1] = True
    join = max(3, int(round(height * 0.6))) | 1
    lines = cv2.dilate(ink.astype(np.uint8), np.ones((1, join), np.uint8))
    count, labels, stats, _ = cv2.connectedComponentsWithStats(lines, connectivity=8)
    current = [b for b, _ in result]
    lonely = []  # line-shaped orphans far from any box: kept only as a paragraph (below)
    narrow = []  # orphans narrower than a line: kept only beside an added line of their size
    small = []   # lines in smaller letters than the page's (a quiet bubble beside a shout): same rule
    for label in range(1, count):
        x, y, bw, bh = (int(v) for v in stats[label, :4])
        if max(SMALL_LINE_PX, SMALL_LINE * height) <= bh < ORPHAN_MIN * height:
            # The component was widened to join the letters; the line shape is read on the ink itself.
            pixels = (labels[y:y + bh, x:x + bw] == label) & ink[y:y + bh, x:x + bw]
            cols = np.flatnonzero(pixels.any(axis=0))
            if len(cols) and cols[-1] - cols[0] + 1 >= SMALL_LINE_WIDTH * bh \
                    and known[y:y + bh, x:x + bw][pixels].mean() <= ORPHAN_COVERED:
                small.append((x + int(cols[0]), y, x + int(cols[-1]) + 1, y + bh))
            continue
        if not (ORPHAN_MIN * height <= bh <= STAIR_FACTOR * height):
            continue
        pixels = (labels[y:y + bh, x:x + bw] == label) & ink[y:y + bh, x:x + bw]
        if bw < height:
            # A short word ("IT" over "WAS / LIKE...", Manga teste 2 p10) is narrower than a line:
            # it only joins lines added beside it in letters of its size (below).
            cols = np.flatnonzero(pixels.any(axis=0))
            if len(cols) and known[y:y + bh, x:x + bw][pixels].mean() <= ORPHAN_COVERED                     and cols[-1] - cols[0] + 1 >= ORPHAN_NARROW * bh:
                narrow.append((x + int(cols[0]), y, x + int(cols[-1]) + 1, y + bh))
            continue
        # On the middle of the line: the loose box of the next line covered the feet of "I'LL", 36% of
        # its ink, and the line was taken as read and lost (Grand Blue 102 p33).
        middle = pixels.copy()
        middle[:int(bh * ORPHAN_EDGE)] = False
        middle[bh - int(bh * ORPHAN_EDGE):] = False
        if not middle.any() or known[y:y + bh, x:x + bw][middle].mean() > ORPHAN_COVERED:
            continue
        cols = np.flatnonzero(pixels.any(axis=0))
        if bh > SPLIT_FACTOR * height:
            boxes_here = stair_lines(pixels, x, y, height)
            whole = (x + int(cols[0]), y, x + int(cols[-1]) + 1, y + bh)
            if not boxes_here and gray is not None and _letters(gray, whole) >= ORPHAN_LETTERS \
                    and _large_line(gray, [(y, y + bh)], whole[0], whole[2], height):
                # One line of larger letters, not a staircase (Grand Blue 106 p25: "MY" over a
                # shout in letters a half taller than the page's speech was lost).
                boxes_here = [whole]
            elif not boxes_here:
                # Otherwise it joins only lines added beside it in letters of its size ("IT" over
                # "WAS / LIKE..." in a shout, Manga teste 2 p10).
                narrow.append(whole)
        else:
            cols = np.flatnonzero(pixels.any(axis=0))
            boxes_here = [(x + int(cols[0]), y, x + int(cols[-1]) + 1, y + bh)]
            if bh >= ORPHAN_STACK * height and bh >= ORPHAN_UPRIGHT * (cols[-1] - cols[0] + 1):
                # Letters written one over the other on the drawing (Manga teste 2 p7: "A / SET /
                # MEAL" beside a shout), not a line: added, they joined the shout and were cleaned.
                continue
        # The two halves of a staircase stand or fall together.
        if boxes_here and any(_near(b, current, height) for b in boxes_here):
            result.extend((box, None) for box in boxes_here)
            changes.append(("added", None, boxes_here))
        elif len(boxes_here) == 1:
            lonely.extend(boxes_here)
    # A line of letters of the same size near one just added goes on the same speech (Grand Blue
    # 106 p25: "UP / WITH..." under "KEEP", itself found here, stayed in English).  Letters of
    # another size beside it (a sound effect) are not its lines.
    added = [box for kind, _, boxes_here in changes if kind == "added" for box in boxes_here]
    def alike(box):
        return any(_near(box, [b], height) and abs((box[3] - box[1]) - (b[3] - b[1])) <= ORPHAN_ALIKE * (b[3] - b[1])
                   for b in added)
    while gray is not None:
        # A short word may be one piece of ink ("IT" in a hand where the letters touch): it has to
        # stand over or under the line it joins, its middle within that line's width.
        def under(box):
            middle = (box[0] + box[2]) / 2
            return any(b[0] <= middle <= b[2] and _near(box, [b], height) for b in added)
        joined = [b for b in lonely if alike(b) and _letters(gray, b) >= ORPHAN_LETTERS]
        joined += [b for b in narrow if alike(b) and under(b) and _letters(gray, b) >= 1]
        if not joined:
            break
        lonely = [b for b in lonely if b not in joined]
        narrow = [b for b in narrow if b not in joined]
        added += joined
        result.extend((box, None) for box in joined)
        changes.append(("added", None, joined))
    paragraph = paragraph_lines(lonely, height)
    # Grand Blue 102 p39: the page height came from big shouting, so small lines are
    # measured on their own height, each size in turn.
    for size in sorted({b[3] - b[1] for b in small}):
        paragraph += [b for b in paragraph_lines(small, float(size)) if b not in paragraph]
    if paragraph:
        result.extend((box, None) for box in paragraph)
        changes.append(("added", None, paragraph))
    if gray is not None and rebuild:
        # Edge lines first, then the rows of a haloed speech the detector left out whole, then
        # the same next to a line on paper, then the letters its boxes left out at their ends.
        for kind, find in (("edge", lambda boxes: edge_lines(ink, gray, boxes, height)),
                           ("halo", lambda boxes: halo_rows(gray, boxes)),
                           ("paper", lambda boxes: paper_rows(gray, boxes)),
                           ("halo", lambda boxes: halo_sides(gray, boxes))):
            edges = []
            for box in find([b for b, _ in result]):
                # The rest of a line that already has a box ("ONE" after "I'LL GET", past a word gap)
                # widens that box: in two boxes side by side, the line would be read as two speeches.
                same = [k for k, (b, _) in enumerate(result)
                        if max(box[0], b[0]) - min(box[2], b[2]) <= min(box[3] - box[1], b[3] - b[1])
                        and min(box[3], b[3]) - max(box[1], b[1]) >= 0.5 * min(box[3] - box[1], b[3] - b[1])]
                # Not across a stroke from the top to the bottom of the row: the frame of a caption
                # box between them makes the word past it another speech (Manga teste 2 p11: "IT",
                # outside the box, joined to "GETTING" inside it and read with the wrong speech).
                same = [k for k in same if not _wall_between(gray, result[k][0], box)]
                if len(same) == 1:
                    b, source = result[same[0]]
                    union = (min(b[0], box[0]), min(b[1], box[1]), max(b[2], box[2]), max(b[3], box[3]))
                    result[same[0]] = (union, source)
                    changes.append((kind, b, [union]))
                elif not same:
                    edges.append(box)
            if edges:
                result.extend((box, None) for box in edges)
                changes.append((kind, None, edges))
    # A short word of tall letters added as a line ("IT" over "WAS", Manga teste 2 p10) is a little
    # taller than wide: the engine read it as vertical text and lost it.  It goes in a little wider
    # than tall, as the row of one letter cut from a box does; a real column is much taller.
    result = [(_wider(box, w), source) if source is None and box[2] - box[0] < box[3] - box[1]
              <= WORD_UPRIGHT * (box[2] - box[0]) else (box, source) for box, source in result]
    return result, changes


WALL_TALL = 0.9  # a column dark over this share of a row's height is a stroke across it
WALL_PAST = 0.25  # line heights: in boxes that touch, the stroke also runs this far above and below the row


def _wall_between(gray, a, b):
    """True when a stroke crosses the whole row between boxes ``a`` (a line) and ``b`` side by side."""
    left, right = (a, b) if a[0] <= b[0] else (b, a)
    x0, x1 = int(left[2]), int(right[0])
    y0, y1 = int(max(a[1], b[1])), int(min(a[3], b[3]))
    if x1 - x0 < 1:
        # ``b`` starts on the line: its last letter overhung its box and was taken in (Manga teste 2
        # p11, "GETTING" and "IT" past a caption's frame).  The wall is looked for in the part of
        # ``b`` past the line, as a stroke running above and below the row, as a frame does; a
        # letter of the row (an "I") is only a row tall.
        x0, x1 = (int(a[2]), int(b[2])) if b[2] > a[2] else (int(b[0]), int(a[0]))
        past = int(round(WALL_PAST * (y1 - y0)))
        y0, y1 = max(0, y0 - past), min(np.asarray(gray).shape[0], y1 + past)
    if x1 - x0 < 1 or y1 - y0 < 2:
        return False
    dark = np.asarray(gray)[y0:y1, x0:x1] < INK_LEVEL
    return bool((dark.mean(axis=0) >= WALL_TALL).any())


EDGE_MIN = 0.25  # a strip of mask this many line heights tall, right above or below a line...
EDGE_WIDE = 2.0  # ...and this many line heights wide may be a line the mask holds only in part
EDGE_GAP = 0.5   # at most this many line heights from that line
EDGE_TALL = 1.3  # a strip taller than this many line heights is more than one line
EDGE_TOUCH = 2   # a thinner strip may stop this many px short of the letters it lies on...
EDGE_ROW = 3     # ...which then have to be at least this many full letters...
EDGE_ALIGN = 0.15  # ...with their tops and bottoms within this many line heights of each other


def edge_lines(ink, gray, boxes, height):
    """Lines at the top or bottom of a block that the detector mask holds only in part.

    The mask covered the bottom third of a first line and the top half of a last one, too
    little to be a line: they had no box, the OCR never read them, and the speech stayed in
    English.  Such a strip, as wide as words and right against a known line, grows over the
    dark letters of the page it touches to a box of that line's height.  The letters of a flat
    background added to the mask can make the strip a whole line, joined to the line below by a
    few pixels: neither an orphan line (it touches a box) nor a part of that box.
    """
    known = np.zeros_like(ink)
    for x0, y0, x1, y1 in boxes:
        known[max(0, y0):y1, max(0, x0):x1] = True
    loose = ink & ~known
    # The pieces of one row of words are joined across their spacing.
    join = max(3, int(round(height * 0.6))) | 1
    count, labels, stats, _ = cv2.connectedComponentsWithStats(
        cv2.dilate(loose.astype(np.uint8), np.ones((1, join), np.uint8)), connectivity=8)
    found = []
    for label in range(1, count):
        x, y, bw, bh = (int(v) for v in stats[label, :4])
        pixels = (labels[y:y + bh, x:x + bw] == label) & loose[y:y + bh, x:x + bw]
        rows, cols = np.flatnonzero(pixels.any(axis=1)), np.flatnonzero(pixels.any(axis=0))
        if not len(rows):
            continue
        strip = (x + int(cols[0]), y + int(rows[0]), x + int(cols[-1]) + 1, y + int(rows[-1]) + 1)
        sw, sh = strip[2] - strip[0], strip[3] - strip[1]
        for line in boxes:
            lh = line[3] - line[1]
            # Beyond the line's top or bottom (its letters may overhang the box by a row or two).
            middle = (strip[1] + strip[3]) / 2
            gap = max(strip[1] - line[3], line[1] - strip[3])
            if not (lh > 0 and (middle > line[3] or middle < line[1]) and gap <= EDGE_GAP * lh
                    and 1 <= sh <= EDGE_TALL * lh):
                continue
            if min(strip[2], line[2]) - max(strip[0], line[0]) <= 0.3 * min(sw, line[2] - line[0]):
                continue
            # The other words of the row, past their spacing, as far as the line beside it reaches.
            lo, hi = max(0, line[0] - lh), min(ink.shape[1], line[2] + lh)
            cols = np.flatnonzero(loose[strip[1]:strip[3], lo:hi].any(axis=0))
            if not len(cols):
                continue
            row = (min(strip[0], lo + int(cols[0])), strip[1], max(strip[2], lo + int(cols[-1]) + 1), strip[3])
            if row[2] - row[0] < EDGE_WIDE * lh:
                continue
            box = _edge_glyphs(gray, known, row, lh, thin=sh < EDGE_MIN * lh)
            if box is not None and not any(_covered(box, [b]) > 0.3 for b in found):
                found.append(box)
            break
    return found


def _edge_glyphs(gray, known, strip, lh, thin=False):
    """The box of the dark letters the strip lies on, one line tall, or None.

    A ``thin`` strip, a row or two of the mask over the tops of the letters ("FEES..." under
    "HOSPITAL", the rest of the speech in English under its translation), may stop short of
    them; it only counts on a row of whole letters of one height, which the hatching or the
    drawing under a speech is not.
    """
    sx0, sy0, sx1, sy1 = strip
    gh, gw = gray.shape
    reach = 2 * lh if thin else lh  # a stroke cut by a window of one line looks like a letter
    wx0, wx1 = max(0, sx0 - reach), min(gw, sx1 + reach)
    wy0, wy1 = max(0, sy0 - reach), min(gh, sy1 + reach)
    dark = (gray[wy0:wy1, wx0:wx1] < INK_LEVEL) & ~known[wy0:wy1, wx0:wx1]
    count, labels, stats, _ = cv2.connectedComponentsWithStats(dark.astype(np.uint8), connectivity=8)
    on_strip = np.zeros_like(dark)
    touch = EDGE_TOUCH if thin else 0
    on_strip[max(0, sy0 - touch - wy0):sy1 + touch - wy0, sx0 - wx0:sx1 - wx0] = True
    letters = []
    for label in range(1, count):
        x, y, bw, bh = (int(v) for v in stats[label, :4])
        # A letter: about as tall as the line, not a stroke of the art running past it.
        if not (0.3 * lh <= bh <= 1.3 * lh and bw <= 2 * lh) or stats[label, 4] < GLYPH_FILL * bw * bh:
            continue
        if (on_strip & (labels == label)).any():
            letters.append((wx0 + x, wy0 + y, wx0 + x + bw, wy0 + y + bh))
    if not letters:
        return None
    # A letter joined to a stroke of the art reaches past the row of the others: it is left out.
    top, bottom = np.median([b[1] for b in letters]), np.median([b[3] for b in letters])
    letters = [b for b in letters if b[1] >= top - 0.3 * lh and b[3] <= bottom + 0.3 * lh]
    if thin and sum(1 for b in letters if b[3] - b[1] >= 0.6 * lh and abs(b[1] - top) <= EDGE_ALIGN * lh
                    and abs(b[3] - bottom) <= EDGE_ALIGN * lh) < EDGE_ROW:
        return None
    x0, y0 = min(b[0] for b in letters), min(b[1] for b in letters)
    x1, y1 = max(b[2] for b in letters), max(b[3] for b in letters)
    # The letters have to reach past the strip to a line's height, and cover most of its width.
    if not (0.6 * lh <= y1 - y0 <= 1.3 * lh) or (x1 - x0) < 0.6 * (sx1 - sx0):
        return None
    # Punctuation at either end ("IN DEBT."), inside the row of letters.
    gap = max(3, int(round(lh * FIT_GAP)))
    for label in range(1, count):
        x, y, bw, bh = (int(v) for v in stats[label, :4])
        mx0, my0, mx1, my1 = wx0 + x, wy0 + y, wx0 + x + bw, wy0 + y + bh
        if my0 >= y0 and my1 <= y1 and bw <= 0.5 * lh and (0 <= x0 - mx1 <= gap or 0 <= mx0 - x1 <= gap):
            x0, x1 = min(x0, mx0), max(x1, mx1)
    return max(0, x0 - 1), max(0, y0 - 1), min(gw, x1 + 1), min(gh, y1 + 1)


HALO_ROWS = 2      # lines looked for in the halo above and below a speech, each past the last found
HALO_MARGIN = 0.5  # the drawing beside a line (from 0.3 to 1.3 line heights past it) is at most this share paper
HALO_HOLES = 3     # a letter beside a line encloses at most this many holes (a B two); a small face more
HALO_MARK = 0.2    # a period at a line's end is at least this many line heights across; tone dots are smaller
PAPER_WORD = 0.5   # on paper, the next word of a row found by paper_rows is at most this many line heights off


def halo_rows(gray, boxes):
    """Lines right above or below a speech written over the drawing with a light halo, which the
    detector left out whole: no box and no mask.

    Manga teste p11: "...I'LL" over the speech and "FEELING." under it were not in the mask (the
    bit of mask over "FEELING." joined the mask beside a line, too tall to be an edge line); the
    block stayed as drawn, in English.  The halo shows the letters: a row of them, of the line's
    height, right against its top or bottom line, is a line of the speech.  Beside the line the
    page is the drawing, not paper: in a balloon a row of letters above is often another speech.
    """
    known = np.zeros(gray.shape, bool)
    for x0, y0, x1, y1 in boxes:
        known[max(0, y0):y1, max(0, x0):x1] = True
    found = []
    for line in boxes:
        lh = line[3] - line[1]
        if lh <= 0 or not _over_drawing(gray, line, lh):
            continue
        for up in (True, False):
            edge = line
            for _ in range(HALO_ROWS):
                box = _halo_row(gray, known, edge, up)
                if box is None or _covered(box, list(boxes) + found) > 0.3:
                    break
                found.append(box)
                known[box[1]:box[3], box[0]:box[2]] = True
                edge = box
    return found


def paper_rows(gray, boxes):
    """Lines right above or below a line on paper that the detector left out whole: no box, no mask.

    Webtoon p3: "I DIDN'T / THINK THAT..." in a caption with no balloon; the detector marked only
    the first line, the speech was read "I DIDN'T", and "THINK THAT..." stayed in English.  A row
    of letters of the line's height, within half a line of it and over or under it, is its next
    line, as halo_rows finds them over the drawing.  One row each way: a speech further off is
    another one.  The row grows to its letters past the window (a longer line under a short one).
    """
    known = np.zeros(gray.shape, bool)
    for x0, y0, x1, y1 in boxes:
        known[max(0, y0):y1, max(0, x0):x1] = True
    found = []
    for line in boxes:
        lh = line[3] - line[1]
        if lh <= 0 or line[2] - line[0] <= lh or _over_drawing(gray, line, lh):
            continue
        for up in (True, False):
            box = _halo_row(gray, known, line, up)
            if box is None or _covered(box, list(boxes) + found) > 0.3:
                continue
            found.append(box)
            known[box[1]:box[3], box[0]:box[2]] = True
    while found:  # halo_sides looks two line heights past each end: again from the new ends
        rows = list(boxes) + found
        sides = halo_sides(gray, rows, range(len(boxes), len(rows)))
        before = list(found)
        for side in sides:
            for k, row in enumerate(rows[len(boxes):]):
                if (row[1], row[3]) == (side[1], side[3]) and side[2] >= row[0] and side[0] <= row[2]:
                    b = found[k]
                    found[k] = (min(b[0], side[0]), b[1], max(b[2], side[2]), b[3])
                    break
        if found == before:
            break
    return found


def halo_sides(gray, boxes, rows=None):
    """The rest of a line written over the drawing with a light halo, beside its box: letters in
    the halo with the tops and bottoms of the line's own, one after the other from its ends.

    Manga teste p11: the box of "GET USED" left out its first and last letters, read "ET USE";
    Grand Blue 106 p27: the "KE" of "LOOK LIKE" stayed in English.  fit_lines grows a box only
    over a mask that holds its line alone, and over the drawing the mask is one blob over the
    lines of the speech.  The eyes and mouth of a small face drawn in a white outline beside a
    line are not letters of its row.  ``rows``: the indexes of rows found on paper (paper_rows),
    the only ones looked at then.
    """
    found = []
    gh, gw = gray.shape
    nothing = np.zeros(gray.shape, bool)
    for i, (x0, y0, x1, y1) in enumerate(boxes):
        lh = y1 - y0
        if rows is not None:
            if i not in rows or lh <= 0 or x1 - x0 <= lh:
                continue
        elif lh <= 0 or x1 - x0 <= lh or not _over_drawing(gray, (x0, y0, x1, y1), lh):
            continue
        row = [b for j, b in enumerate(boxes) if j != i and min(y1, b[3]) - max(y0, b[1]) > 0.5 * lh]
        lo = max([b[2] for b in row if b[2] <= x0] + [0])
        hi = min([b[0] for b in row if b[0] >= x1] + [gw])
        pad = int(round(0.3 * lh))
        window = (max(lo, x0 - 2 * lh), max(0, y0 - pad), min(hi, x1 + 2 * lh), min(gh, y1 + pad))
        letters, marks = _halo_glyphs(gray, nothing, window, lh)
        own = [b for b in letters if b[0] >= x0 and b[2] <= x1]
        if len(own) < EDGE_ROW:
            continue
        top, bottom = np.median([b[1] for b in own]), np.median([b[3] for b in own])
        align = EDGE_ALIGN * lh
        letters = [b for b in letters if abs(b[1] - top) <= align and abs(b[3] - bottom) <= align
                   and _holes(gray, b) <= HALO_HOLES]
        # On paper a mark is no wider than a word gap: a wavy stroke of the drawing beside a row
        # (One Piece 1161 p7) is not its punctuation.
        marks = [b for b in marks if b[1] >= top - align and b[3] <= bottom + align
                 and max(b[2] - b[0], b[3] - b[1]) >= HALO_MARK * lh
                 and (rows is None or b[2] - b[0] <= PAPER_WORD * lh)]
        gap = max(3, int(round(lh * (FIT_GAP if rows is None else PAPER_WORD))))
        nx0, nx1 = x0, x1
        for pieces in (letters, marks):  # letters first, then a period or an apostrophe at the ends
            for b in sorted(pieces, key=lambda b: b[0]):
                if b[2] > nx1 and b[0] - nx1 <= gap:
                    nx1 = b[2]
            for b in sorted(pieces, key=lambda b: -b[2]):
                if b[0] < nx0 and nx0 - b[2] <= gap:
                    nx0 = b[0]
        if x0 - nx0 >= FIT_SIDE * lh:
            found.append((max(0, nx0 - 1), y0, x0, y1))
        if nx1 - x1 >= FIT_SIDE * lh:
            found.append((x1, y0, min(gw, nx1 + 1), y1))
    return found


def _holes(gray, box):
    """How many light holes the biggest dark piece in the box encloses."""
    x0, y0, x1, y1 = box
    dark = (gray[y0:y1, x0:x1] < INK_LEVEL).astype(np.uint8)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(dark, connectivity=8)
    if count < 2:
        return 0
    piece = labels == 1 + int(np.argmax(stats[1:, 4]))
    count, labels, stats, _ = cv2.connectedComponentsWithStats((~piece).astype(np.uint8), connectivity=4)
    h, w = piece.shape
    return sum(1 for x, y, bw, bh, _ in stats[1:] if x > 0 and y > 0 and x + bw < w and y + bh < h)


def _over_drawing(gray, line, lh):
    """True when the page beside a line is mostly not paper: a speech written over the drawing."""
    x0, y0, x1, y1 = line
    near, far = int(round(0.3 * lh)), int(round(1.3 * lh))
    sides = [gray[max(0, y0):y1, max(0, x0 - far):max(0, x0 - near)],
             gray[max(0, y0):y1, x1 + near:x1 + far]]
    pixels = np.concatenate([s.ravel() for s in sides])
    return pixels.size >= lh * lh and float(np.mean(pixels >= PAPER_LIGHT)) <= HALO_MARGIN


def _halo_row(gray, known, line, up):
    """The box of the row of halo letters right above (``up``) or below a line, or None."""
    x0, y0, x1, y1 = line
    lh = y1 - y0
    gh, gw = gray.shape
    wx0, wx1 = max(0, x0 - lh), min(gw, x1 + lh)
    wy0, wy1 = (max(0, y0 - 2 * lh), y0 + 2) if up else (y1 - 2, min(gh, y1 + 2 * lh))
    if wx1 <= wx0 or wy1 <= wy0:
        return None
    letters, marks = _halo_glyphs(gray, known, (wx0, wy0, wx1, wy1), lh)
    gap = EDGE_GAP * lh
    # Against the line: the bottom of the row over its top, or the top of the row under its bottom.
    letters = [b for b in letters if (y0 - gap <= b[3] <= y0 + 2 if up else y1 - 2 <= b[1] <= y1 + gap)]
    if not letters:
        return None
    top, bottom = np.median([b[1] for b in letters]), np.median([b[3] for b in letters])
    letters = [b for b in letters if abs(b[1] - top) <= EDGE_ALIGN * lh and abs(b[3] - bottom) <= EDGE_ALIGN * lh]
    if len(letters) < EDGE_ROW:
        return None
    rx0, ry0 = min(b[0] for b in letters), min(b[1] for b in letters)
    rx1, ry1 = max(b[2] for b in letters), max(b[3] for b in letters)
    if min(rx1, x1) - max(rx0, x0) <= 0.3 * min(rx1 - rx0, x1 - x0):
        return None  # beside the line, not over or under it
    # Punctuation and small letters of the row ("...", an apostrophe), within a word gap of it.
    word = max(3, int(round(lh * FIT_GAP)))
    for mx0, my0, mx1, my1 in sorted(marks, key=lambda b: -b[2] if b[0] < rx0 else b[0]):
        if my0 >= ry0 - 2 and my1 <= ry1 + 2 and (0 <= rx0 - mx1 <= word or 0 <= mx0 - rx1 <= word):
            rx0, rx1 = min(rx0, mx0), max(rx1, mx1)
    return max(0, rx0 - 1), max(0, ry0 - 1), min(gw, rx1 + 1), min(gh, ry1 + 1)


def _halo_glyphs(gray, known, window_box, lh):
    """(letters, marks): the dark pieces inside the window enclosed by a light halo, of a line's
    size (``lh``) or smaller (dots, an apostrophe); pieces cut by the window are the drawing."""
    wx0, wy0, wx1, wy1 = window_box
    window = gray[wy0:wy1, wx0:wx1]
    dark = (window < INK_LEVEL) & ~known[wy0:wy1, wx0:wx1]
    count, labels, stats, _ = cv2.connectedComponentsWithStats(dark.astype(np.uint8), connectivity=8)
    letters, marks = [], []
    for label in range(1, count):
        x, y, bw, bh = (int(v) for v in stats[label, :4])
        box = (wx0 + x, wy0 + y, wx0 + x + bw, wy0 + y + bh)
        if x == 0 or y == 0 or x + bw >= wx1 - wx0 or y + bh >= wy1 - wy0:
            continue  # cut by the window: the drawing runs on
        if not _on_paper(window, labels, label, stats[label]):
            continue  # not enclosed by the halo
        if bh <= 1.3 * lh and bw <= 2 * lh and stats[label, 4] >= GLYPH_FILL * bw * bh:
            (letters if bh >= 0.6 * lh else marks).append(box)
    return letters, marks


HALO_READ_PAD = 0.4  # line heights around a haloed line painted white for the OCR


def haloed_lines(gray, boxes):
    """Indexes of the lines written over the drawing in dark letters with a light halo."""
    found = []
    nothing = np.zeros(gray.shape, bool)
    for i, (x0, y0, x1, y1) in enumerate(boxes):
        lh = y1 - y0
        if lh <= 0 or not _over_drawing(gray, (x0, y0, x1, y1), lh):
            continue
        pad = int(round(0.3 * lh))
        window = (max(0, x0 - pad), max(0, y0 - pad), min(gray.shape[1], x1 + pad), min(gray.shape[0], y1 + pad))
        if len(_halo_glyphs(gray, nothing, window, lh)[0]) >= EDGE_ROW:
            found.append(i)
    return found


def halo_reading(image, boxes):
    """A copy of the page for the OCR where the drawing around haloed lines is white.

    Manga teste p11: the OCR read the streaks of the drawing next to the halo as strokes ("GET
    USED TO THIS" read "TIUSE ITOITHI", "LUCIUS" read "LLNCNUS" in another chapter): the
    translation came out with the wrong sense, or the speech stayed in English.  Only the dark
    pieces enclosed by the halo (the letters) are kept around the lines; the block is painted as
    one, or each line's margin would erase the letters of the next.
    """
    out = np.array(image, copy=True)
    if not boxes:
        return out
    gray = cv2.cvtColor(np.ascontiguousarray(out[:, :, :3]), cv2.COLOR_RGB2GRAY)
    lh = float(np.median([b[3] - b[1] for b in boxes]))
    pad = max(3, int(round(HALO_READ_PAD * lh)))
    area = np.zeros(gray.shape, np.uint8)
    for x0, y0, x1, y1 in boxes:
        area[max(0, y0 - pad):y1 + pad, max(0, x0 - pad):x1 + pad] = 1
    inside = area > 0
    edge = inside & ~(cv2.erode(area, np.ones((3, 3), np.uint8)) > 0)
    dark = (gray < INK_LEVEL) & inside
    count, labels, stats, _ = cv2.connectedComponentsWithStats(dark.astype(np.uint8), connectivity=8)
    cut = np.zeros(count, bool)
    cut[np.unique(labels[edge & dark])] = True  # the drawing runs on past the block
    # A letter is on its line; the drawing between two lines, closed by their halos, is not.
    on_lines = np.zeros(gray.shape, bool)
    for x0, y0, x1, y1 in boxes:
        on_lines[max(0, y0):y1, max(0, x0):x1] = True
    cut |= np.bincount(labels[on_lines], minlength=count) < 0.5 * stats[:, cv2.CC_STAT_AREA]
    letters = np.zeros(gray.shape, bool)
    for label in range(1, count):
        if cut[label] or stats[label, 4] < 3:
            continue
        x, y, w, h = (int(v) for v in stats[label, :4])
        y0, x0 = max(0, y - 3), max(0, x - 3)
        if _on_paper(gray[y0:y + h + 3, x0:x + w + 3], labels[y0:y + h + 3, x0:x + w + 3], label,
                     (x - x0, y - y0, w, h)):
            letters[y0:y + h + 3, x0:x + w + 3] |= labels[y0:y + h + 3, x0:x + w + 3] == label
    out[inside & ~letters] = 255
    return out


def _line_runs(ink, box, height):
    """Row runs of ink a box takes part in, read a little past its top and bottom."""
    h = ink.shape[0]
    x0, y0, x1, y1 = box
    reach = int(round(SPLIT_REACH * height))
    wy0, wy1 = max(0, y0 - reach), min(h, y1 + reach)
    runs = []
    for r0, r1 in _runs(ink[wy0:wy1, x0:x1].any(axis=1)):
        if r1 - r0 >= MIN_PART * height and min(wy0 + r1, y1) - max(wy0 + r0, y0) >= SPLIT_INSIDE * height:
            runs.append((wy0 + r0, wy0 + r1))
    return runs


def _ink_span(ink, x0, x1, y0, y1, height, others):
    """Columns of the lettering in rows y0..y1 that reach the box x0..x1, stopping at other boxes."""
    w = ink.shape[1]
    lo, hi = 0, w
    for ox0, oy0, ox1, oy1 in others:  # a neighbour on the same row bounds the line
        if min(y1, oy1) - max(y0, oy0) > 0.5 * (y1 - y0):
            if ox1 <= x0:
                lo = max(lo, ox1)
            elif ox0 >= x1:
                hi = min(hi, ox0)
    band = ink[y0:y1, lo:hi]
    cols = band.any(axis=0)
    # Outside the box, ink that only grazes the top or bottom rows of the line and runs on past
    # them is a letter of another line or of the drawing, not of this one (Manga teste 2 p7: the
    # "M" of "A / SET / MEAL", stacked upright beside "HELL?", was taken in and cleaned off).
    if y1 > y0:
        crosses = np.zeros_like(cols)
        if y0 > 0:
            crosses |= ink[y0 - 1, lo:hi] & ink[y0, lo:hi]
        if y1 < ink.shape[0]:
            crosses |= ink[y1, lo:hi] & ink[y1 - 1, lo:hi]
        outside = (np.arange(lo, hi) < x0) | (np.arange(lo, hi) >= x1)
        cols &= ~(crosses & outside & (band.sum(axis=0) < FIT_GRAZE * (y1 - y0)))
    # Letter spacing only: a mark beyond a word gap (a sound effect on the bubble outline) stays out.
    gap = max(3, int(round(height * FIT_GAP)))
    on = np.flatnonzero(cols)
    if not len(on):
        return x0, x1
    # Runs of letters, words joined across gaps up to ``gap``; every run that meets the box
    # is the line (a box ending inside the last word, "ISN'T IT?", still holds that word).
    runs = []
    for c in on + lo:
        if not runs or c - runs[-1][1] > gap:
            runs.append([c, c + 1])
        runs[-1][1] = c + 1
    meeting = [(a, b) for a, b in runs if b >= x0 and a <= x1]
    if not meeting:
        return x0, x1
    return min(x0, int(meeting[0][0])), max(x1, int(meeting[-1][1]))


GLYPH_FILL = 0.15  # a letter fills at least this share of its box; a thin slanted stroke of the art does not
GLYPH_PAPER = 0.6  # and at least this share of the pixels just around it is paper
GLYPH_ALIGN = 0.1  # a letter whose top and bottom are this share of the line height from the line's...
GLYPH_WORD = 1.0   # ...is taken in this many line heights away (a word gap), not just a letter gap


def _on_paper(window, labels, label, stat):
    """True when the pixels right around a dark piece are mostly paper (or a light halo).

    A letter the detector missed sits on the paper of its line; a piece of the drawing beside
    the line (the bottles on a shelf next to "GO-AGAIN,") is among the greys of the drawing.
    """
    x, y, w, h = (int(v) for v in stat[:4])
    y0, y1, x0, x1 = max(0, y - 2), min(window.shape[0], y + h + 2), max(0, x - 2), min(window.shape[1], x + w + 2)
    piece = (labels[y0:y1, x0:x1] == label).astype(np.uint8)
    ring = (cv2.dilate(piece, np.ones((5, 5), np.uint8)) > 0) & (piece == 0)
    return bool(ring.any()) and float(np.mean(window[y0:y1, x0:x1][ring] >= PAPER_LIGHT)) >= GLYPH_PAPER


def _glyph_span(gray, x0, x1, r0, r1, height, lo, hi, others=()):
    """Widen x0..x1 over dark glyphs of the image that sit inside the row band r0..r1.

    The detector mask can miss the first letter of a bold italic word (the "A" of
    "AMOUNT", read "MOUN").  A letter stays inside its line; a bubble outline or
    the art runs above or below it and is never taken.  Neither is the end of a speed
    line that stops at the halo of the letters, as short as a letter but thin and slanted
    (8% of its box, against 25% for the thinnest letter): the box took the black ground
    beside it, and the speech was taken for light letters on black.
    """
    h, w = gray.shape
    margin = max(2, int(round(0.15 * height)))
    reach = int(round(2 * height))
    wx0, wx1 = max(lo, x0 - reach), min(hi, x1 + reach)
    wy0, wy1 = max(0, r0 - margin - 1), min(h, r1 + margin + 1)
    if wx1 <= wx0 or wy1 <= wy0:
        return x0, x1
    window = gray[wy0:wy1, wx0:wx1]
    dark = (window < INK_LEVEL).astype(np.uint8)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(dark, connectivity=8)
    found = [(int(sx), int(sy), int(sx + sw), int(sy + sh)) for k, (sx, sy, sw, sh, area) in enumerate(stats[1:], 1)
             if sy > 0 and sy + sh < wy1 - wy0 and sh >= 0.3 * (r1 - r0) and area >= GLYPH_FILL * sw * sh
             and _on_paper(window, labels, k, stats[k])]
    # Two letters of one line never stand one over the other: those are letters written upright,
    # down the drawing beside the line (Manga teste 2 p7: the "M" and "E" of "A / SET / MEAL"
    # beside "HELL?" were taken in and cleaned off the art).
    def stacked(a, b):
        return (a is not b and min(a[2], b[2]) - max(a[0], b[0]) > 0.5 * min(a[2] - a[0], b[2] - b[0])
                and (a[3] <= b[1] or b[3] <= a[1]))
    # The letter over or under one may stand past the rows of the line: a laugh written down a
    # bubble outline beside the line (Manga teste 2 p2, "AHAHA" beside "I'M ALWAYS"), its letters
    # stepping down.  Pieces a line height above and below count too, save those inside the other
    # lines' boxes (the line above, over a letter the detector missed).
    ty0, ty1 = max(0, wy0 - int(round(height))), min(h, wy1 + int(round(height)))
    near = list(found)
    if ty0 < wy0 or ty1 > wy1:
        tall = (gray[ty0:ty1, wx0:wx1] < INK_LEVEL).astype(np.uint8)
        tcount, _, tstats, _ = cv2.connectedComponentsWithStats(tall, connectivity=8)
        for sx, sy, sw, sh, area in tstats[1:]:
            box = (wx0 + int(sx), ty0 + int(sy), wx0 + int(sx + sw), ty0 + int(sy + sh))
            # Letter-sized only: a rule under the line or a panel border is no letter over it.
            if (sh < 0.3 * (r1 - r0) or sh > 2 * (r1 - r0) or sw > 2 * (r1 - r0)
                    or area < GLYPH_FILL * sw * sh):
                continue
            cx, cy = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
            if any(ox0 <= cx <= ox1 and oy0 <= cy <= oy1 for ox0, oy0, ox1, oy1 in others):
                continue
            near.append((box[0] - wx0, box[1] - wy0, box[2] - wx0, box[3] - wy0))
    loose = [a for a in found if not any(stacked(a, b) for b in near)]
    gap = max(3, int(round(height * FIT_GAP)))
    # A letter standing on the line's own top and bottom rows is of the line a word gap off too
    # (Manga teste 2 p3: the "A" of "A LIVELY AND ENJOYABLE..." was left on the page).
    align = max(2, int(round(GLYPH_ALIGN * (r1 - r0))))
    word = max(gap, int(round(height * GLYPH_WORD)))
    glyphs = [(wx0 + a[0], wx0 + a[2],
               word if (abs(wy0 + a[1] - r0) <= align and abs(wy0 + a[3] - r1) <= align) else gap)
              for a in loose]
    start = (x0, x1)
    changed = True
    while changed:
        changed = False
        for g0, g1, step in glyphs:
            if g0 < x0 and x0 - g1 <= step:
                x0, changed = g0, True
            if g1 > x1 and g0 - x1 <= step:
                x1, changed = g1, True
    # Grown to the edge of the window: the line may run on past it.
    if (x0, x1) != start and (x0 - wx0 < reach // 2 < x0 - lo or wx1 - x1 < reach // 2 < hi - x1):
        return _glyph_span(gray, x0, x1, r0, r1, height, lo, hi, others)
    return x0, x1


def _valley_runs(counts, r0, r1):
    """Rows r0..r1 cut where the ink nearly stops.

    Lines that touch (outlined lettering, tight leading) have a row or two with only a
    few pixels between them.  ``counts`` is the ink per row.
    """
    body = counts[r0:r1]
    valley = body > FIT_VALLEY * float(np.median(body[body > 0]))
    return [(r0 + a, r0 + b) for a, b in _runs(valley, gap=0)]


def _paper_row(gray, y, x0, x1):
    """True when row ``y`` of the page is light paper from x0 to x1 (no letter, no dark ground)."""
    return 0 <= y < gray.shape[0] and bool((gray[y, x0:x1] >= PAPER_LIGHT).all())


def _large_line(gray, runs, x0, x1, height):
    """True when ``runs`` is one line of larger letters between columns x0 and x1 of the page.

    Measured on the letters of the page, with paper right above and below them: the mask can be
    one blob over several lines, and on a dark ground every row is dark.  The letters stand about
    the whole height of their ink: small letters beside a taller drawing (a credits line touching
    a logo) or two lines of smaller letters are not one large line.
    """
    if len(runs) != 1:
        return False
    r0, r1 = runs[0]
    if r1 - r0 > FIT_LARGE * height or not _paper_row(gray, r0 - 2, x0, x1) or not _paper_row(gray, r1 + 1, x0, x1):
        return False
    letters = gray[r0:r1, x0:x1] < INK_LEVEL
    if len(_valley_runs(letters.sum(axis=1), 0, r1 - r0)) != 1:
        return False
    rows = np.flatnonzero(letters.any(axis=1))
    span = int(rows[-1] - rows[0] + 1) if len(rows) else 0
    # The height of the letter at half the ink, so the dots of "?!" and "..." weigh little; a comma
    # or a speck under a share of the span squared (pixels) does not count at all.
    n, _, stats, _ = cv2.connectedComponentsWithStats(letters.astype(np.uint8), connectivity=8)
    pieces = sorted((int(stats[k][3]), int(stats[k][4])) for k in range(1, n) if stats[k][4] >= FIT_MARK * span * span)
    if not pieces:
        return False
    weight = np.cumsum([area for _, area in pieces])
    # ...and most pieces are letters of about that height: not small letters beside one solid symbol.
    return (pieces[int(np.searchsorted(weight, weight[-1] / 2))][0] >= FIT_FILL * span
            and pieces[len(pieces) // 2][0] >= FIT_FILL_ANY * span)


def fit_lines(ink, items, height, changes, gray=None, valley=False):
    """Fit line boxes to the lettering of the detector mask before OCR.

    Grand Blue 102 pp. 27/42/47: a box 13 px tall over letters 17 px tall, or one
    that started after the first letter ("MOUN" for "AMOUNT"), made the OCR drop
    the line or misread it, and the speech came out split or wrong.  Boxes that
    share whole rows (one box over "NOW," and half of the next line, another over
    the next two lines) are cut again, one box per row of letters.  A box that
    already holds its line is left exactly as it is.
    """
    boxes = [b for b, _ in items]
    n = len(items)
    parent = list(range(n))
    def root(i):
        while parent[i] != i:
            i = parent[i]
        return i
    def local(box):
        # The lines of a bubble much smaller than the page's (Manga teste 2 p9: 26 px lines on a
        # page whose shout set 66) are measured on their own rows.
        x0, y0, x1, y1 = (max(0, int(v)) for v in box)
        return _own_height(ink[y0:y1, x0:x1], height)
    for i in range(n):
        for j in range(i + 1, n):
            a, b = boxes[i], boxes[j]
            rows = min(a[3], b[3]) - max(a[1], b[1])
            cols = min(a[2], b[2]) - max(a[0], b[0])
            pair = local((min(a[0], b[0]), min(a[1], b[1]), max(a[2], b[2]), max(a[3], b[3]))) if rows > 0 else height
            if rows > 0 and cols > 0 and pair < height:
                # Measured on its own small lines, only the shared rows that hold lettering count: two
                # slanted boxes of a small bubble reach a few empty rows into each other ("TO" over
                # "WORKING", Manga teste 2 p4), and cutting them again left boxes too tight for the OCR.
                sy0, sy1 = max(int(a[1]), int(b[1]), 0), max(0, int(min(a[3], b[3])))
                sx0, sx1 = max(int(a[0]), int(b[0]), 0), max(0, int(min(a[2], b[2])))
                rows = int(ink[sy0:sy1, sx0:sx1].any(axis=1).sum())
            if rows >= FIT_OVERLAP * pair and cols > 0.3 * min(a[2] - a[0], b[2] - b[0]) \
                    and a[2] - a[0] > a[3] - a[1] and b[2] - b[0] > b[3] - b[1]:
                parent[root(i)] = root(j)
    groups = {}
    for i in range(n):
        groups.setdefault(root(i), []).append(i)
    out = []
    for members in groups.values():
        # Only when a box holds two lines or more: boxes of a tilted paragraph overlap a little anyway.
        union = (min(boxes[i][0] for i in members), min(boxes[i][1] for i in members),
                 max(boxes[i][2] for i in members), max(boxes[i][3] for i in members))
        group_height = local(union) if len(members) >= 2 else height
        if len(members) >= 2 and max(boxes[i][3] - boxes[i][1] for i in members) >= FIT_TALL * group_height:
            x0, y0, x1, y1 = union
            parts = []
            counts = ink[y0:y1, x0:x1].sum(axis=1)
            rows = counts > 0
            runs = []
            for r0, r1 in _runs(rows):
                if r1 - r0 <= SPLIT_FACTOR * group_height:
                    runs.append((r0, r1))
                    continue
                runs.extend(_valley_runs(counts, r0, r1))
            for r0, r1 in runs:
                if r1 - r0 < MIN_PART * group_height:
                    continue
                cols = np.flatnonzero(ink[y0 + r0:y0 + r1, x0:x1].any(axis=0))
                # The row keeps its letters past the boxes ("ISN'T IT?" lost "IT?").
                px0, px1 = _ink_span(ink, x0 + int(cols[0]), x0 + int(cols[-1]) + 1, y0 + r0, y0 + r1, height,
                                     [b for j, b in enumerate(boxes) if j not in members])
                part = (px0, y0 + r0, px1, y0 + r1)
                # The source is the box holding most of the row.
                best = max(members, key=lambda i: min(part[3], boxes[i][3]) - max(part[1], boxes[i][1]))
                parts.append((part, items[best][1]))
            if len(parts) >= 2:
                out.extend(parts)
                changes.append(("refit", union, [b for b, _ in parts]))
                continue
        for i in members:
            box, source = items[i]
            x0, y0, x1, y1 = box
            runs = _line_runs(ink, box, height) if x1 - x0 > y1 - y0 else []
            # A run with no row of near-empty ink inside is one line, even taller than the page's usual
            # line: "HOWEVER..." or "NO," alone in a caption, in larger letters (webtoon p26, p36).
            large = gray is not None and _large_line(gray, runs, x0, x1, height)
            cut = False
            if valley and not large and len(runs) == 1 and runs[0][1] - runs[0][0] > SPLIT_CHECK * height:
                # Lines with tight leading touch through a stray dot or the tip of a letter: cut
                # where the ink nearly stops, and keep the line that holds the box.  A box 11 px
                # tall over letters 14 px tall, joined to the line above, read "DP".
                pieces = [(a, b) for a, b in _valley_runs(ink[:, x0:x1].sum(axis=1), *runs[0])
                          if b - a >= MIN_PART * height]
                if pieces:
                    runs, cut = [max(pieces, key=lambda p: min(p[1], y1) - max(p[0], y0))], True
            # Only a run one line tall: a taller one is several lines, left to the split above.
            if len(runs) != 1 or runs[0][1] - runs[0][0] > SPLIT_CHECK * height and not large:
                out.append(items[i])
                continue
            r0, r1 = runs[0]
            others = [b for j, b in enumerate(boxes) if j != i]
            # Lines with tight leading touch, and the run of ink goes on into the next line: the box
            # never takes the rows of the box of the line above or below it (Manga teste 2 p7: "WHY
            # CAN'T YOU" grew over "AFFORD TO SPEND", which, cut to a sliver, was never read).
            for ox0, oy0, ox1, oy1 in others:
                if min(x1, ox1) - max(x0, ox0) <= OVERLAP_SIDE * min(x1 - x0, ox1 - ox0):
                    continue
                if oy0 + oy1 > y0 + y1 and oy0 < r1:
                    r1 = max(y1, oy0)
                elif oy0 + oy1 < y0 + y1 and oy1 > r0:
                    r0 = min(y0, oy1)
            # Even a row of the letters left outside the box makes the OCR drop the line.
            tall = r0 < y0 or r1 > y1
            if gray is not None:
                lo = max([b[2] for b in others if min(r1, b[3]) - max(r0, b[1]) > 0.5 * (r1 - r0) and b[2] <= x0] + [0])
                hi = min([b[0] for b in others if min(r1, b[3]) - max(r0, b[1]) > 0.5 * (r1 - r0) and b[0] >= x1]
                         + [ink.shape[1]])
            for line in ((max(height, r1 - r0), height) if large else (height,)):  # larger letters, wider spacing
                nx0, nx1 = _ink_span(ink, x0, x1, r0, r1, line, others)
                if gray is not None:
                    nx0, nx1 = _glyph_span(gray, nx0, nx1, r0, r1, line, lo, hi, others)
                # Larger letters have paper right above them and a little below them (the tail of a
                # comma) to the ends of the line: a drawing that runs past the line (a face beside
                # "ANYHOW,") falls back to the usual spacing.
                if not large or (_paper_row(gray, r0 - 2, nx0, nx1)
                                 and _paper_row(gray, r1 + int(FIT_TAIL * (r1 - r0)), nx0, nx1)):
                    break
            wide = x0 - nx0 >= FIT_SIDE * height or nx1 - x1 >= FIT_SIDE * height
            if not (tall or wide):
                out.append(items[i])
                continue
            # A pixel of margin: the OCR misreads a line whose box clips the letters.
            fitted = (max(0, nx0 - 1), max(0, (r0 if tall else min(y0, r0)) - 1),
                      min(ink.shape[1], nx1 + 1), min(ink.shape[0], (r1 if tall else max(y1, r1)) + 1))
            out.append((fitted, source))
            changes.append(("valley" if cut else "fit", box, [fitted]))
    return out


# Two columns of text side by side in one bubble --------------------------------

COLUMN_GAP = 0.3      # blank stripe through every line of a stack, in line heights
COLUMN_ROW_GAP = 0.6  # a line crossing the stripe has this much blank there
COLUMN_WORD_GAP = 2   # and that blank is this many times its widest word gap
COLUMN_PAIRS = 2      # unless this many lines wholly on each side share their rows: two columns side by side
INK_LEVEL = 110       # dark lettering on a light bubble


def _stacks(boxes):
    """Groups of line boxes stacked one under the other (overlapping horizontally)."""
    parent = list(range(len(boxes)))

    def root(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i
    for i, a in enumerate(boxes):
        for j in range(i + 1, len(boxes)):
            b = boxes[j]
            height = min(a[3] - a[1], b[3] - b[1])
            if max(a[1], b[1]) - min(a[3], b[3]) <= 0.8 * height and min(a[2], b[2]) > max(a[0], b[0]):
                parent[root(i)] = root(j)
    groups = {}
    for i in range(len(boxes)):
        groups.setdefault(root(i), []).append(i)
    return list(groups.values())


def _side_by_side(left, right):
    """Pairs of line boxes, one from each list, that share most of their rows."""
    pairs = 0
    for a in left:
        for b in right:
            rows = min(a[3], b[3]) - max(a[1], b[1])
            if rows > 0.5 * min(a[3] - a[1], b[3] - b[1]):
                pairs += 1
    return pairs


def column_cuts(gray, boxes):
    """{line index: (x0, x1)} for line boxes that run across two columns of text.

    Grand Blue p19 ("YOU / GOTTA / RELAX." beside "THERE'S NO POINT / TRYING / TO
    POWER / THROUGH / IT.") and p7 ("BOAT'S / FULL / UP." beside "SORRY / Y'ALL."):
    the detector drew one box over "YOU TO POWER", so the OCR read the two
    speeches interleaved.  A blank vertical stripe through a whole stack of lines,
    with lines on both sides of it, is the gutter between two columns when the
    lines it crosses have a much wider blank there than between their words.
    """
    gray = np.asarray(gray)
    cuts = {}
    for idx in _stacks(boxes):
        if len(idx) < 3:
            continue
        height = float(np.median([boxes[i][3] - boxes[i][1] for i in idx]))
        x0, x1 = min(boxes[i][0] for i in idx), max(boxes[i][2] for i in idx)
        ink = np.zeros((len(idx), x1 - x0), bool)
        for k, i in enumerate(idx):
            bx0, by0, bx1, by1 = boxes[i]
            ink[k, bx0 - x0:bx1 - x0] = (gray[by0:by1, bx0:bx1] < INK_LEVEL).any(axis=0)
        blank = ~ink.any(axis=0)
        best, x = None, 0
        while x < len(blank):
            if not blank[x]:
                x += 1
                continue
            start = x
            while x < len(blank) and blank[x]:
                x += 1
            if start == 0 or x >= len(blank) or x - start < COLUMN_GAP * height:
                continue
            left = {k for k in range(len(idx)) if ink[k, :start].any()}
            right = {k for k in range(len(idx)) if ink[k, x:].any()}
            both = left & right
            if not both or len(left) < 2 or len(right) < 2:
                continue
            # Lines wholly on each side at the same height: two columns read side by side, even
            # when the gutter is narrow (Grand Blue 102 p33: a white outline runs into the bubble
            # beside it).  One speech never has two of its lines next to each other.
            side = _side_by_side([boxes[idx[k]] for k in left - right], [boxes[idx[k]] for k in right - left]) >= COLUMN_PAIRS
            ok = True
            for k in ([] if side else both):
                cols = np.flatnonzero(ink[k])
                last = cols[cols < start].max()
                first = cols[cols >= x].min()
                words = [b - a - 1 for a, b in zip(cols, cols[1:]) if b - a > 1 and not (a == last and b == first)]
                gap = first - last - 1
                if gap < COLUMN_ROW_GAP * height or (words and gap < COLUMN_WORD_GAP * max(words)):
                    ok = False
            if ok and (best is None or x - start > best[1] - best[0]):
                best = (start, x)
        if best:
            gx0, gx1 = x0 + best[0], x0 + best[1]
            for i in idx:
                if boxes[i][0] < gx0 and boxes[i][2] > gx1:
                    cuts[i] = (gx0, gx1)
        else:
            cuts.update(_row_gutters(ink, [boxes[i] for i in idx], idx, x0, height))
    return cuts


COLUMN_SLANT_ROWS = 3  # rows in a row whose gutters line up make two columns without a straight blank stripe
COLUMN_SLANT_DRIFT = 0.6  # a gutter lines up with the one above when they share columns or lie this close, in line heights


def _row_gutters(ink, boxes, idx, x0, height):
    """{line index: (x0, x1)} for two columns whose gutter is no straight stripe through the stack.

    Manga teste 2 p4: italic columns side by side, the gutter drifting a few pixels a row and
    the left column running on under the right one.  Each row's widest blank, much wider than
    its word spaces, is its gutter; three rows or more one under the other whose gutters line
    up are two columns, and each of those rows is cut at its own gutter.  A line with no
    gutter of its own breaks the chain only when its ink crosses the gutter above.
    """
    rows = []
    for k in range(len(boxes)):
        cols = np.flatnonzero(ink[k])
        gaps = [(int(a) + 1, int(b)) for a, b in zip(cols, cols[1:]) if b - a > 1]
        if not gaps:
            rows.append(None)
            continue
        widest = max(gaps, key=lambda g: g[1] - g[0])
        words = [b - a for a, b in gaps if (a, b) != widest]
        width = widest[1] - widest[0]
        if width < COLUMN_ROW_GAP * height or (words and width < COLUMN_WORD_GAP * max(words)):
            rows.append(None)
        else:
            rows.append(widest)
    order = sorted(range(len(boxes)), key=lambda k: boxes[k][1])
    cuts, chain = {}, []

    def close(chain):
        if len(chain) >= COLUMN_SLANT_ROWS:
            for k in chain:
                cuts[idx[k]] = (x0 + rows[k][0], x0 + rows[k][1])

    for k in order:
        gap = rows[k]
        if gap is None:
            # A line wholly on one side of the gutter (a column's own line the detector boxed
            # alone) leaves the chain going; a line across it ends the columns.
            if chain and ink[k, rows[chain[-1]][0]:rows[chain[-1]][1]].any():
                close(chain)
                chain = []
            continue
        if chain:
            prev = rows[chain[-1]]
            drift = max(gap[0] - prev[1], prev[0] - gap[1])
            if drift > COLUMN_SLANT_DRIFT * height:
                close(chain)
                chain = []
        chain.append(k)
    close(chain)
    return cuts


# Two paragraphs side by side that the detector boxed together --------------------

BLOCK_GAP_X = 0.3   # letters closer than twice this (line heights) sideways are one paragraph
BLOCK_GAP_Y = 0.5   # and lines closer than twice this (line heights) one under the other
BLOCK_SHARE = 0.15  # a paragraph holds at least this share of a box's ink to cut the box


def text_blocks(mask, boxes):
    """Labels of the paragraphs of the detector mask: letters joined across word and line gaps."""
    mask = np.asarray(mask) > 127
    heights = [b[3] - b[1] for b in boxes if b[2] - b[0] > b[3] - b[1]]
    if not heights:
        return mask, None
    height = float(np.median(heights))
    gx, gy = max(1, int(round(BLOCK_GAP_X * height))), max(1, int(round(BLOCK_GAP_Y * height)))
    grown = cv2.dilate(mask.astype(np.uint8), np.ones((2 * gy + 1, 2 * gx + 1), np.uint8))
    return mask, cv2.connectedComponents(grown, connectivity=8)[1]


def _box_blocks(mask, labels, box):
    """{paragraph label: ink pixels} of the paragraphs a box holds a real share of."""
    x0, y0, x1, y1 = (int(v) for v in box)
    ink = labels[y0:y1, x0:x1][mask[y0:y1, x0:x1]]
    if not ink.size:
        return {}
    ids, counts = np.unique(ink, return_counts=True)
    return {int(i): int(c) for i, c in zip(ids, counts) if c >= BLOCK_SHARE * ink.size}


def _paragraphs(mask, labels, boxes):
    """Paragraph labels that hold the main ink of two line boxes or more."""
    count = {}
    for box in boxes:
        blocks = _box_blocks(mask, labels, box)
        if blocks:
            main = max(blocks, key=blocks.get)
            count[main] = count.get(main, 0) + 1
        for label in blocks:  # a box across two paragraphs is a line of each
            if len(blocks) >= 2:
                count[label] = count.get(label, 0) + 1
    return {label for label, n in count.items() if n >= 2}


def block_cuts(mask, boxes):
    """{line index: [(x0, x1), ...]} for line boxes across two paragraphs side by side.

    Grand Blue 102 p3: "LET'S / JUST DO / AS HE / SAYS." in a bubble open to the page,
    and "I JUST / KNOW IT'LL / COME BACK..." written on the page beside it, with no
    outline between them; the detector drew one box over "I JUST  AS HE" and another
    over "KNOW IT'LL  SAYS.", and the two speeches were read as one.  The letters of
    each paragraph are joined across word and line gaps; a box whose ink falls in two
    such paragraphs, each of two lines or more, is cut between them.  Spaced-out words
    of one speech, or a lone word beside it, are never cut off.
    """
    mask, labels = text_blocks(mask, boxes)
    if labels is None:
        return {}
    paragraphs = _paragraphs(mask, labels, boxes)
    cuts = {}
    for i, (x0, y0, x1, y1) in enumerate(boxes):
        if x1 - x0 <= y1 - y0:
            continue
        blocks = _box_blocks(mask, labels, (x0, y0, x1, y1))
        if len(blocks) < 2 or not set(blocks) <= paragraphs:
            continue
        spans = []
        for label in blocks:
            cols = np.flatnonzero(((labels[y0:y1, x0:x1] == label) & mask[y0:y1, x0:x1]).any(axis=0))
            spans.append((x0 + int(cols[0]), x0 + int(cols[-1]) + 1))
        spans.sort()
        if all(a[1] < b[0] for a, b in zip(spans, spans[1:])):  # side by side, never interleaved
            cuts[i] = spans
    return cuts


# One line across two bubbles joined side by side ----------------------------------

GAP_SPLIT = 1.0  # blank between two words of a line, in letter heights of the smaller one
GAP_SPECK = 2    # px of blank tolerated inside one word
GAP_PAD = 2      # px kept above and below the letters of each part


def gap_cuts(mask, gray, boxes):
    """{line index: [(x0, y0, x1, y1), ...]} for line boxes across two bubbles that touch.

    One Piece 1161 p7: "?!" in one bubble and "KOFF..." in the bubble grown out of
    it, with no outline between them on the line; the detector drew one box over
    both and the region was taken for art.  A blank as wide as the letters beside it,
    with the outline of the bubbles poking into it, is the seam of the two bubbles.
    Spaced-out words in one bubble have only paper between them and are never cut.
    Dots and specks ride along with the word they follow.
    """
    mask = np.asarray(mask) > 127
    gray = np.asarray(gray)
    cuts = {}
    for i, (x0, y0, x1, y1) in enumerate(boxes):
        x0, y0 = max(0, int(x0)), max(0, int(y0))
        x1, y1 = int(x1), int(y1)
        ink = mask[y0:y1, x0:x1]
        if not ink.size or x1 - x0 <= y1 - y0:
            continue
        words = _runs(ink.any(axis=0), GAP_SPECK)
        if len(words) < 2:
            continue
        # The mask often covers only part of each letter: their height is read on the page's ink
        # the mask touches; the outline poking in is ink the mask never touches.
        page_ink = gray[y0:y1, x0:x1] < INK_LEVEL
        _, labels = cv2.connectedComponents(page_ink.astype(np.uint8), connectivity=8)
        touched = np.unique(labels[page_ink & ink])
        letters_ink = np.isin(labels, touched[touched > 0]) | ink
        spans_y = []
        for a, b in words:
            rows = np.flatnonzero(letters_ink[:, a:b].any(axis=1))
            spans_y.append((int(rows[0]), int(rows[-1]) + 1))
        heights = [r1 - r0 for r0, r1 in spans_y]
        letters = [h >= MIN_PART * max(heights) for h in heights]

        def word_from(k, step):
            while 0 <= k < len(words) and not letters[k]:
                k += step
            return k if 0 <= k < len(words) else None

        near = cv2.dilate(letters_ink.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
        dark = page_ink & ~near
        parts = [[words[0][0], words[0][1], letters[0]]]
        for k in range(1, len(words)):
            a, b = words[k]
            left, right = word_from(k - 1, -1), word_from(k, 1)
            seam = False
            if left is not None and right is not None:
                small = min((left, right), key=lambda j: heights[j])
                r0, r1 = spans_y[small]
                stripe = dark[:, parts[-1][1]:a]
                # Paper all along the smaller letters (a letter the mask missed is dark there),
                # and the outline coming in from the top or the bottom of the box.
                seam = a - parts[-1][1] >= GAP_SPLIT * heights[small] and not stripe[r0:r1].any() \
                    and (stripe[0].any() or stripe[-1].any())
            if seam:
                parts.append([a, b, letters[k]])
            else:
                parts[-1][1] = b
                parts[-1][2] = parts[-1][2] or letters[k]
        spans = []
        for a, b, has_letters in parts:
            if spans and not has_letters:
                spans[-1][1] = b
            elif spans and not spans[-1][2]:
                spans[-1][1:] = [b, True]
            else:
                spans.append([a, b, has_letters])
        if len(spans) >= 2:
            # Each part as tall as its own letters: small letters in the full height of the box are
            # read as noise ("KOFF..." read "46").
            cuts[i] = []
            for a, b, _ in spans:
                rows = np.flatnonzero(letters_ink[:, a:b].any(axis=1))
                cuts[i].append((x0 + a, max(y0, y0 + int(rows[0]) - GAP_PAD), x0 + b,
                                min(y1, y0 + int(rows[-1]) + 1 + GAP_PAD)))
    return cuts


SIZE_JUMP = 1.8   # words this many times taller than the next one on a line are another speech
SIZE_GAP = 1.0    # ... when the blank between them is at least this many small-letter heights
SIZE_ALIKE = 0.25 # letters of a word are about as tall as each other: within this share of their height
SIZE_WORD = 0.33  # letters closer than this share of the line box height are one word
SIZE_LETTER = 8   # px: smaller pieces are dots and specks, not letters


def size_cuts(gray, boxes):
    """{line index: [(x0, y0, x1, y1), ...]} for line boxes over two speeches in letters of very
    different sizes side by side.

    Manga teste 2 p2: "IN SHORT," in small letters in a lobe of the bubble beside "NEED TO" in big
    ones; the detector drew one box over both, and the two speeches were read and translated as
    one.  Each part is as tall as its own letters.  Dots, commas and dashes ride with their word.
    """
    gray = np.asarray(gray)
    cuts = {}
    for i, (x0, y0, x1, y1) in enumerate(boxes):
        x0, y0, x1, y1 = max(0, int(x0)), max(0, int(y0)), int(x1), int(y1)
        ink = gray[y0:y1, x0:x1] < INK_LEVEL
        if not ink.size or x1 - x0 <= y1 - y0:
            continue
        # Words: letters closer than a third of the box height (spaced-out capitals stay one word).
        words = _runs(ink.any(axis=0), max(GAP_SPECK, int(SIZE_WORD * (y1 - y0))))
        if len(words) < 2:
            continue
        # A word's height is the usual height of its letters: a word of the next line poking
        # into the box above or below it does not count.
        count, _, stats, _ = cv2.connectedComponentsWithStats(ink.astype(np.uint8), connectivity=8)
        heights, letters = [], []
        for a, b in words:
            own = [stats[c, cv2.CC_STAT_HEIGHT] for c in range(1, count)
                   if a <= stats[c, cv2.CC_STAT_LEFT] + stats[c, cv2.CC_STAT_WIDTH] / 2 < b]
            h = float(np.median(own)) if own else 0.0
            heights.append(h)
            # A word of clean letters: at least two pieces about as tall as each other (screentone
            # or a halo breaks letters into specks of every size, and a lone "I" says little).
            alike = sum(1 for v in own if abs(v - h) <= SIZE_ALIKE * h)
            letters.append(h >= SIZE_LETTER and alike >= 2)
        parts = [[0]]
        for k in range(1, len(words)):
            left = next((j for j in reversed(parts[-1]) if letters[j]), None)
            if left is not None and letters[k]:
                big, small = max(heights[left], heights[k]), min(heights[left], heights[k])
                if big >= SIZE_JUMP * small and words[k][0] - words[left][1] >= SIZE_GAP * small:
                    parts.append([k])
                    continue
            parts[-1].append(k)
        if len(parts) < 2:
            continue
        cuts[i] = []
        tallest = max(heights[k] for k in range(len(words)) if letters[k])
        for part in parts:
            a, b = words[part[0]][0], words[part[-1]][1]
            own = [heights[k] for k in part if letters[k]]
            small = float(np.median(own)) if own else 0.0
            if small and tallest >= SIZE_JUMP * small:
                rows = _small_rows(gray, boxes, i, x0 + a, x0 + b, y0, y1, small)
                if rows:
                    cuts[i].extend(rows)
                    continue
            # The rows of its own letters: its pieces across its busiest row (a word of the line
            # above poking into the box, "IN" over "SHORT,", stays out).
            busiest = int(np.argmax(ink[:, a:b].sum(axis=1)))
            rows = [(stats[c, cv2.CC_STAT_TOP], stats[c, cv2.CC_STAT_TOP] + stats[c, cv2.CC_STAT_HEIGHT])
                    for c in range(1, count)
                    if a <= stats[c, cv2.CC_STAT_LEFT] + stats[c, cv2.CC_STAT_WIDTH] / 2 < b
                    and stats[c, cv2.CC_STAT_TOP] <= busiest < stats[c, cv2.CC_STAT_TOP] + stats[c, cv2.CC_STAT_HEIGHT]]
            r0 = min(r for r, _ in rows) if rows else 0
            r1 = max(r for _, r in rows) if rows else y1 - y0
            cuts[i].append((x0 + a, max(y0, y0 + int(r0) - GAP_PAD), x0 + b, min(y1, y0 + int(r1) + GAP_PAD)))
    return cuts


SIZE_PAD = 0.3     # margin round a line of the small speech, in its letter heights
SIZE_REACH = 2.0   # the small speech's other lines are looked for this many of its letter heights past the box


def _small_rows(gray, boxes, i, a, b, y0, y1, small):
    """Boxes of the lines of small letters in columns a..b of the page around box ``i``.

    The small speech of a box cut by size may run on above or below the box: "IN" over
    "SHORT," (Manga teste 2 p2) poked half into the box over "NEED TO", and keeping only the row
    of "SHORT," left "IN" on the page, read by nobody.  Letters about as tall as the small ones,
    within SIZE_REACH heights and in no other box, are lines of it.  Dots and commas ride with
    the line whose rows they touch.  [] when no row of such letters is found.
    """
    h = gray.shape[0]
    reach = int(round(SIZE_REACH * small))
    t0, t1 = max(0, y0 - reach), min(h, y1 + reach)
    ink = (gray[t0:t1, a:b] < INK_LEVEL).astype(np.uint8)
    if not ink.size:
        return []
    count, _, stats, _ = cv2.connectedComponentsWithStats(ink, connectivity=8)
    others = [box for j, box in enumerate(boxes) if j != i]
    letters, marks = [], []
    for c in range(1, count):
        x, y, w, hh = (int(v) for v in stats[c, :4])
        piece = (a + x, t0 + y, a + x + w, t0 + y + hh)
        cx, cy = (piece[0] + piece[2]) / 2, (piece[1] + piece[3]) / 2
        if any(ox0 <= cx <= ox1 and oy0 <= cy <= oy1 for ox0, oy0, ox1, oy1 in others):
            continue
        if y == 0 or y + hh >= t1 - t0:  # cut by the window: not a whole letter
            continue
        if abs(hh - small) <= SIZE_ALIKE * small * 2:
            letters.append(piece)
        elif hh < small:
            marks.append(piece)
    rows = []
    for piece in sorted(letters, key=lambda p: p[1]):
        if rows and piece[1] < rows[-1][3] - 0.3 * small:
            r = rows[-1]
            rows[-1] = (min(r[0], piece[0]), min(r[1], piece[1]), max(r[2], piece[2]), max(r[3], piece[3]))
        else:
            rows.append(piece)
    # Lines of the speech only: rows of two letters or more, in the box's rows or a line gap
    # from one that is.
    rows = [r for r in rows if sum(1 for p in letters if p[1] < r[3] and p[3] > r[1]) >= 2]
    kept = [r for r in rows if r[1] < y1 and r[3] > y0]
    grown = True
    while grown and kept:
        grown = False
        for r in rows:
            if r not in kept and any(max(r[1] - k[3], k[1] - r[3]) <= small for k in kept):
                kept.append(r)
                grown = True
    out = []
    for r in sorted(kept, key=lambda r: r[1]):
        x_0, y_0, x_1, y_1 = r
        for m in marks:
            if m[1] < y_1 + 0.3 * small and m[3] > y_0 and m[0] <= x_1 + small and m[2] >= x_0 - small:
                x_0, y_0, x_1, y_1 = min(x_0, m[0]), min(y_0, m[1]), max(x_1, m[2]), max(y_1, m[3])
        # A margin round the letters: boxed tight, a short word ("IN") was read as a symbol ("™").
        pad = max(GAP_PAD, int(round(SIZE_PAD * small)))
        out.append((max(0, x_0 - pad), max(0, y_0 - pad), min(gray.shape[1], x_1 + pad), min(h, y_1 + pad)))
    return out


def paragraph_of(blocks, boxes):
    """The paragraph label (of ``text_blocks``) holding most of the ink of ``boxes``, or None."""
    mask, labels = blocks
    if labels is None:
        return None
    total = {}
    for box in boxes:
        for label, count in _box_blocks(mask, labels, box).items():
            total[label] = total.get(label, 0) + count
    return max(total, key=total.get) if total else None


def block_groups(mask, boxes):
    """Line indexes grouped by paragraph; one group unless two paragraphs of two lines or more."""
    mask, labels = text_blocks(mask, boxes)
    if labels is None:
        return [list(range(len(boxes)))]
    groups = {}
    for i, box in enumerate(boxes):
        blocks = _box_blocks(mask, labels, box)
        key = max(blocks, key=blocks.get) if blocks else None
        groups.setdefault(key, []).append(i)
    if None in groups or len(groups) < 2 or min(len(g) for g in groups.values()) < 2:
        return [list(range(len(boxes)))]
    return list(groups.values())


def column_groups(boxes):
    """Line indexes split into columns that share no horizontal span, left to right; one group when not."""
    order = sorted(range(len(boxes)), key=lambda i: boxes[i][0])
    groups, right = [], None
    for i in order:
        if groups and boxes[i][0] < right:
            groups[-1].append(i)
            right = max(right, boxes[i][2])
        else:
            groups.append([i])
            right = boxes[i][2]
    return groups


DUPLICATE_OVERLAP = 0.6  # share of the smaller box inside the other one
DUPLICATE_SIZE = 0.5     # and the smaller box at least this share of the larger one


def duplicate_regions(boxes, texts):
    """Indices of regions that repeat another one over the same letters, worse read.

    Grand Blue 87 p45: the two lines of "GOT IT!" were also read as one box, OCR
    "8E"; both were translated and "Be" was written over "Entendi!".  Of two
    regions whose boxes mostly overlap, the one with fewer letters is dropped.
    """
    def letters(text):
        return len(re.findall(r"[^\W\d_]", text or ""))
    drop = set()
    for i, a in enumerate(boxes):
        for j in range(i + 1, len(boxes)):
            b = boxes[j]
            iw = min(a[2], b[2]) - max(a[0], b[0])
            ih = min(a[3], b[3]) - max(a[1], b[1])
            if iw <= 0 or ih <= 0:
                continue
            areas = ((a[2] - a[0]) * (a[3] - a[1]), (b[2] - b[0]) * (b[3] - b[1]))
            smaller, larger = min(areas), max(areas)
            # Two readings of the same letters cover about the same space; a small bubble
            # inside a big wrong box is another text (Grand Blue p55 lost "MUSCLE?" and "I SEE.").
            if smaller <= 0 or iw * ih < DUPLICATE_OVERLAP * smaller or smaller < DUPLICATE_SIZE * larger:
                continue
            # The worse reading has fewer letters for the space it covers: "8E" over both
            # lines of "GOT IT!", or "FULL YALL" stretched across two bubbles over "SORRY".
            def density(k):
                x0, y0, x1, y1 = boxes[k]
                return letters(texts[k]) / max(1, (x1 - x0) * (y1 - y0))
            drop.add(i if density(i) < density(j) else j)
    return drop


def paragraph_lines(boxes, height):
    """Orphan lines that stack into a paragraph of two or more lines.

    TBATE 240 p32: the whole "--THOUGH I / MAY OFFER SOME / SUGGESTIONS HERE /
    AND THERE." bubble was in the detector mask but had no line box, and no
    known line was near it.  One stray line far from text may be art; several
    lines of the same height stacked and centred on each other are lettering.
    """
    lines = sorted((b for b in boxes if 0.6 * height <= b[3] - b[1] <= 1.5 * height), key=lambda b: b[1])
    groups, kept = [], []
    for box in lines:
        for group in groups:
            last = group[-1]
            gap = box[1] - last[3]
            centre = abs((box[0] + box[2]) - (last[0] + last[2])) / 2
            if -0.3 * height <= gap <= 0.9 * height and centre <= 0.35 * max(box[2] - box[0], last[2] - last[0]):
                group.append(box)
                break
        else:
            groups.append([box])
    for group in groups:
        if len(group) >= 2:
            kept.extend(group)
    return kept


STAIR_FACTOR = 2.6  # an orphan this tall may be two touching lines
STAIR_SHARED = 0.8  # the two lines of a staircase overlap sideways less than this share


def stair_lines(pixels, x, y, height):
    """Two lines that touch, as in a staircase caption with a struck-out word.

    TBATE 236 p32: "THAT ENOUGH, GREY" (GREY struck out) touches "ARTHUR, AND"
    on the line below, shifted right; the mask joins them in one blob two
    lines tall.  Columns whose ink sits mostly in the top half go to the
    first line, the others to the second.  Returns [] unless each line gets a fair share of the blob.
    """
    rows = np.flatnonzero(pixels.any(axis=1))
    if not len(rows):
        return []
    # Work on the ink itself: a detector box may have a margin around it.
    y += int(rows[0])
    pixels = pixels[rows[0]:rows[-1] + 1]
    h, w = pixels.shape
    if h <= SPLIT_FACTOR * height:
        return []
    band = int(round(height))
    total = pixels.sum(axis=0)
    upper = (total > 0) & (pixels[:h // 2].sum(axis=0) >= 0.5 * total)
    lower = (total > 0) & ~upper
    boxes = []
    for cols, y0, y1 in ((np.flatnonzero(upper), 0, band), (np.flatnonzero(lower), h - band, h)):
        if len(cols) < height:
            return []
        rows = np.flatnonzero(pixels[y0:y1, cols[0]:cols[-1] + 1].any(axis=1))
        boxes.append((x + int(cols[0]), y + y0 + int(rows[0]), x + int(cols[-1]) + 1, y + y0 + int(rows[-1]) + 1))
    if boxes[0][2] - boxes[0][0] > 0.95 * w and boxes[1][2] - boxes[1][0] > 0.95 * w:
        return []  # one tall line or two stacked lines across the whole blob: not a staircase
    shared = min(boxes[0][2], boxes[1][2]) - max(boxes[0][0], boxes[1][0])
    if shared >= STAIR_SHARED * min(boxes[0][2] - boxes[0][0], boxes[1][2] - boxes[1][0]):
        return []  # one half inside the other: one line of big letters (Grand Blue 102 p31), not two offset lines
    return boxes


# White bubbles the detector did not see ------------------------------------------

SCAN_WHITE = 200          # bubble interior is brighter than this
SCAN_INK = 110            # letters are darker than this
SCAN_AREA = (0.0015, 0.08)  # bubble area, as a fraction of the page
SCAN_SOLIDITY = 0.85      # filled outline over its convex hull: round or square, not a jagged burst
SCAN_INK_SHARE = (0.01, 0.25)
SCAN_CENTRE = (0.25, 0.3)  # text block centre within this share of the bubble width / height


ROW_MARK_GAP = 0.5   # a comma or a period this many letter heights past a scanned row's end is its own
ROW_MARK_DROP = 0.6  # ...and reaching at most this many letter heights under the row (a comma's tail)


def _row_marks(row, comps, med):
    """A scanned row grown over the punctuation at its ends: commas, periods, dots.

    Webtoon p36: "NO," alone in a caption was read without its comma and the OCR, on the two
    letters alone, read "名" (0.16) and dropped the line; with the comma it reads "NO," (0.72).
    A mark stands from the middle of the row down to a comma's tail under it.
    """
    x0, y0, x1, y1 = row
    marks = [c for c in comps if c[3] < 0.5 * med]
    grown = True
    while grown:
        grown = False
        for cx0, cy0, w, h, _ in marks:
            cx1, cy1 = cx0 + w, cy0 + h
            if cx0 >= x0 and cx1 <= x1 and cy0 >= y0 and cy1 <= y1:
                continue
            if max(x0 - cx1, cx0 - x1) <= ROW_MARK_GAP * med \
                    and cy0 >= y0 + 0.3 * (y1 - y0) and cy1 <= y1 + ROW_MARK_DROP * med:
                x0, y0, x1, y1 = min(x0, cx0), min(y0, cy0), max(x1, cx1), max(y1, cy1)
                grown = True
    return x0, y0, x1, y1


def _text_rows(ink):
    """Line boxes when ``ink`` looks like rows of letters, else None.

    Letters are components of about one height, side by side in rows with no
    wide gap, rows stacked one under the other.  A face, hair or a hatched
    shadow fails one of those.
    """
    n, _, stats, _ = cv2.connectedComponentsWithStats(ink.astype(np.uint8), connectivity=8)
    comps = [tuple(int(v) for v in stats[k]) for k in range(1, n) if stats[k][4] >= 6]
    if len(comps) < 2:
        return None
    med = float(np.median([c[3] for c in comps]))
    letters = [c for c in comps if 0.5 * med <= c[3] <= 1.6 * med and 0.2 * med <= c[2] <= 2.5 * med]
    if sum(c[4] for c in letters) < 0.7 * sum(c[4] for c in comps):
        return None
    rows = []
    for c in sorted(letters, key=lambda c: c[1] + c[3] / 2):
        cy = c[1] + c[3] / 2
        for row in rows:
            if abs(row["cy"] - cy) <= 0.45 * med:
                row["c"].append(c)
                break
        else:
            rows.append({"cy": cy, "c": [c]})
    out, words = [], 0
    for row in rows:
        cs = sorted(row["c"], key=lambda c: c[0])
        gaps = [b[0] - (a[0] + a[2]) for a, b in zip(cs, cs[1:])]
        if gaps and max(gaps) > 1.5 * med:
            continue
        words += len(cs) >= 2
        out.append(((min(c[0] for c in cs), min(c[1] for c in cs),
                     max(c[0] + c[2] for c in cs), max(c[1] + c[3] for c in cs)), len(cs)))
    if not words:
        return None
    out.sort(key=lambda r: r[0][1])
    blocks = [[out[0]]]
    for row in out[1:]:
        if row[0][1] - blocks[-1][-1][0][3] > 1.2 * med:
            blocks.append([])
        blocks[-1].append(row)
    # A lone mark far from the text (one piece on its own row: a stutter letter half
    # outside the bubble, a stroke of the art) does not make the rest less of a speech.
    kept = [b for b in blocks if len(b) > 1 or b[0][1] >= 2]
    # With a mark left out, the rest has to hold a word of three letters or more.
    if len(kept) != 1 or (len(kept) < len(blocks) and max(n for _, n in kept[0]) < 3):
        return None
    blocks = kept
    out = [_row_marks(box, comps, med) for box, _ in blocks[0]]
    # Punctuation under the last row ("SORRY / ...") is a row of its own: lettering, not a drawn sound.
    x0, _, x1, y1 = out[-1]
    dots = [c for c in comps if c[3] < 0.5 * med and x0 <= c[0] and c[0] + c[2] <= x1 and 0 <= c[1] - y1 <= 1.2 * med]
    if len(dots) >= 2:
        out.append((min(c[0] for c in dots), min(c[1] for c in dots),
                    max(c[0] + c[2] for c in dots), max(c[1] + c[3] for c in dots)))
    return out


SCAN_SPLIT = 15           # disc (px) that cuts a bubble off a light background it leaks into
SCAN_SEEN = 0.5           # share of a box inside a cut-off bubble that means the detector saw it
SCAN_GRAZE = 0.02         # a box with less of itself inside a bubble that leaks out only grazes it
SCAN_ROW_MARGIN = 0.05    # a scanned row is read with this share of its height of paper around it (2 px at least)


def scanned_line(row, bubble):
    """The box the OCR reads for a row of a scanned bubble, inside the bubble.

    The row is cut flush with its ink.  Webtoon p36: read in one batch with the
    page's lines, the condensed "NO," of a caption flush with its ink came back
    as "№" (0.31) and stayed in English; with 2 px of paper around it, "NO," (0.6).
    A one-letter row ("I") is widened to stay a horizontal line.
    """
    x0, y0, x1, y1 = row
    m = max(2, round(SCAN_ROW_MARGIN * (y1 - y0)))
    x0, y0, x1, y1 = x0 - m, y0 - m, x1 + m, y1 + m
    if x1 - x0 < y1 - y0:
        pad = (y1 - y0 - (x1 - x0)) // 2 + 1
        x0, x1 = x0 - pad, x1 + pad
    return max(bubble[0], x0), max(bubble[1], y0), min(bubble[2], x1), min(bubble[3], y1)


def bubble_text_lines(image, boxes):
    """Text lines inside white bubbles that no detected box touches.

    Grand Blue pp. 19/27: small bubbles "MUSCLE?", "I SEE.", "HOW'S THAT?" were
    missing from the detector mask, so they stayed in English.  A closed white
    area of bubble size, not touching the page edge and not jagged, whose dark
    pixels form centred rows of letters, is taken as an undetected bubble.
    Returns a list of (bubble box, line boxes, letter pixel mask of the page size).
    """
    gray = cv2.cvtColor(np.asarray(image), cv2.COLOR_RGB2GRAY)
    h, w = gray.shape
    raw = (gray > SCAN_WHITE).astype(np.uint8)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
    opened = cv2.morphologyEx(raw, cv2.MORPH_OPEN, kernel)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(opened, connectivity=4)
    found = []
    for i in range(1, n):
        bubble, reason = _scan_bubble(gray, raw, labels, i, stats[i], kernel, boxes, None)
        if bubble:
            found.append(bubble)
        elif reason == "open":
            pieces = _split_bubble(gray, raw, labels, i, stats[i], boxes)
            if not pieces:
                # The white leaks out to the page and only grazes the boxes of the bubble next
                # door (Grand Blue 102 p20, "SORRY..."): those boxes do not mean this one was seen.
                bubble, _ = _scan_bubble(gray, raw, labels, i, stats[i], kernel, boxes, SCAN_GRAZE)
                pieces = [bubble] if bubble else []
            found.extend(pieces)
    return found


def _split_bubble(gray, raw, labels, label, stats, boxes):
    """Bubbles cut off a white area that was rejected as jagged or as touching a box.

    A sound effect lettered across the outline left gaps, the bubble white ran into
    the light sky of the panel and the whole area touched the sound effect box.  A bigger opening cuts the bubble off at the gaps; each piece goes
    through the same checks, and only a box mostly inside a piece counts as seen.
    """
    x, y, bw, bh = (int(v) for v in stats[:4])
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (SCAN_SPLIT, SCAN_SPLIT))
    pieces = cv2.morphologyEx((labels[y:y + bh, x:x + bw] == label).astype(np.uint8), cv2.MORPH_OPEN, kernel)
    n, cut, cut_stats, _ = cv2.connectedComponentsWithStats(pieces, connectivity=4)
    if n <= 2:  # nothing was cut off: the area really is jagged or seen
        return []
    page = np.zeros_like(labels)
    page[y:y + bh, x:x + bw] = cut
    found = []
    for i in range(1, n):
        piece = cut_stats[i].copy()
        piece[0] += x
        piece[1] += y
        bubble, _ = _scan_bubble(gray, raw, page, i, piece, kernel, boxes, SCAN_SEEN)
        if bubble:
            found.append(bubble)
    return found


def _scan_bubble(gray, raw, labels, i, stats, kernel, boxes, seen):
    """(bubble, None) when component ``i`` is an undetected bubble with text, else (None, reason).

    ``seen`` None: any box touching the area means the detector saw it.  A share:
    only a box with at least that much of itself inside the area does.  Reason
    "open" marks an area that may be a bubble joined to a light background.
    """
    h, w = gray.shape
    x, y, bw, bh, area = (int(v) for v in stats)
    if not SCAN_AREA[0] * h * w <= area <= SCAN_AREA[1] * h * w:
        return None, "area"
    if x == 0 or y == 0 or x + bw >= w or y + bh >= h:
        return None, "edge"
    # Back to the full white area the opening trimmed (thin strips between letters).
    g = 6
    x0, y0, x1, y1 = max(0, x - g), max(0, y - g), min(w, x + bw + g), min(h, y + bh + g)
    touching = [b for b in boxes if min(x1, b[2]) > max(x0, b[0]) and min(y1, b[3]) > max(y0, b[1])]
    if touching and seen is None:
        return None, "open"
    comp = cv2.dilate((labels[y0:y1, x0:x1] == i).astype(np.uint8), kernel) & raw[y0:y1, x0:x1]
    contours, _ = cv2.findContours(comp, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    outline = max(contours, key=cv2.contourArea)
    filled = cv2.drawContours(np.zeros_like(comp), [outline], -1, 1, -1)
    for b in touching:
        bx0, by0, bx1, by1 = max(b[0], x0) - x0, max(b[1], y0) - y0, min(b[2], x1) - x0, min(b[3], y1) - y0
        if filled[by0:by1, bx0:bx1].sum() >= seen * max(1, (b[2] - b[0]) * (b[3] - b[1])):
            return None, "seen"
    if filled.sum() < SCAN_SOLIDITY * cv2.contourArea(cv2.convexHull(outline)):
        return None, "open"
    inner = cv2.erode(filled, np.ones((7, 7), np.uint8)) > 0
    ink = inner & (comp == 0) & (gray[y0:y1, x0:x1] < SCAN_INK)
    if not SCAN_INK_SHARE[0] <= ink.sum() / max(1, filled.sum()) <= SCAN_INK_SHARE[1]:
        return None, "ink"
    rows = _text_rows(ink)
    if not rows:
        return None, "rows"
    cw, ch = x1 - x0, y1 - y0
    tx = (min(r[0] for r in rows) + max(r[2] for r in rows)) / 2
    ty = (rows[0][1] + rows[-1][3]) / 2
    if abs(tx - cw / 2) > SCAN_CENTRE[0] * cw or abs(ty - ch / 2) > SCAN_CENTRE[1] * ch:
        return None, "centre"
    letters = np.zeros((h, w), bool)
    for a, b, c, d in rows:  # only the ink of the rows: never a stroke of the art beside them
        letters[y0 + max(0, b - 2):y0 + d + 2, x0 + max(0, a - 2):x0 + c + 2] = ink[max(0, b - 2):d + 2, max(0, a - 2):c + 2]
    rows = [(x0 + a, y0 + b, x0 + c, y0 + d) for a, b, c, d in rows]
    rows, y1 = _rows_below(gray, rows, letters, (x0, x1), y1)
    return ((x0, y0, x1, y1), rows, letters), None


def _rows_below(gray, rows, letters, span, bottom):
    """Rows of letters right under the last one, cut off from the bubble by the white-area opening.

    Grand Blue p23: the letters of "HOLE..." closed the white strip under "ASS-", so the
    bubble found by the scan ended at that row and only "ASS" was read.
    """
    h = gray.shape[0]
    med = float(np.median([r[3] - r[1] for r in rows]))
    x0, x1 = span[0] + 4, span[1] - 4
    while x1 - x0 > med:
        top = rows[-1][3]
        band_bottom = min(h, int(top + 2.4 * med))
        if band_bottom - top < med:
            break
        ink = gray[top:band_bottom, x0:x1] < SCAN_INK
        n, labels, stats, _ = cv2.connectedComponentsWithStats(ink.astype(np.uint8), connectivity=8)
        for k in range(1, n):  # the bubble outline and the art outside it touch the band's sides
            if stats[k][0] == 0 or stats[k][0] + stats[k][2] >= x1 - x0:
                ink[labels == k] = False
        found = _text_rows(ink)
        if not found:
            break
        a, b, c, d = found[0]
        if b > 1.2 * med or not 0.6 * med <= d - b <= 1.5 * med:
            break
        row = (x0 + a, top + b, x0 + c, top + d)
        rows.append(row)
        letters[row[1]:row[3], row[0]:row[2]] |= ink[b:d, a:c]
        bottom = max(bottom, row[3] + 6)
    return rows, bottom


# Sideways text ---------------------------------------------------------------
# A label down the margin or along a sign, written turned a quarter: the OCR reads a vertical box
# turned one way only (the engine's), so text that runs up the page came out as noise, and capitals
# stacked one per row were read lying down (Manga teste 2 p3, p8: margins; p2 "MAYBE").  Each tall
# box is read three ways (sideways_readings) and keeps the surest; the translation is lettered
# turned the same way (engine_compat.bubble_layout).

SIDEWAYS_TALL = 3.0   # a vertical box this many times taller than wide may be a turned line (a narrow
                      # bubble of short lines, Manga teste 2 p4 "AH / I SEE, / WELL", is about 2)
SIDEWAYS_JOIN = 0.5   # tall boxes closer than this many column widths side by side are one block
STACK_GAP = 1.6       # in a column of stacked letters, a gap this many times the usual one is a space
INSIDE_COLUMN = 0.6   # an added line this share (of its area) inside a tall vertical line is one of its letters
TURNED_ROW = 0.4      # a run of rows this share of the tallest in a turned block is a line of it
PIECE_LONG = 14       # a line longer than this many line heights is read in pieces (word_pieces)
STACK_TOUCH = 1.6     # a piece of a stacked column this many letters tall is letters that touch
STACK_PAD = 0.25      # room around and between the letters laid in a row, in letter heights
STACK_REACH = 1.5     # letter heights: a stacked column grows over a letter of its own size this far past its end...
STACK_ALIKE = 0.6     # ...as tall as its usual letter within this share either way, and no wider than the column
TURNED_LETTER = 1.3   # a piece of ink at most this many column widths across may be turned letters...
TURNED_RUN = 3.0      # ...and at most this many along the line (letters that touch, Manga teste 2 p4 "OOL")...
TURNED_GAP = 1.0      # ...and one this many column widths or less past a block's end is its next letter
TURNED_SPECK = 0.3    # pieces smaller than this many column widths do not carry the block on
TURNED_WALL = 0.5     # a row where bigger pieces (a frame, the drawing) cover this share of the columns stops it
TURNED_BAND = 1.5     # the end of a block goes on only over paper: this many column widths past it...
TURNED_PAPER = 0.75   # ...this share of the page there (the letters left out) lighter than PAPER_LIGHT
TURNED_RULE = 0.8     # a darker-than-paper run across this share of a block's columns is a frame (ruled_rows)


def turn_page(image, way):
    """The page turned so a line that runs up ('cw') or down ('ccw') it reads left to right."""
    return cv2.rotate(np.ascontiguousarray(image), cv2.ROTATE_90_CLOCKWISE if way == "cw" else cv2.ROTATE_90_COUNTERCLOCKWISE)


def turn_points(points, way, shape):
    """Points (x, y) of a page of ``shape`` (h, w, ...) where they land on turn_page(page, way)."""
    h, w = shape[:2]
    pts = np.asarray(points, np.float64).reshape(-1, 2)
    if way == "cw":
        return np.stack([h - 1 - pts[:, 1], pts[:, 0]], axis=1)
    return np.stack([pts[:, 1], w - 1 - pts[:, 0]], axis=1)


def unturn_points(points, way, shape):
    """Points on turn_page(page, way) back on the page of ``shape`` (the page's own h, w)."""
    h, w = shape[:2]
    pts = np.asarray(points, np.float64).reshape(-1, 2)
    if way == "cw":
        return np.stack([pts[:, 1], h - 1 - pts[:, 0]], axis=1)
    return np.stack([w - 1 - pts[:, 1], pts[:, 0]], axis=1)


def turn_box(box, way, shape):
    """A box (x0, y0, x1, y1) of the page as a box of turn_page(page, way)."""
    x0, y0, x1, y1 = box
    pts = turn_points([[x0, y0], [x1, y1]], way, shape)
    return (int(round(pts[:, 0].min())), int(round(pts[:, 1].min())),
            int(round(pts[:, 0].max())), int(round(pts[:, 1].max())))


def unturn_box(box, way, shape):
    """A box of turn_page(page, way) as a box of the page."""
    x0, y0, x1, y1 = box
    pts = unturn_points([[x0, y0], [x1, y1]], way, shape)
    return (int(round(pts[:, 0].min())), int(round(pts[:, 1].min())),
            int(round(pts[:, 0].max())), int(round(pts[:, 1].max())))


def _overlap_share(box, other):
    """Share of ``box``'s area that lies inside ``other``."""
    x0, y0, x1, y1 = box
    ox0, oy0, ox1, oy1 = other
    w, h = min(x1, ox1) - max(x0, ox0), min(y1, oy1) - max(y0, oy0)
    return 0.0 if w <= 0 or h <= 0 else w * h / float(max(1, (x1 - x0) * (y1 - y0)))


def tall_box(box):
    """True for a box much taller than wide: a column that may hold a turned line."""
    x0, y0, x1, y1 = box
    return y1 - y0 >= SIDEWAYS_TALL * max(1, x1 - x0)


def word_pieces(gray, box, longest=PIECE_LONG):
    """A long line (x0, y0, x1, y1) of the page cut at the spaces between words into pieces no
    longer than ``longest`` line heights: the OCR reads only the start of a very long line (Manga
    teste 2 p3, a margin label 44 heights long read as "NAES,").  A piece without a space to cut
    at stays whole."""
    x0, y0, x1, y1 = (int(v) for v in box)
    height = max(1, y1 - y0)
    if x1 - x0 <= longest * height:
        return [(x0, y0, x1, y1)]
    crop = np.asarray(gray)[max(0, y0):y1, max(0, x0):x1]
    ink = (crop < 128).any(axis=0)
    # Spaces: runs of blank columns at least a third of the line height wide.
    spaces, start = [], None
    for k in range(len(ink) + 1):
        on = k < len(ink) and not ink[k]
        if on and start is None:
            start = k
        elif not on and start is not None:
            if k - start >= max(2, height // 3):
                spaces.append((start + k) // 2)
            start = None
    pieces, left = [], 0
    while (x1 - x0) - left > longest * height:
        cuts = [c for c in spaces if left < c <= left + longest * height]
        if not cuts:
            break
        pieces.append((x0 + left, y0, x0 + cuts[-1], y1))
        left = cuts[-1]
    pieces.append((x0 + left, y0, x1, y1))
    return pieces


def sideways_blocks(boxes):
    """[(box, [indices])]: tall vertical boxes side by side (overlapping rows, columns closer than
    SIDEWAYS_JOIN widths) grouped into one block each, in the order of ``boxes``."""
    groups = [[k] for k in range(len(boxes))]

    def near(a, b):
        width = min(a[2] - a[0], b[2] - b[0])
        return (min(a[3], b[3]) > max(a[1], b[1])
                and max(a[0], b[0]) - min(a[2], b[2]) <= SIDEWAYS_JOIN * width)
    merged = True
    while merged:
        merged = False
        for i in range(len(groups)):
            for j in range(i + 1, len(groups)):
                if any(near(boxes[a], boxes[b]) for a in groups[i] for b in groups[j]):
                    groups[i] = sorted(groups[i] + groups[j])
                    del groups[j]
                    merged = True
                    break
            if merged:
                break
    return [((min(boxes[k][0] for k in group), min(boxes[k][1] for k in group),
              max(boxes[k][2] for k in group), max(boxes[k][3] for k in group)), group) for group in sorted(groups)]


def reach_letters(gray, box, width):
    """``box`` (x0, y0, x1, y1), a block of turned lines down the page, grown along its length over
    the letters past its ends: the detector boxes of a margin note stopped a word short of the end
    of its longest line, and that word stayed in English over the translation (Manga teste 2 p4).
    ``width`` is the width of one of its columns.  Only letter-sized pieces whose middle lies in
    the block's columns count, each at most TURNED_GAP widths past the last; a frame or a drawing
    stops the growth."""
    x0, y0, x1, y1 = (int(v) for v in box)
    g = np.asarray(gray)
    width = max(1.0, float(width))
    left, right = max(0, x0 - int(width)), min(g.shape[1], x1 + int(width))
    strip = (g[:, left:right] < 128).astype(np.uint8)
    if not strip.size:
        return (x0, y0, x1, y1)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(strip, connectivity=8)
    pieces, big = [], np.zeros(count, bool)
    for label in range(1, count):
        x, y, w, h = (int(v) for v in stats[label, :4])
        if w > TURNED_LETTER * width or h > TURNED_RUN * width:
            big[label] = True
            continue
        if max(w, h) < TURNED_SPECK * width or not x0 <= left + x + w / 2.0 <= x1:
            continue
        pieces.append((y, y + h))
    # Walls: rows where a piece too big for a letter (a frame, the drawing) crosses the columns, or
    # a rule lighter than ink runs across them (the thin grey frame of a portrait, Manga teste 2 p6).
    inside = big[labels[:, x0 - left:x1 - left]]
    wall = inside.mean(axis=1) >= TURNED_WALL if inside.size else np.zeros(len(strip), bool)
    wall = wall | ruled_rows(g, x0, x1)

    def walled(a, b):
        return bool(wall[max(0, a):max(0, b)].any())

    def paper(a, b):
        band = g[max(0, a):max(0, b), x0:x1]
        ground = band[band >= 128]  # the letters themselves left out
        return ground.size > 0 and float((ground > PAPER_LIGHT).mean()) >= TURNED_PAPER
    # Only an end that cuts through a letter, with paper past it, goes on: a box that stops short
    # of a sign or of the drawing beside it, or a column written over the drawing, stays as it is.
    band = int(round(TURNED_BAND * width))
    grow_top = paper(y0 - band, y0) and any(a < y0 < b for a, b in pieces)
    grow_bottom = paper(y1, y1 + band) and any(a < y1 < b for a, b in pieces)
    gap = TURNED_GAP * width
    grown = True
    while grown:
        grown = False
        for a, b in pieces:
            if grow_top and a < y0 and b >= y0 - gap and not walled(a, y0):
                y0, grown = a, True
            if grow_bottom and b > y1 and a <= y1 + gap and not walled(y1, b):
                y1, grown = b, True
    return (x0, y0, x1, y1)


def ruled_rows(gray, x0, x1):
    """Rows of ``gray`` (a bool per row) crossed between columns ``x0`` and ``x1`` by one unbroken run
    of pixels darker than paper at least TURNED_RULE of that width long: a frame or a rule, even a
    light grey one.  Letters side by side leave the paper between them."""
    band = np.asarray(gray)[:, max(0, int(x0)):max(0, int(x1))] <= PAPER_LIGHT
    if not band.size:
        return np.zeros(np.asarray(gray).shape[0], bool)
    longest = np.zeros(band.shape[0], int)
    run = np.zeros(band.shape[0], int)
    for k in range(band.shape[1]):
        run = np.where(band[:, k], run + 1, 0)
        longest = np.maximum(longest, run)
    return longest >= TURNED_RULE * band.shape[1]


def turned_rows(gray, box):
    """Lines of text (x0, y0, x1, y1) in ``box`` of a turned page, top to bottom: its runs of rows
    with ink, each as wide as its letters.  The box itself when there is no clear run."""
    x0, y0, x1, y1 = (int(v) for v in box)
    crop = np.asarray(gray)[max(0, y0):y1, max(0, x0):x1] < 128
    if not crop.size:
        return [box]
    runs = _runs(crop.any(axis=1), gap=1)
    if not runs:
        return [box]
    tallest = max(b - a for a, b in runs)
    rows = []
    for a, b in runs:
        if b - a < TURNED_ROW * tallest:
            continue
        cols = np.flatnonzero(crop[a:b].any(axis=0))
        rows.append((x0 + int(cols[0]), y0 + a - 1, x0 + int(cols[-1]) + 1, y0 + b + 1))
    return rows or [box]


def without_columns(ink, vertical):
    """``ink`` (bool) without its pieces lying inside tall vertical boxes (their letters)."""
    tall = [box for box in vertical if tall_box(box)]
    if not tall:
        return ink
    ink = np.asarray(ink, bool)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(ink.astype(np.uint8), connectivity=8)
    out = ink.copy()
    for label in range(1, count):
        x, y, w, h = (int(v) for v in stats[label, :4])
        if any(_overlap_share((x, y, x + w, y + h), column) >= INSIDE_COLUMN for column in tall):
            out[labels == label] = False
    return out


def letters_of_columns(repaired, vertical):
    """``repaired`` (box, source) without the added lines (source None) that lie inside a tall
    vertical line: they are its letters, cut one by one (Manga teste 2 p3, p8)."""
    tall = [box for box in vertical if tall_box(box)]
    return [(box, source) for box, source in repaired
            if source is not None or not any(_overlap_share(box, column) >= INSIDE_COLUMN for column in tall)]


ARC_LETTERS = 4    # a dropped line of this many letters or more may be written along a curve...
ARC_ALIKE = 0.5    # ...letters as tall as their median within this share either way (smaller pieces join one)...
ARC_STEP = 2.5     # ...each at most this many letter heights from the next...
ARC_TILT = 15.0    # ...and somewhere tilted at least this many degrees (a level line is the OCR's own)
ARC_PAD = 0.25     # room around and between the letters laid in a row, in letter heights


def arc_letters(gray, text_mask, quad):
    """The letters of a line written along a curve ("CHAPTER 2!!" bent around a figure, Manga teste
    2 p3), or None.  The OCR reads a box level and dropped it; the detector's mask holds each letter
    apart.  Returns {"row": the letters turned upright and laid side by side on white (a line the
    OCR reads), "centres": [(x, y)], "angles": [degrees], "height": letter height}, in reading order
    (left to right along the curve).  Each letter is turned by the direction from the letter before
    it to the one after it."""
    g = np.asarray(gray)
    q = np.asarray(quad, np.float32).reshape(4, 2)
    if text_mask is None:
        return None
    area = _line_mask(g.shape, [q]) > 0
    ink = area & (np.asarray(text_mask) > INK)
    count, labels, stats, cents = cv2.connectedComponentsWithStats(ink.astype(np.uint8), connectivity=8)
    if count - 1 < ARC_LETTERS:
        return None
    size = np.maximum(stats[1:, cv2.CC_STAT_WIDTH], stats[1:, cv2.CC_STAT_HEIGHT]).astype(float)
    usual = float(np.median(size[size >= 0.3 * size.max()]))
    big = [k + 1 for k in range(count - 1) if ARC_ALIKE * usual <= size[k] <= usual / ARC_ALIKE]
    if len(big) < ARC_LETTERS:
        return None
    # A small piece (the dot of a "!") belongs to the letter nearest to it.
    owner = {k: k for k in big}
    for k in range(1, count):
        if k in owner or size[k - 1] > usual / ARC_ALIKE:
            continue
        near = min(big, key=lambda b: float(np.hypot(*(cents[k] - cents[b]))))
        if np.hypot(*(cents[k] - cents[near])) <= usual:
            owner[k] = near
    letters = {b: [k for k, o in owner.items() if o == b] for b in big}
    centre = {b: np.mean([cents[k] for k in parts], axis=0) for b, parts in letters.items()}
    pts = np.array([centre[b] for b in big])
    # Reading order: along the main direction of the letters, left to right (top to bottom when
    # they run down the page).
    _, _, axis = np.linalg.svd(pts - pts.mean(axis=0))
    way = axis[0]
    if way[0] < 0 or (abs(way[0]) < 1e-6 and way[1] < 0):
        way = -way
    order = [big[i] for i in np.argsort((pts - pts.mean(axis=0)) @ way)]
    path = np.array([centre[b] for b in order])
    steps = np.hypot(*np.diff(path, axis=0).T)
    if steps.max() > ARC_STEP * usual:
        return None
    angles = []
    for i in range(len(path)):
        a, b = path[max(0, i - 1)], path[min(len(path) - 1, i + 1)]
        angles.append(float(np.degrees(np.arctan2(b[1] - a[1], b[0] - a[0]))))
    if max(abs(a) for a in angles) < ARC_TILT:
        return None
    pad = max(2, int(round(ARC_PAD * usual)))
    gap = float(np.median(steps))
    cells = []
    for i, b in enumerate(order):
        mask = np.isin(labels, letters[b])
        mask = cv2.dilate(mask.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
        ys, xs = np.nonzero(mask)
        y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
        m = int(usual)
        y0, y1, x0, x1 = max(0, y0 - m), min(g.shape[0], y1 + m), max(0, x0 - m), min(g.shape[1], x1 + m)
        crop = np.where(mask[y0:y1, x0:x1], g[y0:y1, x0:x1], 255).astype(np.uint8)
        cx, cy = centre[b][0] - x0, centre[b][1] - y0
        turn = cv2.getRotationMatrix2D((float(cx), float(cy)), angles[i], 1.0)
        level = cv2.warpAffine(crop, turn, (crop.shape[1], crop.shape[0]), flags=cv2.INTER_LINEAR,
                               borderMode=cv2.BORDER_CONSTANT, borderValue=255)
        dark = np.nonzero(level < 128)
        if not len(dark[0]):
            continue
        piece = level[dark[0].min():dark[0].max() + 1, dark[1].min():dark[1].max() + 1]
        if i and steps[i - 1] > STACK_GAP * gap:
            cells.append(np.full((int(usual), 3 * pad), 255, np.uint8))  # a space
        cells.append(piece)
    if len(cells) < ARC_LETTERS:
        return None
    tall = max(c.shape[0] for c in cells)
    row = np.hstack([np.pad(c, ((( tall - c.shape[0]) // 2, tall - c.shape[0] - (tall - c.shape[0]) // 2), (0, pad)),
                            constant_values=255) for c in cells])
    row = cv2.copyMakeBorder(row, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=255)
    return {"row": row, "centres": [tuple(float(v) for v in p) for p in path], "angles": angles, "height": usual}


STACK_PIECE_WIDE = 1.4  # a letter of a stacked column is at most this many times as wide as the box (an "M")
STACK_SEED = 4          # a box the detector gave one letter of a column, with this many letters in it once grown...
STACK_SEED_WIDE = 1.3   # ...is at most this many times as wide as tall (one letter, not a line of a speech)


def _column_pieces(g, box, loose=False):
    """Pieces of ink (x, y, w, h, label, labels, left) in the column of ``box`` that do not run out of it."""
    x0, y0, x1, y1 = (int(v) for v in box)
    width = max(1, x1 - x0)
    left, right = max(0, x0 - width // 2), min(g.shape[1], x1 + width // 2)
    strip = (g[:, left:right] < 128).astype(np.uint8)
    if not strip.size:
        return [], None, left
    count, labels, stats, _ = cv2.connectedComponentsWithStats(strip, connectivity=8)
    pieces = []
    for label in range(1, count):
        x, y, w, h = (int(v) for v in stats[label, :4])
        reach = width / 2.0 if loose else 0.0  # loose: a "?" beside its "!", its middle past the column
        if x == 0 or x + w >= strip.shape[1] or w > STACK_PIECE_WIDE * width or not x0 - reach <= left + x + w / 2.0 <= x1 + reach:
            continue  # it runs out of the column: no letter of it
        pieces.append((left + x, y, w, h, label))
    return pieces, labels, left


def stacked_reach(gray, box):
    """``box`` (x0, y0, x1, y1), a column of letters stacked one per row, grown up and down over the
    letters of its own size that follow in the column: the detector box of a word stacked on the
    drawing began under its first word ("A" over "MAN'S", Manga teste 2 p11), or held one letter of
    a shout scrawled down a bubble (p5).  ``gray`` is a page where only letters are dark around the
    column (halo_reading, or plain paper): there a piece of letter size in the column is a letter.
    Each added letter at most STACK_REACH letters past the last; a letter half in the box counts."""
    x0, y0, x1, y1 = (int(v) for v in box)
    g = np.asarray(gray)
    pieces, _, _ = _column_pieces(g, box)
    spans = [(y, y + h) for _, y, _, h, _ in pieces]
    inside = [b - a for a, b in spans if a < y1 and b > y0]
    if not inside:
        return (x0, y0, x1, y1)
    tallest = max(inside)
    usual = float(np.median([h for h in inside if h >= 0.3 * tallest]))
    alike = [(a, b) for a, b in spans if STACK_ALIKE * usual <= b - a <= usual / STACK_ALIKE]
    gap = STACK_REACH * usual
    grown = True
    while grown:
        grown = False
        for a, b in alike:
            if a < y0 and y0 - gap <= b <= y1:
                y0, grown = a, True
            if b > y1 and y0 <= a <= y1 + gap:
                y1, grown = b, True
    return (x0, y0, x1, y1)


def stacked_letters(gray, box):
    """(count, mask) of the letters of a stacked column ``box``: pieces of letter size inside it.
    The mask holds them for the cleaning when the detector marked only one (p5)."""
    g = np.asarray(gray)
    x0, y0, x1, y1 = (int(v) for v in box)
    pieces, labels, left = _column_pieces(g, box, loose=True)
    inside = [p for p in pieces if p[1] >= y0 - 1 and p[1] + p[3] <= y1 + 1]
    mask = np.zeros(g.shape[:2], bool)
    if not inside:
        return 0, mask
    usual = float(np.median([p[3] for p in inside if p[3] >= 0.3 * max(q[3] for q in inside)]))
    # A dot of a "!" just past the box goes too; a frame or bubble outline running down beside it is no letter.
    inside = [p for p in pieces if p[1] >= y0 - usual / 2 and p[1] + p[3] <= y1 + usual / 2 and p[3] <= usual / STACK_ALIKE]
    inside = [p for p in inside if p[1] + p[3] > y0 and p[1] < y1 or p[3] < STACK_ALIKE * usual]
    letters = [p for p in inside if p[3] >= STACK_ALIKE * usual]

    def under_a_letter(x, y, w, h):  # the dot of a "!" or "?": over or under a letter, not a speck beside one
        return any(lx <= x + w / 2.0 <= lx + lw and ly - usual <= y <= ly + lh + usual for lx, ly, lw, lh, _ in letters)
    for x, y, w, h, label in inside:
        if h >= STACK_ALIKE * usual or under_a_letter(x, y, w, h):
            mask[y:y + h, x:x + w] |= labels[y:y + h, x - left:x - left + w] == label
    return len(letters), mask


def letters_box(mask, box):
    """``box`` widened to the letters in ``mask`` (a "?" beside its "!" runs past the column)."""
    ys, xs = np.nonzero(mask)
    if not len(xs):
        return tuple(int(v) for v in box)
    return (min(int(box[0]), int(xs.min())), min(int(box[1]), int(ys.min())), max(int(box[2]), int(xs.max()) + 1),
            max(int(box[3]), int(ys.max()) + 1))


def stacked_row(gray, box):
    """The letters of a column stacked one per row, laid side by side on white: a line the OCR reads.

    None when the column has fewer than two pieces of ink one under the other.  A gap between
    pieces much wider than the usual one becomes a space.
    """
    x0, y0, x1, y1 = (int(v) for v in box)
    crop = np.asarray(gray)[max(0, y0):y1, max(0, x0):x1]
    if crop.size == 0:
        return None
    ink = crop < 128
    rows = _runs(ink.any(axis=1), gap=0)
    rows = [(a, b) for a, b in rows if b - a >= 2]
    if len(rows) < 2:
        return None
    # Two letters that touch (the tail of a Y on a B) are one piece twice as tall: cut at the
    # row with the least ink near its middle.
    usual_letter = float(np.median([b - a for a, b in rows if b - a >= 0.3 * max(b - a for a, b in rows)]))
    split = []
    for a, b in rows:
        while b - a >= STACK_TOUCH * usual_letter:
            count = round((b - a) / usual_letter)
            lo, hi = a + int(0.6 * (b - a) / count), a + int(1.4 * (b - a) / count)
            cut = lo + int(np.argmin(ink[lo:hi].sum(axis=1)))
            split.append((a, cut))
            a = cut + 1
        split.append((a, b))
    rows = [(a, b) for a, b in split if b - a >= 2 and ink[a:b].any()]
    tall = max(b - a for a, b in rows)
    gaps = [rows[k + 1][0] - rows[k][1] for k in range(len(rows) - 1)]
    usual = float(np.median(gaps)) if gaps else 0.0
    pad = max(2, int(round(STACK_PAD * tall)))
    pieces = []
    for k, (a, b) in enumerate(rows):
        cols = np.flatnonzero(ink[a:b].any(axis=0))
        piece = crop[a:b, cols.min():cols.max() + 1]
        if k and gaps[k - 1] > STACK_GAP * max(usual, 1.0) + 1:
            pieces.append(np.full((tall, 3 * pad), 255, np.uint8))  # a space
        cell = np.full((tall, piece.shape[1] + pad), 255, np.uint8)
        top = (tall - piece.shape[0]) // 2
        cell[top:top + piece.shape[0], pad // 2:pad // 2 + piece.shape[1]] = piece
        pieces.append(cell)
    row = np.hstack(pieces)
    return cv2.copyMakeBorder(row, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=255)


STUTTER_LETTERS = 4   # a first line of at most this many letters that the next line begins with ("WHA" / "WHAT")...
STUTTER_AXIS = 0.6    # ...its middle at least this many line heights off the axis of the other lines: its own lobe


def stutter_split(boxes, texts):
    """[[indices], [indices]] when the first line of a speech is a stutter set apart in a lobe of its
    own ("WHA-" up in the small lobe, "WHAT / IS / IT?" in the big one, Manga teste 2 p8), else None.
    Read as one speech, the stutter was lost and the two lobes got one translation between them.  The
    other lines have to share an axis (centred lines), and the stutter's middle is off it."""
    if len(boxes) < 3 or len(texts) != len(boxes):
        return None
    order = sorted(range(len(boxes)), key=lambda i: boxes[i][1])
    first, rest = order[0], order[1:]
    head = re.sub(r"[^A-Z]", "", str(texts[first]).upper())
    nxt = re.sub(r"[^A-Z]", "", str(texts[rest[0]]).upper())
    if not head or len(head) > STUTTER_LETTERS or len(nxt) <= len(head) or not nxt.startswith(head):
        return None
    height = float(np.median([b[3] - b[1] for b in boxes]))
    middles = [(boxes[i][0] + boxes[i][2]) / 2.0 for i in rest]
    axis = float(np.median(middles))
    if max(abs(m - axis) for m in middles) > STUTTER_AXIS * height:
        return None  # the other lines are not centred on one axis: no lobe to tell apart
    if abs((boxes[first][0] + boxes[first][2]) / 2.0 - axis) < STUTTER_AXIS * height:
        return None
    return [[first], rest]


HEAVY_STROKE = 0.17   # letters whose strokes are this share of the line height or thicker are bold (a shout, a caption)


def heavy_letters(image, quads):
    """True when the dark letters in the line boxes are bold: their stroke (twice the usual
    deepest distance into the ink) is at least HEAVY_STROKE of the line height.  Bold capitals
    with a halo over the drawing were lettered thin and small (Manga teste 2 p11, "WAS HOT,
    RUGGED AND BIG"), the weight of the original lost."""
    quads = [np.asarray(q, np.float32).reshape(4, 2) for q in quads]
    if not quads:
        return False
    gray = cv2.cvtColor(np.ascontiguousarray(np.asarray(image)[:, :, :3]), cv2.COLOR_RGB2GRAY)
    ink = ((gray < 128) & (_line_mask(gray.shape + (3,), quads) > 0)).astype(np.uint8)
    if ink.sum() < 20:
        return False
    dist = cv2.distanceTransform(ink, cv2.DIST_L2, 3)
    ridge = (dist >= cv2.dilate(dist, np.ones((3, 3), np.uint8))) & (dist > 0)
    if not ridge.any():
        return False
    stroke = 2.0 * float(np.median(dist[ridge]))
    return stroke >= HEAVY_STROKE * _quads_height(quads)


STACK_ALONE = 0.75   # share of a stacked column's letters with no letter of their size beside them in their row


def letters_alone(gray, box):
    """Share of the letters of a column ``box`` that stand alone in their row: no piece of ink of
    their height within a letter of them to the left or right.  A word stacked letter under letter
    has them alone; a column cut down a paragraph has the rest of each line beside them (Manga
    teste 2 p5: a box over a few letters of a speech grew down its lines)."""
    g = np.asarray(gray)
    x0, y0, x1, y1 = (int(v) for v in box)
    pieces, _, _ = _column_pieces(g, box, loose=True)
    inside = [p for p in pieces if p[1] + p[3] > y0 and p[1] < y1]
    if not inside:
        return 0.0
    usual = float(np.median([p[3] for p in inside if p[3] >= 0.3 * max(q[3] for q in inside)]))
    letters = [p for p in inside if STACK_ALIKE * usual <= p[3] <= usual / STACK_ALIKE]
    if not letters:
        return 0.0
    reach = int(round(usual))
    left, right = max(0, x0 - 2 * reach), min(g.shape[1], x1 + 2 * reach)
    count, _, stats, _ = cv2.connectedComponentsWithStats((g[max(0, y0):y1, left:right] < 128).astype(np.uint8), connectivity=8)
    others = []
    for k in range(1, count):
        x, y, w, h = (int(v) for v in stats[k, :4])
        if STACK_ALIKE * usual <= h <= usual / STACK_ALIKE and not x0 <= left + x + w / 2.0 <= x1:
            others.append((left + x, max(0, y0) + y, w, h))
    alone = 0
    for lx, ly, lw, lh, _ in letters:
        beside = any(min(ly + lh, oy + oh) - max(ly, oy) > 0.5 * lh
                     and (0 <= lx - (ox + ow) <= reach or 0 <= ox - (lx + lw) <= reach) for ox, oy, ow, oh in others)
        alone += not beside
    return alone / len(letters)


def stacked_text(text):
    """The reading of letters stacked one per row, laid in a row, put right: single letters with
    spaces between them are one word ("M Y" for "MY"), and an "I" right before the closing "?" or
    "!" of a word is its "!" ("IPADI?" for "IPAD!?"), as the OCR reads a stacked "!" (Manga teste
    2 p5)."""
    text = re.sub(r"\b([A-Za-z])((?:\s[A-Za-z]\b)+)", lambda m: m.group(1) + m.group(2).replace(" ", ""), str(text))
    return re.sub(r"(?<=[A-Za-z]{2})I(?=[?!]+$)|(?<=[A-Za-z]{2})I(?=[?!]+\s)", "!", text)
